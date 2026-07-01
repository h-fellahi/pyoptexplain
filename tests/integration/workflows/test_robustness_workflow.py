"""Perturbation robustness workflow: empirically probe a solution's stability.

``perturbation_robustness`` perturbs each supported parameter family relative to
and around the base, solves every case independently, and reports objective and
solution sensitivity with per-case provenance. Plans are validated up front, the
base representation is never mutated, and an unsupported representation returns
an ``UnsupportedFeature``. The QP reusable-vs-independent equivalence is checked
in the QP workflow; the perturbation *mechanism* is unit-tested.
"""

import numpy as np
import pytest

from pyoptexplain import (
    Analyzer,
    BasicProblemHandle,
    PerturbationPlan,
    PerturbationRobustnessResult,
)
from pyoptexplain.handles import LinearMatrixProblemHandle
from pyoptexplain.solvers.highs import HiGHSBackend


def _representation(*, objective=(2.0, 1.0)):
    return LinearMatrixProblemHandle(
        sense="max",
        c=objective,
        A_ub=[[1.0, 1.0], [1.0, 0.0]],
        b_ub=[4.0, 2.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["total", "x_limit"],
    ).linear_representation()


def test_default_robustness_probes_each_available_family():
    analyzer = Analyzer(_representation())
    robustness = analyzer.perturbation_robustness()
    summary = robustness.summary()

    assert isinstance(robustness, PerturbationRobustnessResult)
    assert len(robustness.cases) == 24
    assert summary.iloc[0]["case"] == "base"
    assert set(summary.loc[summary["mode"] == "relative", "target"]) == {
        "objective",
        "inequality_rhs",
        "inequality_lhs",
    }
    # equality families are absent here, so they are skipped, not invented
    assert set(summary.loc[summary["mode"] == "skipped", "target"]) == {"equality_rhs", "equality_lhs"}
    # every case is a fresh derived representation; the base is untouched
    assert all(case.representation.certificate.source == "pyoptexplain_perturbation" for case in robustness.cases)
    assert "transformation_history" not in analyzer.representation.certificate.metadata


def test_zero_objective_family_uses_scale_free_absolute_probes():
    robustness = Analyzer(_representation(objective=(0.0, 0.0))).perturbation_robustness(targets=["objective"])

    assert len(robustness.cases) == 12
    assert all(case.mode == "absolute" for case in robustness.cases)
    assert robustness.cases[0].representation.c.tolist() == [-10.0, -10.0]


def test_relative_probes_keep_a_zero_family_zero():
    robustness = Analyzer(_representation(objective=(0.0, 0.0))).perturbation_robustness(
        relative_deltas=[-0.01, 0.01], targets=["objective"]
    )

    assert all(np.array_equal(case.representation.c, [0.0, 0.0]) for case in robustness.cases)
    assert robustness.summary()["objective_change"].tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_robustness_exposes_summary_solutions_and_a_case_report():
    robustness = Analyzer(_representation()).perturbation_robustness(
        relative_deltas=[-0.1, 0.1], targets=["inequality_rhs"]
    )

    summary = robustness.summary()
    report = robustness.case_report("inequality_rhs:relative:-10%")

    assert summary["case"].tolist() == [
        "base",
        "inequality_rhs:relative:-10%",
        "inequality_rhs:relative:10%",
    ]
    assert {"max_variable_change_relative", "binding_similarity", "max_primal_violation"}.issubset(summary.columns)
    assert "variable:x" in robustness.solutions()
    assert set(report) == {"summary", "variables", "constraints", "binding_constraints", "duals", "dual_details"}
    # robustness is opt-in; it does not appear in the standard report
    assert "perturbation_robustness" not in Analyzer(_representation()).report()


def test_robustness_validates_cases_up_front():
    class RecordingBackend:
        name = "recording"
        capabilities = HiGHSBackend.capabilities

        def __init__(self):
            self.delegate = HiGHSBackend()
            self.calls = []

        def solve(self, representation, options=None):
            self.calls.append((representation, options))
            return self.delegate.solve(representation, options)

    backend = RecordingBackend()
    with pytest.raises(ValueError, match="must have shape"):
        Analyzer(_representation(), backend=backend).perturbation_robustness(
            relative_deltas=[0.01],
            targets=["inequality_lhs"],
            directions={"inequality_lhs": np.ones((1, 1))},
        )
    assert len(backend.calls) == 1  # only the base case solved before the bad case was rejected


def test_robustness_plan_validation_and_unsupported_representation():
    with pytest.raises(ValueError, match="must not contain zero"):
        PerturbationPlan(relative_deltas=[0.0])
    with pytest.raises(ValueError, match="Unknown perturbation target"):
        PerturbationPlan(targets=["unknown"])
    with pytest.raises(ValueError, match="either a PerturbationPlan"):
        Analyzer(_representation()).perturbation_robustness(
            PerturbationPlan(targets=["objective"]), relative_deltas=[0.01]
        )

    basic = BasicProblemHandle(
        native_object=object(),
        solve_callback=lambda: _representation().solve(),
        constraint_blocks=[],
    ).basic_representation()

    # Perturbation robustness is a matrix-only capability; a BasicAnalyzer does
    # not expose it at all.
    assert not hasattr(Analyzer(basic), "perturbation_robustness")
