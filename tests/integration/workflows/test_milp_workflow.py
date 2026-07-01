"""MILP analysis workflow: solve, integrality relaxation, MIP-aware reports.

The MILP has a known integer optimum with no incumbent duals. Integrality
relaxation (partial and full) and ``lp_relaxation`` unlock the LP analysis the
MILP itself cannot offer, and robustness/scenarios surface MIP-specific outputs.
"""

import pytest

from conftest import requires_gurobi, requires_highspy
from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    LinearMatrixProblemHandle,
    LinearMatrixScenarioRepresentation,
    RelaxIntegrality,
    ScenarioCase,
    UnsupportedFeature,
)
from pyoptexplain.solvers import GurobiBackend, HiGHSBackend

pytestmark = requires_highspy


def _milp():
    return LinearMatrixProblemHandle(
        sense="max",
        c=[5.0, 4.0, 2.0],
        variable_types=["integer", "integer", "binary"],
        A_ub=[[2.0, 1.0, 1.0], [1.0, 2.0, 0.0]],
        b_ub=[7.0, 8.0],
        bounds=[(0.0, None), (0.0, None), (None, None)],
        variable_names=["chairs", "tables", "overtime"],
        inequality_names=["labor", "material"],
        objective_constant=1.0,
    ).linear_representation()


def test_solve_reports_the_integer_optimum_without_duals():
    analyzer = Analyzer(_milp())
    result = analyzer.solve()

    assert analyzer.representation.certificate.problem_class == "milp"
    assert analyzer.representation.variable_types == ["integer", "integer", "binary"]
    assert analyzer.representation.bounds[-1] == (0.0, 1.0)  # binary clamped to [0, 1]
    assert result.objective_value == pytest.approx(23.0)
    assert result.best_bound == pytest.approx(23.0)
    assert result.mip_gap == pytest.approx(0.0)
    assert result.constraint_duals == {}
    assert set(analyzer.duals()["dual_source"]) == {"unavailable_mip_dual"}


def test_milp_capabilities_offer_relaxation_not_direct_lp_sensitivity():
    capabilities = Analyzer(_milp()).capabilities().set_index("capability")

    assert bool(capabilities.loc["integrality_relaxation", "effective"])
    assert bool(capabilities.loc["lp_relaxation_duals", "effective"])
    assert bool(capabilities.loc["lp_relaxation_sensitivity", "effective"])
    assert bool(capabilities.loc["perturbation_robustness", "effective"])
    assert not bool(capabilities.loc["reduced_costs", "effective"])


def test_integrality_relaxation_unlocks_lp_analysis():
    analyzer = Analyzer(_milp(), backend=HiGHSBackend())
    partial = analyzer.run_experiment(RelaxIntegrality(("chairs",)))
    full = analyzer.run_experiment(RelaxIntegrality())
    relaxed = analyzer.lp_relaxation()

    assert partial.representation.certificate.problem_class == "milp"  # one var still integer
    assert partial.representation.variable_types == ["continuous", "integer", "binary"]
    assert full.representation.certificate.problem_class == "lp"  # fully relaxed
    assert full.representation.certificate.source == "pyoptexplain_integrality_relaxation"
    assert full.to_frame().loc[0, "integrality_gap_absolute"] >= 0.0
    # the MILP has no reduced costs, but its LP relaxation does
    assert isinstance(analyzer.reduced_costs(), UnsupportedFeature)
    assert "lp_relaxation" in analyzer.reduced_costs().reason
    assert not isinstance(relaxed.reduced_costs(), UnsupportedFeature)


def test_milp_robustness_and_scenarios_surface_mip_outputs():
    analyzer = Analyzer(
        LinearMatrixScenarioRepresentation.from_matrix(_milp()), backend=HiGHSBackend()
    )
    robustness = analyzer.perturbation_robustness(
        relative_deltas=[0.05], zero_probe_deltas=[], targets=["objective", "inequality_rhs"]
    ).summary()
    scenarios = analyzer.run_scenarios(
        {
            "base": ScenarioCase(),
            "more": ScenarioCase((ChangeRHS("labor", 1.0),)),
            "relaxed": ScenarioCase((RelaxIntegrality(),)),
        }
    ).set_index("scenario")

    assert {"best_bound", "mip_gap", "node_count"}.issubset(robustness.columns)
    assert {"discrete_assignment_changed", "changed_discrete_variable_count"}.issubset(robustness.columns)
    assert scenarios.loc["relaxed", "certificate_source"] == "pyoptexplain_integrality_relaxation"


@requires_gurobi
def test_gurobi_and_highs_agree_on_the_milp():
    representation = _milp()
    highs = representation.solve(backend=HiGHSBackend())
    gurobi = representation.solve(backend=GurobiBackend())
    try:
        assert gurobi.objective_value == pytest.approx(highs.objective_value)
        assert gurobi.variable_values == pytest.approx(highs.variable_values)
        assert gurobi.best_bound == pytest.approx(highs.best_bound)
    finally:
        gurobi.raw_result.dispose()
