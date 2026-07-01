"""HiGHS backend — the default LP/MILP solver with classical LP sensitivity.

HiGHS solves LP and MILP (not QP), reports duals and the classical LP
sensitivity tables, reuses one solver session across compatible cases while
falling back for structural ones, and normalizes infeasible/unbounded outcomes.
"""

import pytest

from conftest import requires_highspy
from fixtures.matrix_problems import (
    LP,
    MILP,
    infeasible_lp,
    lp,
    lp_scenario,
    milp,
    mixed_scenario,
    qp,
    unbounded_lp,
)
from pyoptexplain import Analyzer, ChangeRHS, RemoveConstraint, ScenarioCase
from pyoptexplain.core.solvers import UnsupportedProblemError
from pyoptexplain.solvers import HiGHSBackend

pytestmark = requires_highspy


def test_capabilities():
    caps = HiGHSBackend.capabilities
    assert (caps.supports_lp, caps.supports_mip) == (True, True)
    assert (caps.supports_qp, caps.supports_miqp) == (False, False)
    assert caps.supports_lp_duals and caps.supports_lp_reduced_costs
    assert caps.supports_lp_basis_status and caps.supports_lp_rhs_ranges and caps.supports_lp_objective_ranges
    assert caps.supports_reusable_sessions and not caps.supports_warm_start


def test_solves_lp_with_duals():
    result = lp().solve(backend=HiGHSBackend())

    assert result.solver_name == "highs"
    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(LP["objective"])
    assert result.variable_values["chairs"] == pytest.approx(LP["chairs"])
    assert result.constraint_duals["labor"] == pytest.approx(LP["labor_dual"])


def test_solves_milp_without_duals():
    result = milp().solve(backend=HiGHSBackend())

    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(MILP["objective"])
    assert result.constraint_duals == {}  # a MILP optimum has no duals


def test_rejects_qp():
    with pytest.raises(UnsupportedProblemError):
        qp().solve(backend=HiGHSBackend())


def test_normalizes_infeasible_and_unbounded():
    infeasible = infeasible_lp().solve(backend=HiGHSBackend())
    unbounded = unbounded_lp().solve(backend=HiGHSBackend())

    assert (infeasible.status, infeasible.success) == ("infeasible", False)
    assert (unbounded.status, unbounded.success) == ("unbounded", False)


def test_classical_sensitivity_reports_expected_ranges():
    analyzer = Analyzer(lp(), backend=HiGHSBackend())
    reduced = analyzer.reduced_costs().set_index("name")
    rhs = analyzer.rhs_ranges().set_index("name")
    objective = analyzer.objective_ranges().set_index("name")

    assert reduced.loc["chairs", "reduced_cost"] == pytest.approx(0.0)  # basic variable
    assert (rhs.loc["labor", "range_lower"], rhs.loc["labor", "range_upper"]) == pytest.approx(LP["labor_rhs_range"])
    assert (objective.loc["chairs", "range_lower"], objective.loc["chairs", "range_upper"]) == pytest.approx(
        LP["chairs_obj_range"]
    )


def test_local_stability_diagnostics_are_available():
    diagnostics = Analyzer(lp(), backend=HiGHSBackend()).local_stability_diagnostics()

    assert "unavailable" not in diagnostics["status"].tolist()
    assert set(diagnostics["status"]) <= {"pass", "warning"}


def test_reuses_a_session_and_falls_back_for_structural_cases():
    analyzer = Analyzer(lp_scenario(), backend=HiGHSBackend())

    scenarios = analyzer.run_scenarios(
        {
            "base": ScenarioCase(),
            "stress": ScenarioCase((ChangeRHS("labor", -10.0),)),
            "deactivated": ScenarioCase((RemoveConstraint("labor"),)),
        }
    )

    # Removing an inequality block frees its row in place, preserving every
    # dimension, so the session stays compatible and is reused.
    assert scenarios["execution_mode"].tolist() == ["reusable_session"] * 3

    # A structural change (here removing an equality block) does change a row
    # count, so the session is incompatible and the case falls back to an
    # independent solve.
    structural = Analyzer(mixed_scenario(), backend=HiGHSBackend()).run_scenarios(
        {"base": ScenarioCase(), "eq_removed": ScenarioCase((RemoveConstraint("balance"),))}
    )
    assert structural.loc[1, "execution_mode"] == "independent_fallback"
    assert structural.loc[1, "session_fallback_reason"] == "equality_row_count_changed"


def test_reused_session_matches_independent_on_both_matrix_paths():
    """A reused session must return the same numbers as independent solves.

    Right-hand-side scenarios leave the constraint matrix unchanged, exercising the
    fast path that skips the per-solve coefficient diff; constraint-matrix
    perturbations keep the row and variable counts fixed, so the session is reused
    and the coefficient-update fallback is exercised. Both must agree with the
    independent (non-reused) solve.
    """
    cases = {
        "base": ScenarioCase(),
        "less_labor": ScenarioCase((ChangeRHS("labor", -15.0),)),
        "more_material": ScenarioCase((ChangeRHS("material", 20.0),)),
    }
    reused = Analyzer(lp_scenario(), reuse_sessions=True).run_scenarios(cases)
    independent = Analyzer(lp_scenario(), reuse_sessions=False).run_scenarios(cases)
    assert reused["execution_mode"].tolist() == ["reusable_session"] * 3
    assert reused["objective_value"].tolist() == pytest.approx(independent["objective_value"].tolist())

    reused_rob = Analyzer(lp(), reuse_sessions=True).perturbation_robustness().summary()
    independent_rob = Analyzer(lp(), reuse_sessions=False).perturbation_robustness().summary()
    lhs = reused_rob["target"] == "inequality_lhs"  # the matrix-perturbing family
    assert (reused_rob.loc[lhs, "status"] == "optimal").any()
    assert reused_rob.loc[lhs, "objective_value"].tolist() == pytest.approx(
        independent_rob.loc[lhs, "objective_value"].tolist()
    )
