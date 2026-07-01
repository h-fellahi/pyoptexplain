"""Gurobi backend — solves all four matrix classes with full LP sensitivity.

Gurobi solves LP/MILP/QP/MIQP, reports LP and QP duals (and bound duals), exposes
the classical LP sensitivity tables (with explicit basis resolution after a
barrier solve), reuses a session across compatible cases, preserves an external
environment, and normalizes infeasible/unbounded outcomes.
"""

import pytest

from conftest import requires_gurobi
from fixtures.matrix_problems import (
    LP,
    MILP,
    MIQP,
    QP,
    infeasible_lp,
    lp,
    lp_scenario,
    milp,
    miqp,
    mixed_scenario,
    qp,
    unbounded_lp,
)
from pyoptexplain import Analyzer, ChangeRHS, LinearMatrixProblemHandle, RemoveConstraint, ScenarioCase
from pyoptexplain.core.results import UnsupportedFeature
from pyoptexplain.core.solvers import SolveParameters
from pyoptexplain.solvers import GurobiBackend

pytestmark = requires_gurobi


def test_capabilities():
    caps = GurobiBackend.capabilities
    assert all([caps.supports_lp, caps.supports_mip, caps.supports_qp, caps.supports_miqp])
    assert caps.supports_lp_duals and caps.supports_qp_duals
    assert caps.supports_lp_basis_status and caps.supports_lp_rhs_ranges and caps.supports_lp_objective_ranges
    assert caps.supports_reusable_sessions and not caps.supports_warm_start


@pytest.mark.parametrize(
    "build, optimum",
    [(lp, LP["objective"]), (milp, MILP["objective"]), (qp, QP["objective"]), (miqp, MIQP["objective"])],
    ids=["lp", "milp", "qp", "miqp"],
)
def test_solves_every_problem_class(build, optimum):
    result = build().solve(backend=GurobiBackend())

    assert result.solver_name == "gurobi"
    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(optimum, abs=1e-5)


def test_reports_lp_qp_and_bound_duals():
    assert lp().solve(backend=GurobiBackend()).constraint_duals["labor"] == pytest.approx(LP["labor_dual"])
    assert qp().solve(backend=GurobiBackend()).constraint_duals["capacity"] == pytest.approx(
        QP["capacity_dual"], abs=1e-4
    )
    assert milp().solve(backend=GurobiBackend()).constraint_duals == {}  # no duals at a MILP optimum

    bounded = LinearMatrixProblemHandle(
        sense="min", c=[1.0], bounds=[(1.0, 3.0)], variable_names=["x"]
    ).linear_representation().solve(backend=GurobiBackend())
    assert bounded.lower_bound_duals["x"] == pytest.approx(1.0)
    assert bounded.upper_bound_duals["x"] == pytest.approx(0.0)


def test_classical_sensitivity_reports_expected_ranges():
    analyzer = Analyzer(lp(), backend=GurobiBackend())
    reduced = analyzer.reduced_costs().set_index("name")
    rhs = analyzer.rhs_ranges().set_index("name")
    objective = analyzer.objective_ranges().set_index("name")

    assert reduced.loc["chairs", "reduced_cost"] == pytest.approx(0.0)
    assert (rhs.loc["labor", "range_lower"], rhs.loc["labor", "range_upper"]) == pytest.approx(LP["labor_rhs_range"])
    assert (objective.loc["chairs", "range_lower"], objective.loc["chairs", "range_upper"]) == pytest.approx(
        LP["chairs_obj_range"]
    )


def test_barrier_solve_has_no_basis_until_resolve_basis_requests_one():
    # barrier without crossover produces no simplex basis, so basis-dependent
    # ranges are unavailable until resolve_basis=True runs a separate solve.
    analyzer = Analyzer(lp(), backend=GurobiBackend(), options=SolveParameters(extra_options={"Method": 2, "Crossover": 0}))

    assert isinstance(analyzer.rhs_ranges(), UnsupportedFeature)
    resolved = analyzer.rhs_ranges(resolve_basis=True).set_index("name")
    assert (resolved.loc["labor", "range_lower"], resolved.loc["labor", "range_upper"]) == pytest.approx(
        LP["labor_rhs_range"]
    )


def test_local_stability_diagnostics_are_available():
    diagnostics = Analyzer(lp(), backend=GurobiBackend()).local_stability_diagnostics()

    assert "unavailable" not in diagnostics["status"].tolist()
    assert set(diagnostics["status"]) <= {"pass", "warning"}


def test_reuses_a_session_and_falls_back_for_structural_cases():
    analyzer = Analyzer(lp_scenario(), backend=GurobiBackend())

    scenarios = analyzer.run_scenarios(
        {
            "base": ScenarioCase(),
            "stress": ScenarioCase((ChangeRHS("labor", -10.0),)),
            "deactivated": ScenarioCase((RemoveConstraint("labor"),)),
        }
    )

    # Inequality removal frees the row in place, preserving every dimension, so the
    # session stays compatible across all three cases.
    assert scenarios["execution_mode"].tolist() == ["reusable_session"] * 3

    # Removing an equality block changes a row count and falls back instead.
    structural = Analyzer(mixed_scenario(), backend=GurobiBackend()).run_scenarios(
        {"base": ScenarioCase(), "eq_removed": ScenarioCase((RemoveConstraint("balance"),))}
    )
    assert structural.loc[1, "execution_mode"] == "independent_fallback"


def test_reused_session_matches_independent_on_both_matrix_paths():
    """A reused Gurobi session must return the same numbers as independent solves.

    Right-hand-side scenarios leave the constraint matrix unchanged, exercising the
    fast path that skips the per-solve coefficient diff; constraint-matrix
    perturbations keep the row and variable counts fixed, so the session is reused
    and the coefficient-update fallback is exercised. Both must agree with the
    independent solve.
    """
    cases = {
        "base": ScenarioCase(),
        "less_labor": ScenarioCase((ChangeRHS("labor", -15.0),)),
        "more_material": ScenarioCase((ChangeRHS("material", 20.0),)),
    }
    reused = Analyzer(lp_scenario(), backend=GurobiBackend(), reuse_sessions=True).run_scenarios(cases)
    independent = Analyzer(lp_scenario(), backend=GurobiBackend(), reuse_sessions=False).run_scenarios(cases)
    assert reused["execution_mode"].tolist() == ["reusable_session"] * 3
    assert reused["objective_value"].tolist() == pytest.approx(independent["objective_value"].tolist())

    reused_rob = Analyzer(lp(), backend=GurobiBackend(), reuse_sessions=True).perturbation_robustness().summary()
    independent_rob = Analyzer(lp(), backend=GurobiBackend(), reuse_sessions=False).perturbation_robustness().summary()
    lhs = reused_rob["target"] == "inequality_lhs"  # the matrix-perturbing family
    assert (reused_rob.loc[lhs, "status"] == "optimal").any()
    assert reused_rob.loc[lhs, "objective_value"].tolist() == pytest.approx(
        independent_rob.loc[lhs, "objective_value"].tolist()
    )


def test_normalizes_infeasible_and_unbounded():
    infeasible = infeasible_lp().solve(backend=GurobiBackend())
    unbounded = unbounded_lp().solve(backend=GurobiBackend())

    assert (infeasible.status, infeasible.success) == ("infeasible", False)
    assert (unbounded.status, unbounded.success) == ("unbounded", False)
    assert infeasible.metadata["retried_inf_or_unbd"] is True  # gurobi-specific re-solve to classify


def test_preserves_an_external_environment():
    import gurobipy as gp

    environment = gp.Env(empty=True)
    environment.setParam("OutputFlag", 0)
    environment.start()
    probe = None
    try:
        result = lp().solve(backend=GurobiBackend(environment=environment))
        result.raw_result.dispose()
        probe = gp.Model(env=environment)  # external env still usable
        assert probe is not None
    finally:
        if probe is not None:
            probe.dispose()
        environment.dispose()
