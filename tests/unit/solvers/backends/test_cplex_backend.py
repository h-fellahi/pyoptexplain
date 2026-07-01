"""CPLEX backend — solves all four matrix classes via the IBM CPLEX Python API.

CPLEX solves LP/MILP/QP/MIQP and reports LP and QP duals (never MIP duals); it
runs independent solves (no reusable sessions). It also delivers classical LP
sensitivity (reduced costs, basis status, RHS and objective ranges) through the
CPLEX sensitivity API.
"""

import pytest

from conftest import requires_cplex
from fixtures.matrix_problems import LP, MILP, MIQP, QP, lp, lp_scenario, milp, miqp, qp
from pyoptexplain import Analyzer, ChangeRHS, ScenarioCase
from pyoptexplain.solvers import CPLEXBackend

pytestmark = requires_cplex


def test_capabilities():
    caps = CPLEXBackend.capabilities
    assert all([caps.supports_lp, caps.supports_mip, caps.supports_qp, caps.supports_miqp])
    assert caps.supports_lp_duals and caps.supports_qp_duals
    assert caps.supports_lp_reduced_costs and caps.supports_lp_basis_status
    assert caps.supports_lp_rhs_ranges and caps.supports_lp_objective_ranges
    assert not caps.supports_reusable_sessions and not caps.supports_warm_start


@pytest.mark.parametrize(
    "build, optimum",
    [(lp, LP["objective"]), (milp, MILP["objective"]), (qp, QP["objective"]), (miqp, MIQP["objective"])],
    ids=["lp", "milp", "qp", "miqp"],
)
def test_solves_every_problem_class(build, optimum):
    result = build().solve(backend=CPLEXBackend())

    assert result.solver_name == "cplex"
    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(optimum, abs=1e-5)


def test_reports_lp_and_qp_duals_but_never_mip_duals():
    assert lp().solve(backend=CPLEXBackend()).constraint_duals["labor"] == pytest.approx(LP["labor_dual"])
    assert qp().solve(backend=CPLEXBackend()).constraint_duals["capacity"] == pytest.approx(QP["capacity_dual"], abs=1e-4)
    assert milp().solve(backend=CPLEXBackend()).constraint_duals == {}
    assert miqp().solve(backend=CPLEXBackend()).constraint_duals == {}


def test_classical_sensitivity_reports_expected_ranges():
    analyzer = Analyzer(lp(), backend=CPLEXBackend())
    reduced = analyzer.reduced_costs().set_index("name")
    rhs = analyzer.rhs_ranges().set_index("name")
    objective = analyzer.objective_ranges().set_index("name")

    assert reduced.loc["chairs", "reduced_cost"] == pytest.approx(0.0)  # basic variable
    assert (rhs.loc["labor", "range_lower"], rhs.loc["labor", "range_upper"]) == pytest.approx(
        LP["labor_rhs_range"]
    )
    assert set(analyzer.basis_status()["backend"]) == {"cplex"}
    assert objective.loc["chairs", "range_upper"] == pytest.approx(60.0)


def test_runs_independent_scenarios():
    scenarios = Analyzer(lp_scenario(), backend=CPLEXBackend()).run_scenarios(
        {"base": ScenarioCase(), "stress": ScenarioCase((ChangeRHS("labor", -10.0),))}
    )

    assert set(scenarios["execution_mode"]) == {"independent"}  # no reusable sessions
    assert scenarios.loc[0, "objective_value"] == pytest.approx(LP["objective"])
