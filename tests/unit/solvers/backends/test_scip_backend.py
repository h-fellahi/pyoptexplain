"""SCIP backend — the default open-source MIQP backend (independent solves).

SCIP solves LP/MILP/QP/MIQP through PySCIPOpt with primal values and slacks but
no duals, reduced costs, basis, ranging, or reusable sessions. It normalizes
infeasible/unbounded outcomes.
"""

import pytest

from conftest import requires_scip
from fixtures.matrix_problems import LP, MILP, MIQP, QP, infeasible_lp, lp, lp_scenario, milp, miqp, qp, unbounded_lp
from pyoptexplain import Analyzer, ChangeRHS, ScenarioCase
from pyoptexplain.core.results import UnsupportedFeature
from pyoptexplain.solvers import SCIPBackend

pytestmark = requires_scip


def test_capabilities():
    caps = SCIPBackend.capabilities
    assert all([caps.supports_lp, caps.supports_mip, caps.supports_qp, caps.supports_miqp])
    assert caps.supports_slacks
    assert not (caps.supports_lp_duals or caps.supports_qp_duals)
    assert not (caps.supports_lp_basis_status or caps.supports_reusable_sessions or caps.supports_warm_start)


@pytest.mark.parametrize(
    "build, optimum",
    [(lp, LP["objective"]), (milp, MILP["objective"]), (qp, QP["objective"]), (miqp, MIQP["objective"])],
    ids=["lp", "milp", "qp", "miqp"],
)
def test_solves_every_problem_class(build, optimum):
    result = build().solve(backend=SCIPBackend())

    assert result.solver_name == "scip"
    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(optimum, abs=1e-5)


def test_reports_no_duals_or_sensitivity():
    assert lp().solve(backend=SCIPBackend()).constraint_duals == {}
    assert isinstance(Analyzer(lp(), backend=SCIPBackend()).reduced_costs(), UnsupportedFeature)


def test_runs_independent_scenarios():
    scenarios = Analyzer(lp_scenario(), backend=SCIPBackend()).run_scenarios(
        {"base": ScenarioCase(), "stress": ScenarioCase((ChangeRHS("labor", -10.0),))}
    )

    assert set(scenarios["execution_mode"]) == {"independent"}  # no reusable sessions
    assert scenarios.loc[0, "objective_value"] == pytest.approx(LP["objective"])


def test_normalizes_infeasible_and_unbounded():
    infeasible = infeasible_lp().solve(backend=SCIPBackend())
    unbounded = unbounded_lp().solve(backend=SCIPBackend())

    assert (infeasible.status, infeasible.success) == ("infeasible", False)
    assert (unbounded.status, unbounded.success) == ("unbounded", False)
