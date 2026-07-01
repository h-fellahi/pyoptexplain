"""QP analysis workflow: solve a quadratic program and analyze it.

A small QP solves on the default OSQP backend with QP duals and a quadratic
objective report. Perturbation robustness and scenarios run on it, and reusable
sessions give the same answers as independent solves. LP-only analysis stays
unavailable. CVXPY/Gurobi-specific QP inspection lives in the language workflows.
"""

import pytest
from scipy import sparse

from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    QuadraticMatrixProblemHandle,
    QuadraticMatrixScenarioRepresentation,
    ScenarioCase,
)


def _qp(*, sparse_q=False):
    Q = [[2.0, 0.0], [0.0, 2.0]]
    return QuadraticMatrixProblemHandle(
        sense="min",
        Q=sparse.csr_matrix(Q) if sparse_q else Q,
        c=[-2.0, -4.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[2.5],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["capacity"],
        objective_constant=3.0,
    ).quadratic_representation()


def test_solve_reports_the_quadratic_optimum_and_objective():
    analyzer = Analyzer(_qp())
    result = analyzer.solve()

    assert result.solver_name == "osqp"
    assert result.objective_value == pytest.approx(-1.875, abs=1e-6)
    assert result.variable_values == pytest.approx({"x": 0.75, "y": 1.75}, abs=1e-6)
    assert analyzer.summary().loc[0, "problem_class"] == "qp"
    assert list(analyzer.quadratic_objective()["effective_coefficient"]) == [1.0, 1.0]

    capabilities = analyzer.capabilities().set_index("capability")
    assert bool(capabilities.loc["solve_qp", "effective"])
    assert bool(capabilities.loc["qp_duals", "effective"])


def test_qp_offers_no_lp_only_analysis():
    analyzer = Analyzer(_qp())

    # LP-only analysis methods are absent on a QuadraticMatrixAnalyzer.
    assert not hasattr(analyzer, "reduced_costs")
    assert not hasattr(analyzer, "local_stability_diagnostics")
    assert not hasattr(analyzer, "basis_status")
    assert not hasattr(analyzer, "lp_relaxation")


def test_qp_scenarios_agree_for_reusable_and_independent_sessions():
    cases = {"base": ScenarioCase(), "more": ScenarioCase((ChangeRHS("capacity", 1.0),))}
    reused = Analyzer(
        QuadraticMatrixScenarioRepresentation.from_matrix(_qp()), reuse_sessions=True
    ).run_scenarios(cases)
    independent = Analyzer(
        QuadraticMatrixScenarioRepresentation.from_matrix(_qp()), reuse_sessions=False
    ).run_scenarios(cases)

    assert reused["objective_value"].to_numpy() == pytest.approx(
        independent["objective_value"].to_numpy(), abs=1e-6
    )
    assert set(reused["execution_mode"]) == {"reusable_session"}
    assert set(independent["execution_mode"]) == {"independent"}


def test_qp_robustness_agrees_for_reusable_and_independent_execution():
    kwargs = {
        "relative_deltas": [-0.1, 0.1],
        "zero_probe_deltas": [],
        "targets": ["quadratic_objective", "objective", "inequality_lhs"],
    }
    reused = Analyzer(_qp(sparse_q=True), reuse_sessions=True).perturbation_robustness(**kwargs)
    independent = Analyzer(_qp(sparse_q=True), reuse_sessions=False).perturbation_robustness(**kwargs)

    assert reused.summary()["objective_value"].to_numpy() == pytest.approx(
        independent.summary()["objective_value"].to_numpy(), abs=1e-5
    )
    assert set(reused.summary().loc[1:, "execution_mode"]) == {"reusable_session"}
    assert set(independent.summary().loc[1:, "execution_mode"]) == {"independent"}
