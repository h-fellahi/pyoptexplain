"""OSQP backend — the default continuous-QP solver.

OSQP solves continuous QP with constraint duals, supports warm starts, reuses a
session across compatible quadratic updates (falling back when the sparsity
changes), and refuses LP and mixed-integer QP.
"""

from dataclasses import replace

import pytest
from scipy import sparse

from fixtures.matrix_problems import QP, lp, miqp, qp
from pyoptexplain import QuadraticMatrixProblemHandle
from pyoptexplain.analysis.workflows.batch import solve_matrix_batch
from pyoptexplain.core.solvers import UnsupportedProblemError
from pyoptexplain.solvers import OSQPBackend

# osqp is a base dependency, so it is always importable.


def test_capabilities():
    caps = OSQPBackend.capabilities
    assert caps.supports_qp and caps.supports_qp_duals
    assert not (caps.supports_lp or caps.supports_mip or caps.supports_miqp)
    assert caps.supports_warm_start and caps.supports_reusable_sessions


def test_solves_qp_with_duals():
    result = qp().solve(backend=OSQPBackend())

    assert result.solver_name == "osqp"
    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(QP["objective"], abs=1e-5)
    assert result.variable_values == pytest.approx({"x": QP["x"], "y": QP["y"]}, abs=1e-5)
    assert result.constraint_duals["capacity"] == pytest.approx(QP["capacity_dual"], abs=1e-4)


def test_rejects_lp_and_mixed_integer_qp():
    with pytest.raises(UnsupportedProblemError, match="QuadraticMatrixRepresentation"):
        lp().solve(backend=OSQPBackend())
    with pytest.raises(UnsupportedProblemError):
        miqp().solve(backend=OSQPBackend())


def test_reuses_a_session_for_value_updates_but_falls_back_on_sparsity_change():
    base = qp()
    value_update = replace(base, Q=sparse.csr_matrix([[4.0, 0.0], [0.0, 2.0]]))
    sparsity_change = replace(base, Q=sparse.csr_matrix([[2.0, 0.25], [0.25, 2.0]]))

    reused = solve_matrix_batch(base, [base, value_update], backend=OSQPBackend(), options=None, reuse_sessions=True)
    fell_back = solve_matrix_batch(base, [sparsity_change], backend=OSQPBackend(), options=None, reuse_sessions=True)

    assert [r.metadata["execution_mode"] for r in reused] == ["reusable_session", "reusable_session"]
    assert reused[0].objective_value != pytest.approx(reused[1].objective_value)
    assert fell_back[0].metadata["execution_mode"] == "independent_fallback"
    assert fell_back[0].metadata["session_fallback_reason"] == "quadratic_sparsity_changed"


def test_reuses_session_for_rhs_only_change():
    # An RHS-only change leaves P and A untouched, so the session updates only
    # l/u (no matrix refactorization) and still re-solves correctly.
    base = qp()
    rhs_change = replace(base, b_ub=base.b_ub - 1.0)  # capacity 2.5 -> 1.5

    results = solve_matrix_batch(
        base, [base, rhs_change], backend=OSQPBackend(), options=None, reuse_sessions=True
    )

    assert [r.metadata["execution_mode"] for r in results] == ["reusable_session"] * 2
    assert results[1].objective_value > results[0].objective_value  # tighter -> worse min
    assert "capacity" in results[1].constraint_duals


def test_box_bounds_solve_and_dual_keying_after_single_block_build():
    # Both lower and upper bounds become identity rows in one sparse block; the
    # upper bounds bind here, so the primal, objective and per-variable bound dual
    # keying must all be correct (guards the bounds-block construction order).
    rep = QuadraticMatrixProblemHandle(
        sense="min",
        Q=sparse.csr_matrix([[2.0, 0.0], [0.0, 2.0]]),
        c=[-10.0, -10.0],  # unconstrained optimum (5, 5), clipped to the box
        A_ub=[[1.0, 1.0]],
        b_ub=[100.0],  # loose
        bounds=[(0.0, 2.0), (0.0, 2.0)],
        variable_names=["x", "y"],
        objective_constant=50.0,
    ).quadratic_representation()

    result = rep.solve(backend=OSQPBackend())

    assert result.status == "optimal"
    assert result.variable_values == pytest.approx({"x": 2.0, "y": 2.0}, abs=1e-4)
    assert result.objective_value == pytest.approx(18.0, abs=1e-3)  # (2-5)^2 + (2-5)^2
    assert set(result.upper_bound_duals) == {"x", "y"}
    assert result.upper_bound_duals["x"] != pytest.approx(0.0, abs=1e-3)  # binding
