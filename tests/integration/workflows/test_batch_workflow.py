"""Batch / reusable-session workflow: the session orchestration logic.

``solve_matrix_batch`` reuses a backend session across compatible derived cases,
falls back to an independent solve when the structure changes, opts out on
request, and closes the session afterwards (even on error). This is exercised
with a recording backend; real per-backend session reuse (OSQP, Gurobi) lives in
each backend's file under ``tests/unit/solvers/backends/``.
"""

import pytest

from pyoptexplain.analysis.workflows.batch import solve_matrix_batch
from pyoptexplain.core.solvers import SolverCapabilities
from pyoptexplain.handles import LinearMatrixProblemHandle
from pyoptexplain.solvers import HiGHSBackend


def _lp():
    return LinearMatrixProblemHandle(
        sense="max",
        c=[2.0, 1.0],
        A_ub=[[1.0, 1.0], [1.0, 0.0]],
        b_ub=[4.0, 2.0],
        bounds=[(0.0, 3.0), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["total", "x_limit"],
    ).linear_representation()


class _RecordingSession:
    def __init__(self, backend, original, options, *, fail=False):
        self.backend = backend
        self.original = original
        self.options = options
        self.fail = fail
        self.closed = False
        self.solve_count = 0

    def incompatibility_reason(self, representation):
        if representation.n_inequality_constraints != self.original.n_inequality_constraints:
            return "inequality_row_count_changed"
        return None

    def solve(self, representation):
        if self.fail:
            raise RuntimeError("unexpected session failure")
        result = self.backend.delegate.solve(representation, self.options)
        result.raw_result = None
        result.metadata.update(
            {
                "execution_mode": "reusable_session",
                "session_reused": True,
                "session_solver_state_reuse": (
                    "solver_managed_unverified" if self.solve_count > 0 else "not_applicable_first_solve"
                ),
                "session_fallback_reason": None,
            }
        )
        self.solve_count += 1
        return result

    def close(self):
        self.closed = True


class _RecordingSessionBackend:
    name = "recording-session"
    capabilities = SolverCapabilities(supports_lp=True, supports_reusable_sessions=True)

    def __init__(self, *, fail=False):
        self.delegate = HiGHSBackend()
        self.fail = fail
        self.sessions = []

    def solve(self, representation, options=None):
        return self.delegate.solve(representation, options)

    def _create_reusable_session(self, representation, options=None):
        session = _RecordingSession(self, representation, options, fail=self.fail)
        self.sessions.append(session)
        return session


def test_batch_reuses_compatible_cases_and_falls_back_only_for_structure():
    original = _lp()
    compatible = original.with_changed_block_rhs("total", delta=-1.0)
    structural = original.with_removed_block("total")
    backend = _RecordingSessionBackend()

    results = solve_matrix_batch(
        original, [original, structural, compatible], backend=backend, options=None, reuse_sessions=True
    )

    assert [result.metadata["execution_mode"] for result in results] == [
        "reusable_session",
        "independent_fallback",
        "reusable_session",
    ]
    assert results[1].metadata["session_fallback_reason"] == "inequality_row_count_changed"
    assert results[2].metadata["session_solver_state_reuse"] == "solver_managed_unverified"
    assert results[0].raw_result is None and results[1].raw_result is not None
    assert backend.sessions[0].closed is True  # session is closed after the batch


def test_batch_opt_out_and_unexpected_session_errors():
    original = _lp()
    backend = _RecordingSessionBackend()
    independent = solve_matrix_batch(original, [original], backend=backend, options=None, reuse_sessions=False)

    assert not backend.sessions
    assert independent[0].metadata["execution_mode"] == "independent"
    assert independent[0].metadata["session_fallback_reason"] == "disabled_by_analyzer"

    failing = _RecordingSessionBackend(fail=True)
    with pytest.raises(RuntimeError, match="unexpected session failure"):
        solve_matrix_batch(original, [original], backend=failing, options=None, reuse_sessions=True)
    assert failing.sessions[0].closed is True  # closed even when the session raises
