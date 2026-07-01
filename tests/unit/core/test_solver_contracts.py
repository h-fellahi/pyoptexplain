"""Unit tests for the solver backend contract types (``core/solvers.py``).

These are the small shared types every backend depends on: the capability
record (conservatively all-False by default), the support info / error
vocabulary, and the normalized status set. Backend *behavior* is exercised in
the integration suite; here we only check the contract surface.
"""

from pyoptexplain.core.solvers import (
    NORMALIZED_SOLVE_STATUSES,
    SUCCESSFUL_SOLVE_STATUSES,
    SolverCapabilities,
    SupportInfo,
    UnsupportedProblemError,
    is_successful_status,
)


def test_solver_capabilities_default_to_all_false():
    capabilities = SolverCapabilities()
    assert capabilities.supports_lp is False
    assert capabilities.supports_qp is False
    assert capabilities.supports_lp_duals is False
    assert capabilities.supports_reusable_sessions is False


def test_successful_statuses_are_a_subset_of_the_normalized_set():
    assert SUCCESSFUL_SOLVE_STATUSES <= NORMALIZED_SOLVE_STATUSES
    assert is_successful_status("optimal") is True
    assert is_successful_status("optimal_inaccurate") is True
    assert is_successful_status("infeasible") is False
    assert "unknown" in NORMALIZED_SOLVE_STATUSES


def test_unsupported_problem_error_reports_backend_and_reasons():
    support = SupportInfo(supported=False, reasons=["needs QP support"])
    error = UnsupportedProblemError("highs", support)

    assert isinstance(error, ValueError)
    assert error.backend_name == "highs"
    assert "highs" in str(error)
    assert "needs QP support" in str(error)