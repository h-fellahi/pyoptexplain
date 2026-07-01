"""Default backend selection for matrix representations.

Per-backend capability declarations and behavior live in
``tests/unit/solvers/backends/``; this file only covers the default-routing
policy in ``solvers/defaults.py``.
"""

from pyoptexplain import (
    Analyzer,
    BasicProblemRepresentation,
    LinearMatrixProblemHandle,
    QuadraticMatrixProblemHandle,
)
from pyoptexplain.solvers import HiGHSBackend, OSQPBackend
from pyoptexplain.solvers.defaults import default_backend_for


def _lp():
    return LinearMatrixProblemHandle(
        sense="min", c=[1.0], bounds=[(0.0, None)]
    ).linear_representation()


def _milp():
    return LinearMatrixProblemHandle(
        sense="min", c=[1.0], variable_types=["integer"], bounds=[(0.0, None)]
    ).linear_representation()


def _qp():
    return QuadraticMatrixProblemHandle(
        sense="min", Q=[[2.0]], c=[-1.0], bounds=[(0.0, None)]
    ).quadratic_representation()


def test_default_backend_policy():
    """LP/MILP default to HiGHS and continuous QP to OSQP; Analyzer stores it."""
    assert isinstance(default_backend_for(_lp()), HiGHSBackend)
    assert isinstance(default_backend_for(_milp()), HiGHSBackend)
    assert isinstance(default_backend_for(_qp()), OSQPBackend)
    assert isinstance(Analyzer(_lp()).backend, HiGHSBackend)
    assert isinstance(Analyzer(_qp()).backend, OSQPBackend)


def test_basic_representation_has_no_matrix_backend():
    """A basic representation keeps its own solve path; no matrix backend resolves."""
    assert Analyzer(BasicProblemRepresentation(solve_callback=lambda: None)).backend is None
