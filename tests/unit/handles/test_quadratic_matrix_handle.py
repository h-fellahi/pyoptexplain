"""Unit tests for ``QuadraticMatrixProblemHandle``.

Direct quadratic arrays build an explicit verified QP representation; the
objective is validated (symmetric, semidefinite, right shape) at construction,
and ``from_constraints`` names the user blocks.
"""

import numpy as np
import pytest
from scipy import sparse

from pyoptexplain import (
    Analyzer,
    LinearConstraintBlockInput,
    QuadraticMatrixProblemHandle,
    QuadraticMatrixRepresentation,
)


def _direct_qp(*, sparse_q=False):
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
    )


def test_direct_qp_build():
    representation = _direct_qp().quadratic_representation()
    result = Analyzer(representation).solve()

    assert isinstance(representation, QuadraticMatrixRepresentation)
    assert representation.certificate.source == "native_quadratic_arrays"
    assert representation.certificate.problem_class == "qp"
    assert representation.certificate.allows("solve_qp") is True
    assert representation.certificate.allows("solve_lp") is False
    assert result.solver_name == "osqp"
    assert result.objective_value == pytest.approx(-1.875, abs=1e-6)
    assert result.variable_values == pytest.approx({"x": 0.75, "y": 1.75}, abs=1e-6)


def test_sparse_concave_qp():
    representation = QuadraticMatrixProblemHandle(
        sense="max",
        Q=sparse.csr_matrix([[-2.0]]),
        c=[4.0],
        bounds=[(0.0, 3.0)],
        variable_names=["x"],
        objective_constant=1.0,
    ).quadratic_representation()
    result = representation.solve()

    assert sparse.isspmatrix_csr(representation.Q)
    assert result.variable_values["x"] == pytest.approx(2.0, abs=1e-6)
    assert result.objective_value == pytest.approx(5.0, abs=1e-6)


@pytest.mark.parametrize(
    ("Q", "c", "sense", "message"),
    [
        ([[1.0, 1.0], [0.0, 1.0]], [0.0, 0.0], "min", "symmetric"),
        ([[0.0]], [0.0], "min", "nonzero quadratic"),
        ([[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0], "min", "positive semidefinite"),
        ([[1.0]], [0.0], "max", "negative semidefinite"),
        ([[np.nan]], [0.0], "min", "finite"),
        ([[1.0, 0.0], [0.0, 1.0]], [0.0], "min", "shape"),
    ],
)
def test_qp_construction_rejects_unsupported_objectives(Q, c, sense, message):
    with pytest.raises(ValueError, match=message):
        QuadraticMatrixProblemHandle(sense=sense, Q=Q, c=c).quadratic_representation()


def test_from_constraints():
    representation = QuadraticMatrixProblemHandle.from_constraints(
        sense="min",
        Q=[[2.0]],
        c=[-4.0],
        constraints=[LinearConstraintBlockInput(name="capacity", coefficients=[1.0], rhs=1.5)],
        bounds=[(0.0, None)],
        variable_names=["x"],
    ).quadratic_representation()

    assert representation.block("capacity").name == "capacity"
    assert representation.solve().variable_values["x"] == pytest.approx(1.5, abs=1e-6)
