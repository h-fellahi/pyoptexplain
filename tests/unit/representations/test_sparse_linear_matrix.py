"""Unit tests for sparse-CSR support across the linear matrix path.

Sparse inputs normalize to CSR, invalid sparse data is rejected, and the transformation mechanism (RHS change, ablation, equality relaxation) keeps matrices in CSR form with correct mappings.
"""

import numpy as np
import pytest
from scipy import sparse

from pyoptexplain import Analyzer, CvxpyProblemHandle
from pyoptexplain.analysis.experiments import RelaxConstraint
from pyoptexplain.core import ConstraintBlock, RepresentationCertificate, RepresentationRef
from pyoptexplain.handles import LinearConstraintBlockInput, LinearMatrixProblemHandle
from pyoptexplain.representations import LinearMatrixRepresentation


def _one_row_representation(matrix):
    block = ConstraintBlock(
        id="constraint:capacity",
        name="capacity",
        kind="linear_inequality",
    )
    return LinearMatrixRepresentation(
        sense="max",
        c=np.array([1.0]),
        A_ub=matrix,
        b_ub=np.array([2.0]),
        bounds=[(0.0, None)],
        variable_names=["x"],
        inequality_names=["capacity_row"],
        equality_names=[],
        constraint_blocks=[block],
        certificate=RepresentationCertificate(
            representation_kind="linear_matrix",
            problem_class="lp",
            status="verified",
            source="test",
            block_mappings={
                block.id: (RepresentationRef(kind="ineq_row", identifier=0),)
            },
            capabilities=("solve_lp", "lp_duals", "block_report", "block_experiments"),
        ),
    )


def test_handle_preserves_dense_and_normalizes_sparse_inputs_to_csr():
    dense = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0],
        A_ub=[[1.0]],
        b_ub=[2.0],
    ).linear_representation()
    csr = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0],
        A_ub=sparse.csr_matrix([[1.0]]),
        b_ub=[2.0],
    ).linear_representation()
    csc = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0],
        A_ub=sparse.csc_matrix([[1.0]]),
        b_ub=[2.0],
    ).linear_representation()
    csr_array = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0],
        A_ub=sparse.csr_array([[1.0]]),
        b_ub=[2.0],
    ).linear_representation()

    assert isinstance(dense.A_ub, np.ndarray)
    assert isinstance(csr.A_ub, sparse.csr_matrix)
    assert isinstance(csc.A_ub, sparse.csr_matrix)
    assert isinstance(csr_array.A_ub, sparse.csr_matrix)
    assert dense.metadata["inequality_matrix_format"] == "dense"
    assert csr.metadata["inequality_matrix_format"] == "csr"
    assert dense.metadata["equality_matrix_format"] is None


def test_sparse_handle_rejects_invalid_dimensions_rhs_and_nonfinite_values():
    with pytest.raises(ValueError, match="must have 2 columns"):
        LinearMatrixProblemHandle(
            sense="min",
            c=[1.0, 2.0],
            A_ub=sparse.csr_matrix([[1.0]]),
            b_ub=[1.0],
        ).linear_representation()
    with pytest.raises(ValueError, match="rows must match"):
        LinearMatrixProblemHandle(
            sense="min",
            c=[1.0],
            A_ub=sparse.csr_matrix([[1.0], [2.0]]),
            b_ub=[1.0],
        ).linear_representation()
    with pytest.raises(ValueError, match="finite"):
        LinearMatrixProblemHandle(
            sense="min",
            c=[1.0],
            A_ub=sparse.csr_matrix([[np.inf]]),
            b_ub=[1.0],
        ).linear_representation()


def test_empty_sparse_row_space_normalizes_to_none():
    representation = LinearMatrixProblemHandle(
        sense="min",
        c=[1.0, 2.0],
        A_ub=sparse.csr_matrix((0, 2)),
        b_ub=[],
    ).linear_representation()

    assert representation.A_ub is None
    assert representation.b_ub is None
    assert representation.metadata["inequality_matrix_format"] is None


def test_from_constraints_selects_dense_or_csr_per_row_space():
    dense = LinearMatrixProblemHandle.from_constraints(
        sense="min",
        c=[1.0, 1.0],
        constraints=[
            LinearConstraintBlockInput("dense", [1.0, 0.0], 1.0),
        ],
    ).linear_representation()
    sparse_only = LinearMatrixProblemHandle.from_constraints(
        sense="min",
        c=[1.0, 1.0],
        constraints=[
            LinearConstraintBlockInput(
                "sparse",
                sparse.csc_matrix([[1.0, 0.0], [0.0, 1.0]]),
                [1.0, 1.0],
            ),
        ],
    ).linear_representation()
    mixed = LinearMatrixProblemHandle.from_constraints(
        sense="min",
        c=[1.0, 1.0],
        constraints=[
            LinearConstraintBlockInput("dense_ineq", [1.0, 0.0], 1.0),
            LinearConstraintBlockInput(
                "sparse_ineq",
                sparse.csr_matrix([[0.0, 1.0]]),
                1.0,
            ),
            LinearConstraintBlockInput(
                "dense_eq",
                [1.0, 1.0],
                1.0,
                sense="==",
            ),
        ],
    ).linear_representation()

    assert isinstance(dense.A_ub, np.ndarray)
    assert isinstance(sparse_only.A_ub, sparse.csr_matrix)
    assert isinstance(mixed.A_ub, sparse.csr_matrix)
    assert isinstance(mixed.A_eq, np.ndarray)


def test_dense_and_sparse_highs_results_are_equivalent():
    kwargs = dict(
        sense="max",
        c=[40.0, 30.0],
        b_ub=[100.0, 80.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["chairs", "tables"],
        inequality_names=["labor", "material"],
    )
    dense = LinearMatrixProblemHandle(
        A_ub=np.array([[2.0, 1.0], [1.0, 2.0]]),
        **kwargs,
    ).solve()
    sparse_result = LinearMatrixProblemHandle(
        A_ub=sparse.csr_matrix([[2.0, 1.0], [1.0, 2.0]]),
        **kwargs,
    ).solve()

    assert sparse_result.status == dense.status
    assert sparse_result.objective_value == pytest.approx(dense.objective_value)
    assert sparse_result.variable_values == pytest.approx(dense.variable_values)
    assert sparse_result.constraint_slack == pytest.approx(dense.constraint_slack)
    assert sparse_result.constraint_duals == pytest.approx(dense.constraint_duals)


def test_sparse_rhs_change_and_multi_row_ablation_preserve_csr_and_mappings():
    representation = LinearMatrixProblemHandle.from_constraints(
        sense="max",
        c=[1.0, 1.0],
        constraints=[
            LinearConstraintBlockInput(
                "limits",
                sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0]]),
                [2.0, 2.0],
            ),
            LinearConstraintBlockInput("sum_limit", [1.0, 1.0], 3.0),
        ],
        bounds=[(0.0, None), (0.0, None)],
    ).linear_representation()

    changed = representation.with_changed_block_rhs("limits", delta=[1.0, 2.0])
    removed = representation.with_removed_block("limits")

    assert isinstance(changed.A_ub, sparse.csr_matrix)
    assert changed.b_ub == pytest.approx([3.0, 4.0, 3.0])
    assert isinstance(removed.A_ub, sparse.csr_matrix)
    np.testing.assert_allclose(removed.A_ub.toarray(), [[1.0, 1.0]])
    assert removed.certificate.refs_for("constraint:sum_limit")[0].identifier == 0


def test_sparse_equality_relaxation_creates_csr_bands():
    representation = LinearMatrixProblemHandle.from_constraints(
        sense="min",
        c=[1.0, 0.0],
        constraints=[
            LinearConstraintBlockInput(
                "balance",
                sparse.csr_matrix([[1.0, 1.0], [1.0, -1.0]]),
                [4.0, 1.0],
                sense="==",
            ),
        ],
    ).linear_representation()

    relaxed = Analyzer(representation).run_experiment(
        RelaxConstraint("balance", delta=[0.1, 0.2])
    ).representation

    assert relaxed.A_eq is None
    assert isinstance(relaxed.A_ub, sparse.csr_matrix)
    np.testing.assert_allclose(
        relaxed.A_ub.toarray(),
        [[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
    )
    assert relaxed.b_ub == pytest.approx([4.1, -3.9, 1.2, -0.8])
    assert relaxed.metadata["inequality_matrix_format"] == "csr"
    assert relaxed.metadata["equality_matrix_format"] is None


def test_cvxpy_extracted_lp_matrices_remain_csr_and_solve_equivalently():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    capacity = x[0] + x[1] <= 3.0
    balance = x[0] - x[1] == 0.0
    problem = cp.Problem(cp.Maximize(x[0] + 2.0 * x[1]), [capacity, balance])
    handle = CvxpyProblemHandle(
        problem,
        variables={"x": x},
        constraints={"capacity": capacity, "balance": balance},
    )

    problem.solve(solver="SCIPY")
    native_objective = problem.value
    native_x = np.asarray(x.value).copy()
    representation = handle.linear_representation()
    result = representation.solve()

    assert isinstance(representation.A_ub, sparse.csr_matrix)
    assert isinstance(representation.A_eq, sparse.csr_matrix)
    assert representation.metadata["inequality_matrix_format"] == "csr"
    assert representation.metadata["equality_matrix_format"] == "csr"
    assert result.objective_value == pytest.approx(native_objective)
    assert [result.variable_values["x[0]"], result.variable_values["x[1]"]] == pytest.approx(native_x)
