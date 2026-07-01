"""Internal dense/CSR matrix operations used by linear representations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Union

import numpy as np
from scipy import sparse

_Matrix = Union[np.ndarray, sparse.csr_matrix]


def _normalize_user_matrix(value: Any, *, name: str) -> _Matrix:
    """Normalize broad user matrix inputs to dense arrays or CSR matrices."""
    if sparse.issparse(value):
        if value.ndim != 2:
            raise ValueError(f"{name} sparse inputs must be two-dimensional.")
        matrix = sparse.csr_matrix(value, dtype=float)
    else:
        matrix = np.asarray(value, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2:
            raise ValueError(f"{name} must be two-dimensional.")
    _require_finite_matrix(matrix, name=name)
    return matrix


def _validate_normalized_matrix(value: Any, *, name: str) -> _Matrix:
    """Validate an analysis-ready dense or CSR matrix."""
    if isinstance(value, sparse.csr_matrix):
        matrix: _Matrix = value.astype(float, copy=False)
    elif isinstance(value, np.ndarray):
        matrix = value.astype(float, copy=False)
    else:
        raise ValueError(
            f"{name} must be a normalized numpy array or scipy.sparse.csr_matrix."
        )
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional.")
    _require_finite_matrix(matrix, name=name)
    return matrix


def _require_finite_matrix(matrix: _Matrix, *, name: str) -> None:
    """Reject non-finite dense values or stored sparse values."""
    values = matrix.data if sparse.issparse(matrix) else matrix
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")


def _matrix_format(matrix: _Matrix | None) -> str | None:
    if matrix is None:
        return None
    return "csr" if sparse.issparse(matrix) else "dense"


def _matrix_row(matrix: _Matrix, index: int) -> _Matrix:
    if sparse.issparse(matrix):
        return matrix.getrow(index)
    return matrix[index : index + 1]


def _matrix_row_matches(row: Any, expected: np.ndarray) -> bool:
    if sparse.issparse(row):
        row = row.toarray()
    return bool(np.allclose(np.asarray(row, dtype=float).reshape(-1), expected))


def _remove_matrix_rows(matrix: _Matrix, indexes: Sequence[int]) -> _Matrix:
    if sparse.issparse(matrix):
        removed = set(indexes)
        remaining = [
            index for index in range(matrix.shape[0]) if index not in removed
        ]
        return matrix[remaining].tocsr()
    return np.delete(matrix, indexes, axis=0)


def _stack_matrices(matrices: Sequence[_Matrix]) -> _Matrix:
    if not matrices:
        raise ValueError("_stack_matrices requires at least one matrix.")
    if any(sparse.issparse(matrix) for matrix in matrices):
        return sparse.vstack(matrices, format="csr")
    return np.vstack(matrices)


def _matrix_column(matrix: _Matrix, index: int) -> np.ndarray:
    """Return one column as a dense 1-D float array (length = number of rows)."""
    if sparse.issparse(matrix):
        return matrix.getcol(index).toarray().reshape(-1)
    return np.asarray(matrix[:, index], dtype=float).reshape(-1)


def _remove_matrix_columns(matrix: _Matrix, indexes: Sequence[int]) -> _Matrix:
    if sparse.issparse(matrix):
        removed = set(indexes)
        remaining = [
            index for index in range(matrix.shape[1]) if index not in removed
        ]
        return matrix[:, remaining].tocsr()
    return np.delete(matrix, indexes, axis=1)
