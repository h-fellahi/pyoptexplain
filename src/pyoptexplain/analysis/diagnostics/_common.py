"""Scalar primitives shared across the diagnostic tables."""

from __future__ import annotations

from typing import Any

import numpy as np

from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation


def _is_within_tolerance(value: float, tol: float, *, scale=()) -> bool:
    if np.isnan(value):
        return False
    finite_scale = [abs(float(item)) for item in scale if not np.isnan(item)]
    return bool(abs(value) <= tol * max(1.0, *finite_scale))


def _consensus_component_dual(duals, *, tol: float) -> float:
    """Return a scalar dual only when active component magnitudes agree."""
    finite = [abs(float(dual)) for dual in duals if not np.isnan(dual)]
    nonzero = [dual for dual in finite if dual > tol]
    if not nonzero:
        return 0.0 if finite else np.nan
    reference = nonzero[0]
    if all(abs(dual - reference) <= tol * max(1.0, reference) for dual in nonzero):
        return reference
    return np.nan


def _dual_source(representation: Any, result: SolveResult, refs) -> str:
    if isinstance(
        representation,
        (
            LinearMatrixRepresentation,
            QuadraticMatrixRepresentation,
        ),
    ):
        if bool(getattr(representation, "is_mip", False)):
            return "unavailable_mip_dual"
        if refs and all(ref.kind == "variable_bound" for ref in refs):
            return f"{representation.representation_kind}_bound_dual"
        return f"{representation.representation_kind}_dual"
    if representation.representation_kind == "cvxpy_scenario" or "cvxpy_status" in result.metadata:
        return "cvxpy_constraint_dual"
    return "backend_constraint_dual"


def _block_for_reported_constraint(representation: Any, name: str):
    blocks = getattr(representation, "constraint_blocks", [])
    for block in blocks:
        if block.name == name:
            return block
    prefix = str(name).split("[", 1)[0]
    for block in blocks:
        if block.name == prefix:
            return block
    return None


def _block_observations(representation: Any, result: SolveResult):
    provider = getattr(representation, "block_observation_provider", None)
    return ({}, {}, {}) if provider is None else provider(result)


def _with_block_observation(row, *, block_name: str, observations, tol: float):
    activity, rhs, slack = observations
    if block_name not in activity or block_name not in rhs:
        return row
    row = dict(row)
    row["lhs"] = activity[block_name]
    row["rhs"] = rhs[block_name]
    if block_name in slack:
        row["slack"] = slack[block_name]
        row["binding"] = _is_within_tolerance(
            slack[block_name],
            tol,
            scale=(activity[block_name], rhs[block_name]),
        )
    return row


def _array_value(values: np.ndarray | None, index: int) -> float:
    if values is None or index >= len(values):
        return np.nan
    return float(values[index])


def _bound_value(value: float | None) -> float:
    return np.nan if value is None else float(value)
