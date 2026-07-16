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


def _sound_block_dual(duals, *, tol: float) -> float:
    """Return a scalar block dual only when it is provably sound.

    A single-component block forwards its component dual (sign preserved): the
    marginal value of the block's right-hand side is exactly that component's
    dual. A multi-component block shares one scalar right-hand side across
    several rows, and its marginal value depends on how each row carries that
    right-hand side (an inf-norm budget spreads it across every row, so the
    marginal is the sum; an l1 budget with auxiliary variables places it on a
    single carrying row). The certificate does not record that provenance, so
    no scalar is sound in general. The only defensible aggregate is 0.0 when
    every component is inactive; any active component withholds the scalar
    (NaN) and defers to ``dual_details``.
    """
    values = [float(dual) for dual in duals]
    if len(values) == 1:
        return values[0]
    finite = [value for value in values if not np.isnan(value)]
    if not finite:
        return np.nan
    if all(abs(value) <= tol for value in finite):
        return 0.0
    return np.nan


def _dual_source(representation: Any, result: SolveResult, refs, is_mip: bool | None = None) -> str:
    if isinstance(
        representation,
        (
            LinearMatrixRepresentation,
            QuadraticMatrixRepresentation,
        ),
    ):
        if is_mip is None:
            is_mip = bool(getattr(representation, "is_mip", False))
        if is_mip:
            return "unavailable_mip_dual"
        if refs and all(ref.kind == "variable_bound" for ref in refs):
            return f"{representation.representation_kind}_bound_dual"
        return f"{representation.representation_kind}_dual"
    if representation.representation_kind == "cvxpy_scenario" or "cvxpy_status" in result.metadata:
        return "cvxpy_constraint_dual"
    return "backend_constraint_dual"


def _block_index_by_name(representation: Any) -> dict:
    index: dict = {}
    for block in getattr(representation, "constraint_blocks", []):
        index.setdefault(block.name, block)
    return index


def _block_for_reported_constraint(representation: Any, name: str, index: dict | None = None):
    if index is None:
        index = _block_index_by_name(representation)
    block = index.get(name)
    if block is not None:
        return block
    return index.get(str(name).split("[", 1)[0])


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
