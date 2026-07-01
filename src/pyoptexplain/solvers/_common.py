"""Shared result-shaping helpers for matrix solver backends.

These functions are backend-neutral: they turn raw solver vectors into the
name-keyed dictionaries and arrays that :class:`SolveResult` expects. Keeping
them in one place avoids drift between the individual backend modules, which
previously each carried their own identical copies.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _named_values(names: Any, values: Any | None) -> dict[str, float]:
    """Pair ordered ``names`` with a flattened numeric vector.

    Names beyond the length of ``values`` are skipped rather than raising, so a
    partial solver vector still produces a well-formed mapping.
    """
    if values is None:
        return {}
    array = np.asarray(values, dtype=float).reshape(-1)
    return {
        str(name): float(array[index])
        for index, name in enumerate(names)
        if index < array.size
    }


def _activity(matrix: Any | None, x: np.ndarray | None) -> np.ndarray | None:
    """Return ``matrix @ x`` as a flat float array, or ``None`` if either is absent."""
    if matrix is None or x is None:
        return None
    return np.asarray(matrix @ x, dtype=float).reshape(-1)


def _bound_duals(
    representation: object,
    x: np.ndarray | None,
    reduced_costs: np.ndarray | None,
    *,
    tolerance: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Split per-variable reduced costs into lower- and upper-bound duals.

    A variable contributes its reduced cost to the bound it is sitting on,
    within ``tolerance``. Variables pinned at both bounds (a fixed variable)
    are skipped because the dual is not uniquely attributable.
    """
    if x is None or reduced_costs is None:
        return {}, {}
    lower_duals: dict[str, float] = {}
    upper_duals: dict[str, float] = {}
    for index, name in enumerate(representation.variable_names):
        lower, upper = representation.bounds[index]
        at_lower = lower is not None and abs(float(x[index]) - lower) <= tolerance
        at_upper = upper is not None and abs(float(x[index]) - upper) <= tolerance
        if at_lower and at_upper:
            continue
        if lower is not None:
            lower_duals[name] = float(reduced_costs[index]) if at_lower else 0.0
        if upper is not None:
            upper_duals[name] = float(reduced_costs[index]) if at_upper else 0.0
    return lower_duals, upper_duals
