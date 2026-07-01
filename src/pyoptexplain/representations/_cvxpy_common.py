"""Shared helpers for the CVXPY handle and CVXPY scenario representation.

These turn a solved ``cvxpy.Problem`` into the normalized pieces a
``SolveResult`` needs (status, solver name, timings, flattened values). They
were previously duplicated between ``handles/cvxpy.py`` and
``representations/cvxpy_scenario.py``.

CVXPY is imported lazily through :func:`_import_cvxpy` so importing this module
never pulls in the optional dependency.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _import_cvxpy():
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError(
            "CVXPY support requires the optional 'cvxpy' dependency. "
            "Install it with 'pip install pyoptexplain[cvxpy]' or install "
            "'cvxpy' in your environment."
        ) from exc
    return cp


def _normalize_status(status: str) -> tuple[str, bool]:
    if status in {"optimal", "optimal_inaccurate"}:
        return status, True
    if status in {"infeasible", "infeasible_inaccurate"}:
        return "infeasible", False
    if status in {"unbounded", "unbounded_inaccurate"}:
        return "unbounded", False
    if status == "infeasible_or_unbounded":
        return "infeasible_or_unbounded", False
    if not status or status == "None":
        return "unknown", False
    return status, False


def _solver_used(problem: Any, requested_solver: Any) -> Any:
    solver_stats = getattr(problem, "solver_stats", None)
    solver_name = getattr(solver_stats, "solver_name", None)
    return solver_name or requested_solver


def _solver_name(solver_used: Any) -> str:
    return "cvxpy" if solver_used is None else f"cvxpy:{solver_used}"


def _solve_time(problem: Any) -> float | None:
    solver_stats = getattr(problem, "solver_stats", None)
    solve_time = getattr(solver_stats, "solve_time", None)
    return None if solve_time is None else float(solve_time)


def _primal_solution(variables: Mapping[str, Any]) -> np.ndarray | None:
    arrays: list[np.ndarray] = []
    for variable in variables.values():
        value = getattr(variable, "value", None)
        if value is None:
            return None
        arrays.append(np.asarray(value, dtype=float).reshape(-1))
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=float)


def _flatten_value(name: str, value: Any) -> dict[str, float]:
    array = np.asarray(value, dtype=float)
    if array.size == 1:
        return {name: float(array.reshape(-1)[0])}
    return {
        f"{name}[{','.join(str(i) for i in index)}]": float(array[index])
        for index in np.ndindex(array.shape)
    }


def _flatten_named_values(
    values: Mapping[str, Any],
    *,
    value_attr: str,
    skip_missing: bool,
) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for name, item in values.items():
        value = getattr(item, value_attr, None)
        if value is None:
            if not skip_missing:
                flattened[str(name)] = np.nan
            continue
        flattened.update(_flatten_value(str(name), value))
    return flattened
