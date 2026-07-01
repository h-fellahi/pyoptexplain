"""Public result helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class UnsupportedFeature:
    """Explicit result for unsupported analysis features."""

    feature: str
    reason: str
    method: str = "solver"
    backend: str | None = None
    supported: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "feature": self.feature,
            "supported": self.supported,
            "method": self.method,
            "backend": self.backend,
            "reason": self.reason,
        }

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame([self.to_dict()])


@dataclass
class SolveResult:
    """General solver result keyed by problem names."""

    status: str
    objective_value: float | None
    primal_solution: np.ndarray | None
    variable_values: dict[str, float]
    constraint_activity: dict[str, float]
    constraint_rhs: dict[str, float]
    constraint_slack: dict[str, float]
    constraint_duals: dict[str, float]
    lower_bound_duals: dict[str, float]
    upper_bound_duals: dict[str, float]
    solver_name: str
    solve_time: float | None = None
    best_bound: float | None = None
    mip_gap: float | None = None
    node_count: int | None = None
    raw_result: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    success: bool = False
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "success": self.success,
            "objective_value": self.objective_value,
            "solver_name": self.solver_name,
            "solve_time": self.solve_time,
            "best_bound": self.best_bound,
            "mip_gap": self.mip_gap,
            "node_count": self.node_count,
            "message": self.message,
        }

    @property
    def x(self) -> np.ndarray | None:
        return self.primal_solution

    @property
    def raw(self) -> Any:
        return self.raw_result

    @property
    def inequality_slacks(self) -> np.ndarray | None:
        return _ordered_array(self.constraint_slack, self.metadata.get("inequality_names"))

    @property
    def equality_residuals(self) -> np.ndarray | None:
        equality_names = self.metadata.get("equality_names")
        if not equality_names:
            return None
        values = []
        for name in equality_names:
            if name not in self.constraint_activity or name not in self.constraint_rhs:
                return None
            values.append(self.constraint_activity[name] - self.constraint_rhs[name])
        return np.asarray(values, dtype=float)

    @property
    def inequality_duals(self) -> np.ndarray | None:
        return _ordered_array(self.constraint_duals, self.metadata.get("inequality_names"))

    @property
    def equality_duals(self) -> np.ndarray | None:
        return _ordered_array(self.constraint_duals, self.metadata.get("equality_names"))

    @property
    def lower_duals(self) -> np.ndarray | None:
        return _ordered_array(
            self.lower_bound_duals,
            self.metadata.get("variable_names"),
        )

    @property
    def upper_duals(self) -> np.ndarray | None:
        return _ordered_array(
            self.upper_bound_duals,
            self.metadata.get("variable_names"),
        )


def _ordered_array(values: dict[str, float], names: list[str] | tuple[str, ...] | None) -> np.ndarray | None:
    if not names:
        return None
    if any(name not in values for name in names):
        return None
    return np.asarray([values[name] for name in names], dtype=float)
