"""Typed scenario vocabulary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ScenarioChange(Protocol):
    """One typed change that a representation-specific scenario engine may apply."""

    def describe(self) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class ScenarioCase:
    """An ordered set of changes applied independently from the baseline."""

    changes: tuple[ScenarioChange, ...] = ()

    def __post_init__(self) -> None:
        normalized = tuple(self.changes)
        invalid = [
            type(change).__name__
            for change in normalized
            if not isinstance(change, ScenarioChange)
        ]
        if invalid:
            raise TypeError(
                "ScenarioCase changes must implement ScenarioChange.describe(); "
                f"invalid type(s): {', '.join(invalid)}."
            )
        object.__setattr__(self, "changes", normalized)

    def descriptions(self) -> list[dict[str, Any]]:
        return [change.describe() for change in self.changes]


@dataclass(frozen=True)
class SetParameter:
    """Assign one registered native-model parameter for a scenario."""

    name: str
    value: Any

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "set_parameter",
            "parameter_name": str(self.name),
            "value": _json_friendly_value(self.value),
        }


@dataclass(frozen=True)
class SetObjectiveCoefficient:
    """Set objective coefficient(s) for one registered variable block."""

    variable_name: str
    value: Any

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "set_objective_coefficient",
            "variable_name": str(self.variable_name),
            "value": _json_friendly_value(self.value),
        }


@dataclass(frozen=True)
class ChangeObjectiveCoefficient:
    """Change objective coefficient(s) for one registered variable block."""

    variable_name: str
    delta: Any

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "change_objective_coefficient",
            "variable_name": str(self.variable_name),
            "delta": _json_friendly_value(self.delta),
        }


@dataclass(frozen=True)
class SetVariableBounds:
    """Set lower and upper bounds for one registered variable block."""

    variable_name: str
    lower: Any
    upper: Any

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "set_variable_bounds",
            "variable_name": str(self.variable_name),
            "lower": _json_friendly_value(self.lower),
            "upper": _json_friendly_value(self.upper),
        }


@dataclass(frozen=True)
class ChangeVariableBounds:
    """Change finite bounds for one registered variable block."""

    variable_name: str
    lower_delta: Any = 0.0
    upper_delta: Any = 0.0

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "change_variable_bounds",
            "variable_name": str(self.variable_name),
            "lower_delta": _json_friendly_value(self.lower_delta),
            "upper_delta": _json_friendly_value(self.upper_delta),
        }


@dataclass(frozen=True)
class ScaleQuadraticObjective:
    """Scale the entire quadratic-objective matrix ``Q`` by a constant factor."""

    factor: float

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "scale_quadratic_objective",
            "factor": _json_friendly_value(self.factor),
        }


@dataclass(frozen=True)
class ScaleQuadraticDiagonal:
    """Scale only the diagonal of the quadratic-objective matrix ``Q``.

    A diagonal-only scaling models a surge in individual variances while leaving
    the cross terms unchanged. A factor of at least one always preserves the
    required semidefiniteness; a smaller factor may not, and the supported
    matrix representation checks semidefiniteness exactly when the derived
    representation is built.
    """

    factor: float

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "scale_quadratic_diagonal",
            "factor": _json_friendly_value(self.factor),
        }


def _json_friendly_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Mapping):
        return {
            str(name): _json_friendly_value(item)
            for name, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_friendly_value(item) for item in value]
    array = np.asarray(value)
    if array.ndim == 0:
        return array.item()
    return [_json_friendly_value(item) for item in array.tolist()]
