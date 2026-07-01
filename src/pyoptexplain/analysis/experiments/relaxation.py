"""Constraint relaxation and integrality-relaxation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import pandas as pd

from pyoptexplain.analysis.experiments.base import (
    ExperimentResult,
    _ensure_matrix_representation,
)
from pyoptexplain.core.changes import _json_friendly_value
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation


@dataclass(frozen=True)
class ChangeRHS:
    """Change the RHS of every row mapped to a constraint block."""

    target_type: ClassVar[str] = "constraint_block"

    constraint_name: str
    delta: Any

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "change_rhs",
            "block_name": self.constraint_name,
            "delta": _json_friendly_value(self.delta),
        }

    def apply(self, representation: Any) -> Any:
        _ensure_matrix_representation(representation)
        return representation.with_changed_block_rhs(
            self.constraint_name,
            delta=self.delta,
        )


@dataclass(frozen=True)
class RelaxConstraint:
    """Relax every row mapped to a constraint block."""

    target_type: ClassVar[str] = "constraint_block"

    constraint_name: str
    delta: Any

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "relax_block",
            "block_name": self.constraint_name,
            "delta": _json_friendly_value(self.delta),
        }

    def apply(self, representation: Any) -> Any:
        _ensure_matrix_representation(representation)
        return representation.with_relaxed_block(
            self.constraint_name,
            delta=self.delta,
        )


@dataclass(frozen=True)
class RelaxIntegrality:
    """Relax all or selected discrete variables."""

    target_type: ClassVar[str] = "variable_integrality"

    variable_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.variable_names is not None:
            object.__setattr__(
                self,
                "variable_names",
                tuple(str(name) for name in self.variable_names),
            )

    def describe(self) -> dict[str, Any]:
        return {
            "operation": "relax_integrality",
            "variable_names": None
            if self.variable_names is None
            else list(self.variable_names),
        }

    def apply(self, representation: Any) -> Any:
        if not isinstance(
            representation,
            (LinearMatrixRepresentation, QuadraticMatrixRepresentation),
        ):
            raise ValueError("Integrality relaxation requires a matrix representation.")
        return representation.with_relaxed_integrality(self.variable_names)


@dataclass
class RelaxationCurve:
    """Ordered results for repeated relaxation of one constraint block."""

    constraint_name: str
    deltas: list[Any]
    results: list[ExperimentResult]

    def to_frame(self) -> pd.DataFrame:
        """Return one comparison row per relaxation delta."""
        if not self.results:
            return pd.DataFrame(columns=_RELAXATION_CURVE_COLUMNS)
        return pd.concat(
            [result.to_frame() for result in self.results],
            ignore_index=True,
        )

    @property
    def dataframe(self) -> pd.DataFrame:
        """Alias-like dataframe view of :meth:`to_frame` for notebook display."""
        return self.to_frame()


_RELAXATION_CURVE_COLUMNS = [
    "experiment_type",
    "target_type",
    "constraint_name",
    "block_name",
    "variable_names",
    "variable_name",
    "group_name",
    "block_id",
    "delta",
    "status",
    "success",
    "base_objective_value",
    "objective_value",
    "objective_change",
    "integrality_gap_absolute",
    "integrality_gap_relative",
    "best_bound",
    "mip_gap",
    "node_count",
    "certificate_source",
    "certificate_status",
    "transformation_count",
    "execution_mode",
    "session_reused",
    "session_solver_state_reuse",
    "session_fallback_reason",
]
