"""Base types for block-level representation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import pandas as pd

from pyoptexplain.analysis.workflows.batch import execution_provenance
from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation


class BlockExperiment(Protocol):
    """Typed deterministic representation experiment.

    Each experiment declares its ``target_type`` (e.g. ``"constraint_block"`` or
    ``"variable_integrality"``) so that result-rendering code can stay generic.
    """

    target_type: ClassVar[str]

    def describe(self) -> dict[str, Any]:
        ...

    def apply(self, representation: Any) -> Any:
        ...


@dataclass
class ExperimentResult:
    """Base-versus-derived result for one typed experiment."""

    experiment: BlockExperiment
    representation: Any
    result: SolveResult
    base_result: SolveResult
    target_block_id: str | None = None

    @property
    def objective_change(self) -> float | None:
        """Return derived objective minus base objective when both are available."""
        if (
            self.result.objective_value is None
            or self.base_result.objective_value is None
        ):
            return None
        return self.result.objective_value - self.base_result.objective_value

    def to_dict(self) -> dict[str, Any]:
        """Return a provenance-rich comparison row for the experiment."""
        certificate = getattr(self.representation, "certificate", None)
        certificate_metadata = {} if certificate is None else dict(certificate.metadata)
        constraint_name = getattr(self.experiment, "constraint_name", None)
        variable_names = getattr(self.experiment, "variable_names", None)
        variable_name = getattr(self.experiment, "variable_name", None)
        group_name = getattr(self.experiment, "group_name", None)
        return {
            "experiment_type": type(self.experiment).__name__,
            "target_type": self.experiment.target_type,
            "constraint_name": constraint_name,
            "block_name": constraint_name,
            "variable_names": None if variable_names is None else list(variable_names),
            "variable_name": variable_name,
            "group_name": group_name,
            "block_id": self.target_block_id or self._block_id(),
            "delta": _serializable_delta(getattr(self.experiment, "delta", None)),
            "status": self.result.status,
            "success": self.result.success,
            "base_objective_value": self.base_result.objective_value,
            "objective_value": self.result.objective_value,
            "objective_change": self.objective_change,
            "integrality_gap_absolute": self._integrality_gap_absolute(),
            "integrality_gap_relative": self._integrality_gap_relative(),
            "best_bound": self.result.best_bound,
            "mip_gap": self.result.mip_gap,
            "node_count": self.result.node_count,
            "certificate_source": None if certificate is None else certificate.source,
            "certificate_status": None if certificate is None else certificate.status,
            "transformation_count": len(
                certificate_metadata.get("transformation_history", ())
            ),
            **execution_provenance(self.result),
        }

    def to_frame(self) -> pd.DataFrame:
        """Return the experiment comparison as a one-row dataframe."""
        return pd.DataFrame([self.to_dict()])

    def _integrality_gap_absolute(self) -> float | None:
        if self.experiment.target_type != "variable_integrality":
            return None
        if self.representation.certificate.problem_class not in {"lp", "qp"}:
            return None
        if self.result.status != "optimal" or self.base_result.status != "optimal":
            return None
        if self.result.objective_value is None or self.base_result.objective_value is None:
            return None
        return abs(self.result.objective_value - self.base_result.objective_value)

    def _integrality_gap_relative(self) -> float | None:
        gap = self._integrality_gap_absolute()
        if gap is None or self.base_result.objective_value is None:
            return None
        scale = abs(self.base_result.objective_value)
        return gap / scale if scale > 0.0 else None

    def _block_id(self) -> str | None:
        constraint_name = getattr(self.experiment, "constraint_name", None)
        if constraint_name is None:
            return None
        for block in self.representation.constraint_blocks:
            if block.name == constraint_name:
                return block.id
        return None


# --- Shared helpers ---------------------------------------------------------

def _ensure_matrix_representation(representation: Any) -> None:
    if not isinstance(
        representation,
        (LinearMatrixRepresentation, QuadraticMatrixRepresentation),
    ):
        raise ValueError(
            "This experiment requires LinearMatrixRepresentation or "
            "QuadraticMatrixRepresentation."
        )


def _serializable_delta(value: Any) -> float | list[float] | None:
    if value is None:
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [float(item) for item in value]
    return float(value)
