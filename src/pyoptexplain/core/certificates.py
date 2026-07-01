"""Representation certificates and block mappings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_STRUCTURAL_CAPABILITIES = {
    "solve_lp",
    "solve_qp",
    "solve_mip",
    "solve_miqp",
    "lp_duals",
    "qp_duals",
    "block_experiments",
    "classical_sensitivity",
    "scenario_analysis",
    "perturbation_robustness",
    "integrality_relaxation",
}


@dataclass(frozen=True)
class RepresentationRef:
    """A typed reference into one analysis representation."""

    kind: str
    identifier: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", str(self.kind))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class RepresentationCertificate:
    """Trust record for an analysis representation, including block mappings."""

    representation_kind: str
    problem_class: str
    status: str
    source: str
    block_mappings: Mapping[str, Sequence[RepresentationRef]] = field(
        default_factory=dict
    )
    internal_mappings: Mapping[str, Sequence[RepresentationRef]] = field(
        default_factory=dict
    )
    capabilities: Sequence[str] = ()
    warnings: Sequence[str] = ()
    limitations: Sequence[str] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "representation_kind", str(self.representation_kind))
        object.__setattr__(self, "problem_class", str(self.problem_class))
        object.__setattr__(self, "status", str(self.status))
        object.__setattr__(self, "source", str(self.source))
        object.__setattr__(
            self,
            "block_mappings",
            {
                str(block_id): tuple(refs)
                for block_id, refs in self.block_mappings.items()
            },
        )
        object.__setattr__(
            self,
            "internal_mappings",
            {
                str(component_id): tuple(refs)
                for component_id, refs in self.internal_mappings.items()
            },
        )
        object.__setattr__(
            self,
            "capabilities",
            tuple(str(capability) for capability in self.capabilities),
        )
        object.__setattr__(
            self,
            "warnings",
            tuple(str(warning) for warning in self.warnings),
        )
        object.__setattr__(
            self,
            "limitations",
            tuple(str(limitation) for limitation in self.limitations),
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def is_verified(self) -> bool:
        return self.status == "verified"

    def allows(self, capability: str) -> bool:
        return self.capability_denial_reason(capability) is None

    def capability_denial_reason(self, capability: str) -> str | None:
        capability = str(capability)
        if capability not in self.capabilities:
            return f"Certificate does not list capability {capability!r}."
        if self.status in {"verified", "asserted"}:
            return None
        if capability not in _STRUCTURAL_CAPABILITIES:
            return None
        return (
            f"Certificate status is {self.status!r}; capability {capability!r} "
            "requires a verified or asserted analysis-ready representation."
        )

    def refs_for(self, block_id: str) -> tuple[RepresentationRef, ...]:
        return tuple(self.block_mappings.get(block_id, ()))
