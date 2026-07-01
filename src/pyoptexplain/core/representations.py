"""Analysis-representation protocol."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.certificates import RepresentationCertificate
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.solvers import SolveParameters

BlockObservationProvider = Callable[
    [SolveResult],
    tuple[Mapping[str, float], Mapping[str, float], Mapping[str, float]],
]


@runtime_checkable
class AnalysisRepresentation(Protocol):
    representation_kind: str
    constraint_blocks: list[ConstraintBlock]
    certificate: RepresentationCertificate

    def solve(self, options: SolveParameters | None = None) -> SolveResult:
        ...
