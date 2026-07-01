"""Problem-handle protocol."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.representations import AnalysisRepresentation
from pyoptexplain.core.results import SolveResult


@runtime_checkable
class ProblemHandle(Protocol):
    """A user-intent preserving gateway to analysis representations."""

    @property
    def constraint_blocks(self) -> list[ConstraintBlock]:
        ...

    def basic_representation(self) -> AnalysisRepresentation:
        ...

    def solve(self, *args: Any, **kwargs: Any) -> SolveResult:
        ...
