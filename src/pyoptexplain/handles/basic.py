"""Problem handle for objects with only basic observable behavior."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.basic import BasicProblemRepresentation


class BasicProblemHandle:
    """Handle for native objects that only expose a basic representation."""

    def __init__(
        self,
        *,
        native_object: Any = None,
        solve_callback: Callable[..., SolveResult] | None = None,
        ablation_callback: (
            Callable[[str], BasicProblemRepresentation | SolveResult] | None
        ) = None,
        constraint_blocks: Sequence[ConstraintBlock] = (),
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.native_object = native_object
        self.solve_callback = solve_callback
        self.ablation_callback = ablation_callback
        self._constraint_blocks = list(constraint_blocks)
        self.constraint_groups = dict(constraint_groups or {})
        self.metadata = dict(metadata or {})

    @property
    def constraint_blocks(self) -> list[ConstraintBlock]:
        return list(self._constraint_blocks)

    def basic_representation(self) -> BasicProblemRepresentation:
        return BasicProblemRepresentation(
            native_object=self.native_object,
            solve_callback=self.solve_callback,
            ablation_callback=self.ablation_callback,
            constraint_blocks=self._constraint_blocks,
            constraint_groups=self.constraint_groups,
            metadata=self.metadata,
        )

    def solve(self, *args: Any, **kwargs: Any) -> SolveResult:
        return self.basic_representation().solve(*args, **kwargs)
