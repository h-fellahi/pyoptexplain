"""Basic unknown-structure representation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.certificates import RepresentationCertificate
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.solvers import SolveParameters
from pyoptexplain.utils.names import ensure_unique

BASIC_REPRESENTATION_KIND = "basic_representation"
_BASIC_CERTIFICATE = RepresentationCertificate(
    representation_kind=BASIC_REPRESENTATION_KIND,
    problem_class="unknown",
    status="unknown",
    source="basic_representation",
    capabilities=("solve", "basic_report", "block_report"),
    limitations=(
        "No structural LP/QP/conic claims.",
        "No representation-level mappings are available.",
    ),
)


@dataclass
class BasicProblemRepresentation:
    """Minimal observable representation for problems with unknown structure."""

    native_object: Any = None
    solve_callback: Callable[..., SolveResult] | None = None
    ablation_callback: (
        Callable[[str], BasicProblemRepresentation | SolveResult] | None
    ) = None
    constraint_blocks: Sequence[ConstraintBlock] = ()
    constraint_groups: Mapping[str, Sequence[str]] | None = None
    certificate: RepresentationCertificate | None = None
    metadata: Mapping[str, Any] | None = None

    representation_kind = BASIC_REPRESENTATION_KIND

    def __post_init__(self) -> None:
        self.constraint_blocks = list(self.constraint_blocks)
        ensure_unique(
            [block.id for block in self.constraint_blocks],
            label="constraint block ids",
        )
        ensure_unique(
            [block.name for block in self.constraint_blocks],
            label="constraint block names",
        )
        self.constraint_groups = {
            str(group_name): [str(name) for name in members]
            for group_name, members in (self.constraint_groups or {}).items()
        }
        self.metadata = dict(self.metadata or {})
        if self.certificate is None:
            self.certificate = self._default_certificate()
        elif self.certificate.representation_kind != self.representation_kind:
            raise ValueError(
                "certificate.representation_kind must match the representation."
            )

    @classmethod
    def from_object(cls, native_object: Any, *, solve_method: str = "solve", constraint_blocks: Sequence[ConstraintBlock] = (), metadata: Mapping[str, Any] | None = None) -> BasicProblemRepresentation:
        if not hasattr(native_object, solve_method):
            raise AttributeError(
                f"native_object does not expose solve method {solve_method!r}."
            )
        return cls(
            native_object=native_object,
            solve_callback=getattr(native_object, solve_method),
            constraint_blocks=constraint_blocks,
            metadata=metadata,
        )

    def solve(self, options: SolveParameters | None = None) -> SolveResult:
        callback = self.solve_callback
        if callback is None and self.native_object is not None:
            callback = getattr(self.native_object, "solve", None)
        if callback is None:
            raise ValueError(
                "BasicProblemRepresentation requires a solve_callback or "
                "native_object.solve()."
            )
        result = _call_solve(callback, options)
        if not isinstance(result, SolveResult):
            raise TypeError(
                "BasicProblemRepresentation solve callback must return SolveResult."
            )
        result.metadata.setdefault("representation_kind", self.representation_kind)
        return result

    def with_removed_block(self, constraint_name: str) -> BasicProblemRepresentation:
        if self.ablation_callback is None:
            raise ValueError(
                "BasicProblemRepresentation does not support block ablation."
            )
        ablated = self.ablation_callback(constraint_name)
        if isinstance(ablated, BasicProblemRepresentation):
            return ablated
        if isinstance(ablated, SolveResult):
            return BasicProblemRepresentation(
                native_object=self.native_object,
                solve_callback=lambda options=None: ablated,
                constraint_blocks=[
                    block
                    for block in self.constraint_blocks
                    if block.name != constraint_name
                ],
                certificate=self.certificate,
                metadata=self.metadata,
            )
        raise TypeError(
            "BasicProblemRepresentation ablation_callback must return "
            "BasicProblemRepresentation or SolveResult."
        )

    def with_removed_constraint_group(
        self, group_name: str
    ) -> BasicProblemRepresentation:
        """Remove every constraint block in the named group, one at a time.

        Grouping and grouped ablation are structure-independent, so a basic
        representation supports them at parity with the matrix representations.
        Members are removed iteratively through :meth:`with_removed_block`; each
        step composes on the already-reduced representation, so the underlying
        ``ablation_callback`` must keep supporting ablation (the native handles
        re-install one over the reduced model).
        """
        group_name = str(group_name)
        if group_name not in self.constraint_groups:
            raise KeyError(f"Unknown constraint group {group_name!r}.")
        members = list(self.constraint_groups[group_name])
        if not members:
            raise ValueError(f"Constraint group {group_name!r} has no members.")
        current = self
        for member in members:
            current = current.with_removed_block(member)
        return current

    def _default_certificate(self) -> RepresentationCertificate:
        return _BASIC_CERTIFICATE


def _call_solve(callback: Callable[..., SolveResult], options: SolveParameters | None) -> SolveResult:
    try:
        return callback(options=options)
    except TypeError as exc:
        try:
            return callback()
        except TypeError:
            raise exc
