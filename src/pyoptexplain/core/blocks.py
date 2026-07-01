"""User-level model blocks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ConstraintBlock:
    """Atomic practitioner-facing reporting and experiment unit.

    One block may map to several canonical rows or backend components. ``group``
    is only a higher-level label shared by multiple blocks; it does not change
    the block's mapping or make the group an experiment target.
    """

    id: str
    name: str
    kind: str
    group: str | None = None
    native_object: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "kind", str(self.kind))
        if self.group is not None:
            object.__setattr__(self, "group", str(self.group))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class VariableBlock:
    """Atomic practitioner-facing unit for one decision variable.

    Peer of :class:`ConstraintBlock` on the variable side. In a matrix
    representation a variable block corresponds one-to-one with a variable
    column; ``kind`` is a stable descriptor (the live variable *type* lives in
    the representation's ``variable_types``). ``group`` is only a higher-level
    label shared by multiple blocks.
    """

    id: str
    name: str
    kind: str
    group: str | None = None
    native_object: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "kind", str(self.kind))
        if self.group is not None:
            object.__setattr__(self, "group", str(self.group))
        object.__setattr__(self, "metadata", dict(self.metadata))


def block_by_name(blocks: Sequence[ConstraintBlock], name: str) -> ConstraintBlock:
    return _block_lookup(blocks, name, label="constraint")


def variable_block_by_name(blocks: Sequence[VariableBlock], name: str) -> VariableBlock:
    return _block_lookup(blocks, name, label="variable")


def _block_lookup(blocks: Sequence[Any], name: str, *, label: str) -> Any:
    matches = [block for block in blocks if block.name == name]
    if not matches:
        raise KeyError(f"Unknown {label} block {name!r}.")
    if len(matches) > 1:
        raise KeyError(f"{label.capitalize()} block name {name!r} is ambiguous.")
    return matches[0]


def group_for(name: str, groups: Mapping[str, Sequence[str]]) -> str | None:
    """Return the group that lists ``name`` as a member, or ``None``."""
    return next(
        (group for group, members in groups.items() if name in members),
        None,
    )


def constraint_block(
    name: str,
    native_object: Any,
    *,
    kind: str,
    groups: Mapping[str, Sequence[str]],
    metadata: Mapping[str, Any] | None = None,
) -> ConstraintBlock:
    """Build a user-level constraint block with the standard id convention.

    Centralizes the ``constraint:<name>`` id format and group lookup shared by
    the native handles; ``kind`` and ``metadata`` are backend-specific.
    """
    return ConstraintBlock(
        id=f"constraint:{name}",
        name=str(name),
        kind=kind,
        group=group_for(str(name), groups),
        native_object=native_object,
        metadata=metadata or {},
    )


def variable_block(
    name: str,
    native_object: Any = None,
    *,
    kind: str = "decision_variable",
    groups: Mapping[str, Sequence[str]],
    metadata: Mapping[str, Any] | None = None,
) -> VariableBlock:
    """Build a user-level variable block with the standard id convention.

    Centralizes the ``variable:<name>`` id format and group lookup, mirroring
    :func:`constraint_block`. ``kind`` defaults to a stable descriptor because
    the live variable type lives in the representation's ``variable_types``.
    """
    return VariableBlock(
        id=f"variable:{name}",
        name=str(name),
        kind=kind,
        group=group_for(str(name), groups),
        native_object=native_object,
        metadata=metadata or {},
    )
