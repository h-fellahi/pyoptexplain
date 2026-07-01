"""Shared helpers for problem handles.

These are small, backend-neutral utilities used by the native handles
(CVXPY, Gurobi, Pyomo). They previously existed as identical copies in each
handle module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.utils.names import ensure_unique


def structured_scenario_representation(handle: Any) -> Any:
    """The structured matrix scenario representation for an extractable handle.

    Tries the linear then the quadratic extraction; propagates the handle's
    structure error when the problem cannot be expressed as a matrix.
    """
    from pyoptexplain.representations.matrix_scenario import (
        LinearMatrixScenarioRepresentation,
        QuadraticMatrixScenarioRepresentation,
    )

    try:
        return LinearMatrixScenarioRepresentation.from_matrix(handle.linear_representation())
    except ValueError:
        return QuadraticMatrixScenarioRepresentation.from_matrix(handle.quadratic_representation())


def normalize_constraint_groups(
    groups: Mapping[str, Sequence[str]] | None,
    *,
    known_names: set[str],
) -> dict[str, list[str]]:
    """Validate and normalize a ``{group: [member, ...]}`` constraint-group map.

    Three rules are enforced, all raising ``ValueError``: every member must be a
    known constraint name, members must be unique within a group, and each
    constraint may belong to at most one group.
    """
    return _normalize_named_groups(groups, known_names=known_names, noun="constraint")


def normalize_variable_groups(
    groups: Mapping[str, Sequence[str]] | None,
    *,
    known_names: set[str],
) -> dict[str, list[str]]:
    """Validate and normalize a ``{group: [member, ...]}`` variable-group map.

    Variable-side peer of :func:`normalize_constraint_groups`; the same strict
    contract applies (known names, intra-group uniqueness, single-group
    membership).
    """
    return _normalize_named_groups(groups, known_names=known_names, noun="variable")


def _normalize_named_groups(
    groups: Mapping[str, Sequence[str]] | None,
    *,
    known_names: set[str],
    noun: str,
) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {}
    owner: dict[str, str] = {}
    for group, members in (groups or {}).items():
        group_name = str(group)
        member_names = [str(name) for name in members]
        ensure_unique(member_names, label=f"members of {noun} group {group_name!r}")
        unknown = sorted(set(member_names) - known_names)
        if unknown:
            unknown_list = ", ".join(repr(name) for name in unknown)
            raise ValueError(f"{noun} groups reference unknown names: {unknown_list}.")
        for member in member_names:
            if member in owner:
                raise ValueError(
                    f"{noun} {member!r} belongs to both group "
                    f"{owner[member]!r} and {group_name!r}."
                )
            owner[member] = group_name
        normalized[group_name] = member_names
    return normalized


def select_registered(
    registered: Mapping[str, Any],
    names: Sequence[str] | None,
    *,
    label: str,
) -> dict[str, Any]:
    """Select a subset of registered objects by name, preserving request order.

    ``names=None`` selects everything. Unknown names raise ``KeyError``.
    """
    selected_names = tuple(registered) if names is None else tuple(str(name) for name in names)
    unknown = sorted(set(selected_names) - set(registered))
    if unknown:
        raise KeyError(f"Unknown registered {label} name(s): {', '.join(unknown)}")
    return {name: registered[name] for name in selected_names}


def basic_certificate(
    source: str,
    *,
    limitations: Sequence[str] = (),
) -> RepresentationCertificate:
    """Build the certificate for a native ``basic_representation``.

    A basic representation observes a native solve without claiming any
    structural LP/QP/conic form, so the certificate is always unknown-status
    with the same baseline capabilities; only the ``source`` and
    ``limitations`` differ between handles.
    """
    return RepresentationCertificate(
        representation_kind="basic_representation",
        problem_class="unknown",
        status="unknown",
        source=source,
        capabilities=("solve", "basic_report", "block_report"),
        limitations=tuple(limitations),
    )


def bound_blocks_and_mappings(
    variable_names: Sequence[str],
    bounds: Sequence[tuple[Any, Any]] | None,
) -> tuple[list[ConstraintBlock], dict[str, tuple[RepresentationRef, ...]]]:
    """Build variable-bound blocks and their representation refs.

    Each finite lower/upper bound becomes one ``ConstraintBlock`` and one
    ``variable_bound`` ref. Returns ``(blocks, mappings)`` keyed by block id;
    callers merge ``mappings`` into their own block-mapping dict.
    """
    if bounds is None:
        return [], {}
    if len(bounds) != len(variable_names):
        raise ValueError(
            f"bounds must have length {len(variable_names)}; got {len(bounds)}."
        )
    blocks: list[ConstraintBlock] = []
    mappings: dict[str, tuple[RepresentationRef, ...]] = {}
    for index, (name, bound) in enumerate(zip(variable_names, bounds)):
        if len(bound) != 2:
            raise ValueError(f"bounds[{index}] must be a pair.")
        lower, upper = bound
        for bound_type, value in (("lower", lower), ("upper", upper)):
            if value is None:
                continue
            block = _bound_block(name, variable_index=index, bound_type=bound_type, value=value)
            blocks.append(block)
            mappings[block.id] = (
                _bound_ref(name, variable_index=index, bound_type=bound_type),
            )
    return blocks, mappings


def _bound_block(
    variable_name: str,
    *,
    variable_index: int,
    bound_type: str,
    value: Any,
) -> ConstraintBlock:
    return ConstraintBlock(
        id=f"bound:{variable_name}:{bound_type}",
        name=f"{variable_name}_{bound_type}_bound",
        kind=f"variable_{bound_type}_bound",
        metadata={
            "variable_name": variable_name,
            "variable_index": variable_index,
            "bound_type": bound_type,
            "value": float(value),
        },
    )


def _bound_ref(
    variable_name: str,
    variable_index: int,
    *,
    bound_type: str,
) -> RepresentationRef:
    return RepresentationRef(
        kind="variable_bound",
        identifier=f"{variable_name}:{bound_type}",
        metadata={
            "variable_name": variable_name,
            "variable_index": variable_index,
            "bound_type": bound_type,
        },
    )
