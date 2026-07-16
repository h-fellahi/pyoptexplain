"""Structured at-scale scenario representations.

Returned by ``scenario_representation(extract_structure=True)`` when a handle's
problem is extractable. These are matrix representations specialised for repeated
solves: each case is derived by a lean clone that updates only the changed arrays
and shares everything else, skipping the per-case certificate rebuild and
re-validation that the analytical matrix representation performs. They route to
the structured scenario path (immutable per-case derivation plus a reusable solver
session, no native snapshot/restore).

The lean fast path is not limited to right-hand-side shifts. Any change that
edits only a bound-type vector while leaving the constraint matrix, the quadratic
matrix, the objective, the integrality flags, and every dimension intact stays on
this path: it preserves the representation certificate (reused, not rebuilt) and
keeps the reusable solver session compatible. A small registry of per-change
handlers identifies and applies these edits. Changes that alter the problem's
structure (an equality relaxation or removal, an integrality relaxation, an
objective-coefficient change) fall back to the full per-case derivation.
"""

from __future__ import annotations

import dataclasses
from functools import cached_property
from typing import Any

import numpy as np

from pyoptexplain.analysis.experiments import (
    ChangeRHS,
    RelaxConstraint,
    RemoveConstraint,
)
from pyoptexplain.core.changes import ChangeVariableBounds, SetVariableBounds
from pyoptexplain.representations.linear_matrix import (
    LinearMatrixRepresentation,
    _block_rhs_values,
    _finite_scalar,
    _normalized_variable_bounds,
    _ordered_row_indexes,
)
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation


class _LeanChange:
    """One lean-eligible scenario change: eligibility test plus in-place derivation.

    ``handles`` decides whether the change is a structure-preserving bound-vector
    edit on this representation; ``derive`` mutates an already-cloned scenario
    representation, copying the touched vector once before writing it.
    """

    def handles(self, representation: Any, change: Any) -> bool:
        raise NotImplementedError

    def derive(self, representation: Any, clone: Any, copied: set[str], change: Any) -> None:
        raise NotImplementedError


def _ensure_copied_array(clone: Any, copied: set[str], attr: str) -> np.ndarray:
    """Copy a clone's shared array attribute once before it is written in place."""
    if attr not in copied:
        setattr(clone, attr, np.array(getattr(clone, attr), copy=True))
        copied.add(attr)
    return getattr(clone, attr)


def _ineq_block(representation: Any, change: Any) -> list[int] | None:
    """Return the inequality row indexes for a block, or ``None`` when not lean.

    A change to remove or relax a block stays on the lean path only when the
    block maps exclusively to inequality rows. Equality blocks loosen or vanish
    structurally and route to the full derivation instead.
    """
    target = representation._rhs_rows.get(getattr(change, "constraint_name", None))
    if target is None or target[0] != "b_ub":
        return None
    return target[1]


class _ChangeRHSLean(_LeanChange):
    def handles(self, representation: Any, change: Any) -> bool:
        return isinstance(change, ChangeRHS) and change.constraint_name in representation._rhs_rows

    def derive(self, representation: Any, clone: Any, copied: set[str], change: Any) -> None:
        attr, rows = representation._rhs_rows[change.constraint_name]
        _ensure_copied_array(clone, copied, attr)[rows] += np.asarray(change.delta, dtype=float)


class _RelaxConstraintLean(_LeanChange):
    def handles(self, representation: Any, change: Any) -> bool:
        return isinstance(change, RelaxConstraint) and _ineq_block(representation, change) is not None

    def derive(self, representation: Any, clone: Any, copied: set[str], change: Any) -> None:
        rows = _ineq_block(representation, change)
        values = _block_rhs_values(
            change.delta,
            count=len(rows),
            label=f"RelaxConstraint delta for block {change.constraint_name!r}",
            nonnegative=True,
        )
        _ensure_copied_array(clone, copied, "b_ub")[rows] += values


class _RemoveConstraintLean(_LeanChange):
    """Deactivate an inequality block by freeing its rows (``b_ub`` to infinity).

    Freeing the rows is equivalent to removal for the optimum without changing
    any dimension, so the certificate and the reusable session both stay valid.
    The freed rows still appear in the solve report as inactive (slack present,
    dual zero); this differs by design from the ablation experiment, which drops
    the rows from the report entirely.
    """

    def handles(self, representation: Any, change: Any) -> bool:
        return isinstance(change, RemoveConstraint) and _ineq_block(representation, change) is not None

    def derive(self, representation: Any, clone: Any, copied: set[str], change: Any) -> None:
        rows = _ineq_block(representation, change)
        _ensure_copied_array(clone, copied, "b_ub")[rows] = np.inf


class _SetVariableBoundsLean(_LeanChange):
    def handles(self, representation: Any, change: Any) -> bool:
        return (
            isinstance(change, SetVariableBounds)
            and str(change.variable_name) in representation._variable_positions
        )

    def derive(self, representation: Any, clone: Any, copied: set[str], change: Any) -> None:
        index = representation._variable_positions[str(change.variable_name)]
        lower = (
            None
            if change.lower is None
            else _finite_scalar(change.lower, label=f"lower bound for {change.variable_name!r}")
        )
        upper = (
            None
            if change.upper is None
            else _finite_scalar(change.upper, label=f"upper bound for {change.variable_name!r}")
        )
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(
                f"lower bound {lower} exceeds upper bound {upper} for {change.variable_name!r}."
            )
        _set_clone_bounds(clone, index, lower, upper)


class _ChangeVariableBoundsLean(_LeanChange):
    def handles(self, representation: Any, change: Any) -> bool:
        return (
            isinstance(change, ChangeVariableBounds)
            and str(change.variable_name) in representation._variable_positions
        )

    def derive(self, representation: Any, clone: Any, copied: set[str], change: Any) -> None:
        index = representation._variable_positions[str(change.variable_name)]
        lower, upper = clone.bounds[index]
        lower_change = _finite_scalar(
            change.lower_delta, label=f"lower-bound delta for {change.variable_name!r}"
        )
        upper_change = _finite_scalar(
            change.upper_delta, label=f"upper-bound delta for {change.variable_name!r}"
        )
        if lower_change != 0.0:
            if lower is None:
                raise ValueError(
                    f"Cannot shift the infinite lower bound of {change.variable_name!r}; "
                    "set it explicitly with SetVariableBounds."
                )
            lower = lower + lower_change
        if upper_change != 0.0:
            if upper is None:
                raise ValueError(
                    f"Cannot shift the infinite upper bound of {change.variable_name!r}; "
                    "set it explicitly with SetVariableBounds."
                )
            upper = upper + upper_change
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(
                f"lower bound {lower} exceeds upper bound {upper} for {change.variable_name!r}."
            )
        _set_clone_bounds(clone, index, lower, upper)


def _set_clone_bounds(clone: Any, index: int, lower: float | None, upper: float | None) -> None:
    """Write one variable's bounds on the clone, applying the same binary clamp
    the constructor would so a lean derivation matches the full one exactly."""
    bounds = list(clone.bounds)
    bounds[index] = (lower, upper)
    clone.bounds = _normalized_variable_bounds(clone.variable_types, bounds)


# Order is irrelevant: the handlers' ``handles`` predicates are mutually exclusive
# by change type and block kind.
_LEAN_HANDLERS: tuple[_LeanChange, ...] = (
    _ChangeRHSLean(),
    _RelaxConstraintLean(),
    _RemoveConstraintLean(),
    _SetVariableBoundsLean(),
    _ChangeVariableBoundsLean(),
)


class _StructuredScenarioMixin:
    """Lean per-case derivation shared by the linear and quadratic scenario reps.

    A case made up entirely of structure-preserving bound-vector edits is applied
    by cloning and updating only the touched vectors and reusing the base
    certificate, skipping the constructor's full re-validation of an
    already-validated representation. Any other change falls back to the full
    derivation.
    """

    @cached_property
    def _rhs_rows(self) -> dict[str, tuple[str, list[int]]]:
        # Lazily derived so that every construction path keeps the scenario
        # surface: ``dataclasses.replace`` and explicit subclass constructions
        # run only the dataclass ``__init__`` and never call ``from_matrix``,
        # so a scenario map materialised only there would silently vanish on
        # the first derived case.
        rhs_rows: dict[str, tuple[str, list[int]]] = {}
        for block in self.constraint_blocks:
            refs = self.certificate.refs_for(block.id)
            kinds = {ref.kind for ref in refs}
            if kinds == {"ineq_row"}:
                rhs_rows[block.name] = ("b_ub", _ordered_row_indexes(refs, kind="ineq_row", operation="RHS changes"))
            elif kinds == {"eq_row"}:
                rhs_rows[block.name] = ("b_eq", _ordered_row_indexes(refs, kind="eq_row", operation="RHS changes"))
        return rhs_rows

    @cached_property
    def _variable_positions(self) -> dict[str, int]:
        return {str(name): index for index, name in enumerate(self.variable_names)}

    def _lean_handler_for(self, change: Any) -> _LeanChange | None:
        for handler in _LEAN_HANDLERS:
            if handler.handles(self, change):
                return handler
        return None

    def can_lean(self, changes: Any) -> bool:
        return all(self._lean_handler_for(change) is not None for change in changes)

    def lean_derive(self, changes: Any) -> Any:
        # Share the single base certificate (the one built at extraction); a lean
        # scenario case preserves problem structure and every dimension, only
        # bound-type vector values change.
        clone = object.__new__(type(self))
        clone.__dict__ = dict(self.__dict__)
        copied: set[str] = set()
        for change in changes:
            handler = self._lean_handler_for(change)
            if handler is None:
                raise ValueError(
                    f"Change type {type(change).__name__!r} is not lean-eligible; "
                    "call can_lean before lean_derive."
                )
            handler.derive(self, clone, copied, change)
        return clone


class LinearMatrixScenarioRepresentation(_StructuredScenarioMixin, LinearMatrixRepresentation):
    """At-scale scenario surface over an extracted linear matrix representation."""

    representation_kind = "linear_matrix_scenario"

    @classmethod
    def from_matrix(cls, representation: LinearMatrixRepresentation) -> "LinearMatrixScenarioRepresentation":
        return _from_matrix(cls, representation)


class QuadraticMatrixScenarioRepresentation(_StructuredScenarioMixin, QuadraticMatrixRepresentation):
    """At-scale scenario surface over an extracted quadratic matrix representation."""

    representation_kind = "quadratic_matrix_scenario"
    # A derivation that drops the quadratic term lands on the linear scenario
    # sibling, keeping the at-scale surface (see QuadraticMatrixRepresentation).
    _linear_counterpart = LinearMatrixScenarioRepresentation

    @classmethod
    def from_matrix(cls, representation: QuadraticMatrixRepresentation) -> "QuadraticMatrixScenarioRepresentation":
        return _from_matrix(cls, representation)


def _from_matrix(cls: type, representation: Any) -> Any:
    # Copy the matrix rep's fields verbatim, including its certificate: the
    # structured scenario rep is a matrix rep specialised for repeated solves, so
    # the certificate keeps the base matrix kind (both base classes validate the
    # certificate against the base representation kind, not the subclass).
    instance = cls(**{field.name: getattr(representation, field.name) for field in dataclasses.fields(representation)})
    return instance
