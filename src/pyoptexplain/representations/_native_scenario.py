"""Shared helpers for the native attribute-mutating scenario representations.

Gurobi and CPLEX expose the same reversible state (constraint RHS, objective
coefficients, variable lower/upper bounds) keyed by block name, and accept the
same reversible change types. These helpers let both reps touch only the blocks a
scenario actually changes — restoring the previously touched blocks and writing
the current ones — instead of rewriting the whole model state every scenario.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pyoptexplain.analysis.experiments import ChangeRHS, RelaxConstraint, RemoveConstraint
from pyoptexplain.core.changes import (
    ChangeObjectiveCoefficient,
    ChangeVariableBounds,
    SetObjectiveCoefficient,
    SetVariableBounds,
)

# The four reversible state categories shared by the native commercial reps.
STATE_CATEGORIES = ("rhs", "objective", "lower", "upper")


def touched_blocks(changes: Sequence[Any]) -> dict[str, set[str]]:
    """Map a scenario's changes to the state categories and block names they touch.

    Every accepted change is a reversible attribute on one named block, so the set
    of entities a scenario perturbs is known up front and is typically tiny.
    """
    touched: dict[str, set[str]] = {category: set() for category in STATE_CATEGORIES}
    for change in changes:
        if isinstance(change, (ChangeRHS, RelaxConstraint, RemoveConstraint)):
            # A RemoveConstraint freed in place pushes the block's RHS to the
            # unbounded side; one routed to the rebuild fallback touches nothing
            # here, so flagging it as an RHS touch is harmless either way.
            touched["rhs"].add(str(change.constraint_name))
        elif isinstance(change, (SetObjectiveCoefficient, ChangeObjectiveCoefficient)):
            touched["objective"].add(str(change.variable_name))
        elif isinstance(change, (SetVariableBounds, ChangeVariableBounds)):
            touched["lower"].add(str(change.variable_name))
            touched["upper"].add(str(change.variable_name))
    return touched


def subset_state(baseline: dict[str, Any], touched: dict[str, set[str]]) -> dict[str, Any]:
    """Copy only the touched blocks out of the baseline, as a mutable working state.

    ``_change_state`` reads and writes a block's own entry only, so a partial copy
    of the touched blocks is sufficient to compute their new values.
    """
    return {
        category: {
            name: _copy_value(baseline[category][name])
            for name in names
            if name in baseline[category]
        }
        for category, names in touched.items()
    }


def stale_blocks(
    previous: dict[str, set[str]], current: dict[str, set[str]]
) -> dict[str, set[str]]:
    """Blocks dirtied by the previous scenario that the current one does not retouch."""
    return {
        category: previous.get(category, set()) - current[category]
        for category in STATE_CATEGORIES
    }


def _copy_value(value: Any) -> Any:
    return list(value) if isinstance(value, list) else value
