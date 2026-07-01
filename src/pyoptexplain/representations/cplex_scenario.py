"""Native docplex (CPLEX) scenario mutation surface.

Each registered variable/constraint is a single docplex object, so the scenario
state is one scalar per name. Changes are applied to the live model
(`obj.set_coefficient`, `var.lb/ub`, `ct.rhs`) and reversed from a snapshot by the
scenario engine. Nothing here imports docplex; it operates on objects handed in
by the handle.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyoptexplain.analysis.experiments import ChangeRHS, RelaxConstraint, RemoveConstraint
from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.core.changes import (
    ChangeObjectiveCoefficient,
    ChangeVariableBounds,
    SetObjectiveCoefficient,
    SetVariableBounds,
)
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.solvers import SolveParameters
from pyoptexplain.representations._native_scenario import (
    STATE_CATEGORIES,
    stale_blocks,
    subset_state,
    touched_blocks,
)


@dataclass
class CplexScenarioRepresentation:
    """Analysis-ready selection of reversible native docplex attributes."""

    model: Any
    variables: Mapping[str, Any]
    constraints: Mapping[str, Any]
    constraint_groups: Mapping[str, Sequence[str]]
    solve_callback: Callable[..., SolveResult]
    constraint_blocks: Sequence[ConstraintBlock]
    metadata: Mapping[str, Any] | None = None
    certificate: RepresentationCertificate | None = None
    ablation_callback: Callable[[str], Any] | None = None

    representation_kind = "cplex_scenario"

    def __post_init__(self) -> None:
        self.variables = dict(self.variables)
        self.constraints = dict(self.constraints)
        self.constraint_groups = {
            str(group): [str(name) for name in members]
            for group, members in self.constraint_groups.items()
        }
        self.constraint_blocks = list(self.constraint_blocks)
        self.metadata = dict(self.metadata or {})
        # Block names deviating from baseline after the last applied scenario, so
        # the next scenario restores only those instead of the whole model (docplex
        # per-element setters are slow, so this matters most here).
        self._dirty: dict[str, set[str]] = {}
        if self.certificate is None:
            self.certificate = _scenario_certificate(
                self.constraints, self.constraint_blocks
            )
        elif self.certificate.representation_kind != self.representation_kind:
            raise ValueError(
                "certificate.representation_kind must be 'cplex_scenario'."
            )

    def solve(self, options: SolveParameters | None = None) -> SolveResult:
        return self.solve_callback(options=options)

    def with_removed_block(self, constraint_name: str) -> Any:
        # Structural removal: rebuild a fresh scenario representation on a cloned,
        # ablated model (the rebuild fallback used when a block cannot be freed in
        # place). The live model the caller holds is left untouched.
        if self.ablation_callback is None:
            raise ValueError(
                "This CPLEX scenario representation does not support block ablation."
            )
        return self.ablation_callback(str(constraint_name))

    def _rebuild_constraint_names(self, changes: Sequence[Any]) -> list[str]:
        """Removal targets that cannot be freed in place and need a model rebuild.

        A linear inequality is freed in place by pushing its RHS to the unbounded
        side; quadratic constraints (docplex rejects an in-place RHS edit on them),
        equalities and every other kind route to the structural rebuild fallback.
        """
        names = []
        for change in changes:
            if isinstance(change, RemoveConstraint):
                name = _known(change.constraint_name, self.constraints, label="constraint")
                if not _is_fast_removable(self.constraints[name]):
                    names.append(name)
        return names

    def _snapshot_state(self) -> dict[str, Any]:
        objective = _objective_linear(self.model)
        infinity = self.model.infinity
        return {
            "objective": {
                name: float(objective.get_coef(variable))
                for name, variable in self.variables.items()
            },
            "lower": {
                name: _finite_or_none(variable.lb, infinity)
                for name, variable in self.variables.items()
            },
            "upper": {
                name: _finite_or_none(variable.ub, infinity)
                for name, variable in self.variables.items()
            },
            "rhs": {
                name: float(constraint.cplex_num_rhs())
                for name, constraint in self.constraints.items()
                if _is_linear_constraint(constraint)
            },
        }

    def _restore_state(self, state: Mapping[str, Any]) -> None:
        # Full restore (every block): used to reset the model to baseline at the
        # end of a scenario loop. Per-scenario writes go through ``_write_blocks``.
        self._write_blocks(state, {category: set(state.get(category, {})) for category in STATE_CATEGORIES})
        self._dirty = {}

    def _write_blocks(self, source: Mapping[str, Any], names: Mapping[str, set[str]]) -> None:
        infinity = self.model.infinity
        if names["objective"]:
            objective = _objective_linear(self.model)
            for name in names["objective"]:
                objective.set_coefficient(self.variables[name], source["objective"][name])
        for name in names["lower"]:
            value = source["lower"][name]
            self.variables[name].lb = -infinity if value is None else value
        for name in names["upper"]:
            value = source["upper"][name]
            self.variables[name].ub = infinity if value is None else value
        for name in names["rhs"]:
            self.constraints[name].rhs = source["rhs"][name]

    def _validate_changes(self, changes: Sequence[Any], baseline: Mapping[str, Any]) -> None:
        # Validate against a copy of only the touched blocks (the checks in
        # ``_change_state`` are block-local), not the whole baseline.
        state = subset_state(dict(baseline), touched_blocks(changes))
        for change in changes:
            _change_state(self, change, state)

    def _apply_changes(self, changes: Sequence[Any], baseline: Mapping[str, Any]) -> None:
        # Minimal-touch chaining: restore the blocks the previous scenario dirtied
        # and left untouched here, then write only this scenario's blocks to their
        # absolute baseline+delta targets — O(changes) docplex setter calls, not
        # O(model), which is the dominant CPLEX scenario cost.
        touched = touched_blocks(changes)
        state = subset_state(dict(baseline), touched)
        for change in changes:
            _change_state(self, change, state)
        self._write_blocks(baseline, stale_blocks(self._dirty, touched))
        self._write_blocks(state, touched)
        self._dirty = touched


def _scenario_certificate(
    constraints: Mapping[str, Any], blocks: Sequence[ConstraintBlock]
) -> RepresentationCertificate:
    block_by_name = {block.name: block for block in blocks}
    mappings = {
        block_by_name[name].id: (
            RepresentationRef(kind="cplex_constraint_component", identifier=name),
        )
        for name in constraints
    }
    return RepresentationCertificate(
        representation_kind="cplex_scenario",
        problem_class="cplex_native",
        status="verified",
        source="cplex_handle_registration",
        block_mappings=mappings,
        capabilities=("solve", "scenario_analysis", "block_report"),
        limitations=(
            "Scenario execution restores modeled attributes but does not restore "
            "the native docplex model's cached solution values.",
            "RHS scenarios are supported for linear constraint blocks only.",
        ),
    )


def _change_state(
    representation: CplexScenarioRepresentation, change: Any, state: dict[str, Any]
) -> None:
    if isinstance(change, (ChangeRHS, RelaxConstraint)):
        name = _known(change.constraint_name, representation.constraints, label="constraint")
        if name not in state["rhs"]:
            raise ValueError(
                f"CPLEX RHS scenarios require a linear constraint block; "
                f"{name!r} is not one."
            )
        delta = _scalar(
            change.delta,
            label=f"constraint change for {name!r}",
            nonnegative=isinstance(change, RelaxConstraint),
        )
        sense = representation.constraints[name].sense.name
        if isinstance(change, RelaxConstraint):
            if sense == "EQ":
                raise ValueError(
                    "CPLEX native RelaxConstraint supports inequality blocks only."
                )
            state["rhs"][name] += delta if sense == "LE" else -delta
        else:
            state["rhs"][name] += delta
        return
    if isinstance(change, RemoveConstraint):
        name = _known(change.constraint_name, representation.constraints, label="constraint")
        constraint = representation.constraints[name]
        if _is_fast_removable(constraint):
            # Fast route: free the inequality row to its unbounded side. The
            # snapshot round-trips the finite baseline on restore. The freed row
            # stays in the solve report as inactive (slack present, zero dual),
            # differing by design from the rebuild fallback, which drops it.
            infinity = representation.model.infinity
            state["rhs"][name] = infinity if constraint.sense.name == "LE" else -infinity
        # Otherwise this removal needs a structural rebuild, which the execution
        # loop performs against a cloned, ablated model; nothing changes in place.
        return
    if isinstance(change, (SetObjectiveCoefficient, ChangeObjectiveCoefficient)):
        if _has_quadratic_objective(representation.model):
            raise ValueError(
                "CPLEX native objective-coefficient scenarios are not supported for "
                "a quadratic objective (docplex does not register an in-place linear-"
                "coefficient edit on a QuadExpr with the solver); use the matrix "
                "quadratic_representation() instead."
            )
        name = _known(change.variable_name, representation.variables, label="variable")
        is_set = isinstance(change, SetObjectiveCoefficient)
        value = _scalar(
            change.value if is_set else change.delta,
            label=f"objective coefficient for {name!r}",
        )
        state["objective"][name] = value if is_set else state["objective"][name] + value
        return
    if isinstance(change, SetVariableBounds):
        name = _known(change.variable_name, representation.variables, label="variable")
        lower = _bound(change.lower, label=f"lower bound for {name!r}")
        upper = _bound(change.upper, label=f"upper bound for {name!r}")
        _validate_bounds(lower, upper, name=name)
        state["lower"][name], state["upper"][name] = lower, upper
        return
    if isinstance(change, ChangeVariableBounds):
        name = _known(change.variable_name, representation.variables, label="variable")
        lower_delta = _scalar(change.lower_delta, label=f"lower-bound delta for {name!r}")
        upper_delta = _scalar(change.upper_delta, label=f"upper-bound delta for {name!r}")
        lower, upper = state["lower"][name], state["upper"][name]
        if (lower is None and lower_delta != 0.0) or (upper is None and upper_delta != 0.0):
            raise ValueError(
                f"Cannot apply a nonzero delta to an unbounded CPLEX variable {name!r}."
            )
        lower = None if lower is None else lower + lower_delta
        upper = None if upper is None else upper + upper_delta
        _validate_bounds(lower, upper, name=name)
        state["lower"][name], state["upper"][name] = lower, upper
        return
    raise ValueError(
        f"CPLEX native scenarios do not support change type {type(change).__name__!r}; "
        "expected ChangeRHS, RelaxConstraint, SetObjectiveCoefficient, "
        "ChangeObjectiveCoefficient, SetVariableBounds, or ChangeVariableBounds."
    )


def _known(name: str, registered: Mapping[str, Any], *, label: str) -> str:
    name = str(name)
    if name not in registered:
        raise KeyError(f"Unknown selected CPLEX {label} name: {name}")
    return name


def _scalar(value: Any, *, label: str, nonnegative: bool = False) -> float:
    array = np.asarray(value, dtype=float)
    if array.ndim != 0:
        raise ValueError(f"{label} must be a scalar.")
    number = float(array)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite.")
    if nonnegative and number < 0:
        raise ValueError(f"{label} must be nonnegative.")
    return number


def _bound(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    return _scalar(value, label=label)


def _validate_bounds(lower: float | None, upper: float | None, *, name: str) -> None:
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(
            f"CPLEX variable {name!r} has a lower bound above its upper bound."
        )


def _finite_or_none(value: Any, infinity: float) -> float | None:
    number = float(value)
    if number >= infinity or number <= -infinity:
        return None
    return number


def _objective_linear(model: Any) -> Any:
    """The objective's linear part, which carries the per-variable coefficients.

    A quadratic objective is a docplex ``QuadExpr`` whose ``linear_part`` is the
    mutable ``LinearExpr`` of linear coefficients (its quadratic terms are not
    scenario-mutable); a linear objective already exposes the coefficients itself.
    """
    objective = model.get_objective_expr()
    return objective.linear_part if hasattr(objective, "linear_part") else objective


def _has_quadratic_objective(model: Any) -> bool:
    objective = model.get_objective_expr()
    return hasattr(objective, "iter_quad_triplets") and any(
        True for _ in objective.iter_quad_triplets()
    )


def _is_linear_constraint(constraint: Any) -> bool:
    # Exclude quadratic constraints, which also expose ``cplex_num_rhs``/``sense``
    # but are not RHS-mutable linear blocks (``is_linear()`` is False for them).
    return (
        hasattr(constraint, "cplex_num_rhs")
        and hasattr(constraint, "sense")
        and bool(constraint.is_linear())
    )


def _is_fast_removable(constraint: Any) -> bool:
    # A linear inequality is the only block docplex lets us free in place (a
    # quadratic constraint rejects an RHS edit); everything else rebuilds.
    return _is_linear_constraint(constraint) and constraint.sense.name in {"LE", "GE"}
