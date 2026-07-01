"""Native Gurobi scenario mutation surface."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyoptexplain.analysis.experiments import ChangeRHS, RelaxConstraint, RemoveConstraint
from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.changes import (
    ChangeObjectiveCoefficient,
    ChangeVariableBounds,
    SetObjectiveCoefficient,
    SetVariableBounds,
)
from pyoptexplain.core.solvers import SolveParameters
from pyoptexplain.representations._native_scenario import (
    STATE_CATEGORIES,
    stale_blocks,
    subset_state,
    touched_blocks,
)


@dataclass
class GurobiScenarioRepresentation:
    """Analysis-ready selection of reversible native Gurobi attributes."""

    model: Any
    variables: Mapping[str, Any]
    constraints: Mapping[str, Any]
    constraint_groups: Mapping[str, Sequence[str]]
    solve_callback: Callable[..., SolveResult]
    constraint_blocks: Sequence[ConstraintBlock]
    metadata: Mapping[str, Any] | None = None
    certificate: RepresentationCertificate | None = None
    ablation_callback: Callable[[str], Any] | None = None

    representation_kind = "gurobi_scenario"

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
        # the next scenario restores only those instead of the whole model.
        self._dirty: dict[str, set[str]] = {}
        if self.certificate is None:
            self.certificate = _scenario_certificate(
                self.constraints,
                self.constraint_blocks,
            )
        elif self.certificate.representation_kind != self.representation_kind:
            raise ValueError(
                "certificate.representation_kind must be 'gurobi_scenario'."
            )

    def solve(self, options: SolveParameters | None = None) -> SolveResult:
        return self.solve_callback(options=options)

    def with_removed_block(self, constraint_name: str) -> Any:
        # Structural removal: rebuild a fresh scenario representation on a copied,
        # ablated model (the rebuild fallback used when a block cannot be freed in
        # place). The live model the caller holds is left untouched.
        if self.ablation_callback is None:
            raise ValueError(
                "This Gurobi scenario representation does not support block ablation."
            )
        return self.ablation_callback(str(constraint_name))

    def _rebuild_constraint_names(self, changes: Sequence[Any]) -> list[str]:
        """Removal targets that cannot be freed in place and need a model rebuild.

        Any inequality block with a settable right-hand side (linear or quadratic)
        is freed in place; equalities, SOS and general constraints have no RHS that
        makes them vacuous and route to the structural rebuild fallback.
        """
        names = []
        for change in changes:
            if isinstance(change, RemoveConstraint):
                name = _known_constraint(self, change.constraint_name)
                if _fast_removable_senses(self.constraints[name]) is None:
                    names.append(name)
        return names

    def _snapshot_state(self) -> dict[str, Any]:
        return {
            "rhs": {
                name: [_component_rhs(component) for component in _rhs_components(value)]
                for name, value in self.constraints.items()
                if _rhs_components(value)
            },
            "objective": {
                name: [float(component.Obj) for _, component in _components(value)]
                for name, value in self.variables.items()
            },
            "lower": {
                name: [_finite_or_none(component.LB, lower=True) for _, component in _components(value)]
                for name, value in self.variables.items()
            },
            "upper": {
                name: [_finite_or_none(component.UB, lower=False) for _, component in _components(value)]
                for name, value in self.variables.items()
            },
        }

    def _restore_state(self, state: Mapping[str, Any]) -> None:
        # Full restore (every block): used to reset the model to baseline at the
        # end of a scenario loop. Per-scenario writes go through ``_write_blocks``.
        self._write_blocks(state, {category: set(state.get(category, {})) for category in STATE_CATEGORIES})
        self._dirty = {}

    def _write_blocks(
        self, source: Mapping[str, Any], names: Mapping[str, set[str]], *, update: bool = True
    ) -> None:
        gp = _import_gurobi()
        for name in names["rhs"]:
            for component, value in zip(_rhs_components(self.constraints[name]), source["rhs"][name]):
                _set_component_rhs(component, value)
        for name in names["objective"]:
            for (_, component), value in zip(_components(self.variables[name]), source["objective"][name]):
                component.Obj = value
        for name in names["lower"]:
            for (_, component), value in zip(_components(self.variables[name]), source["lower"][name]):
                component.LB = -gp.GRB.INFINITY if value is None else value
        for name in names["upper"]:
            for (_, component), value in zip(_components(self.variables[name]), source["upper"][name]):
                component.UB = gp.GRB.INFINITY if value is None else value
        if update:
            self.model.update()

    def _validate_changes(self, changes: Sequence[Any], baseline: Mapping[str, Any]) -> None:
        # Validate against a copy of only the touched blocks (the checks in
        # ``_change_state`` are block-local), not the whole baseline.
        state = subset_state(dict(baseline), touched_blocks(changes))
        for change in changes:
            _change_state(self, change, state)

    def _apply_changes(self, changes: Sequence[Any], baseline: Mapping[str, Any]) -> None:
        # Minimal-touch chaining: restore the blocks the previous scenario dirtied
        # and left untouched here, then write only this scenario's blocks to their
        # absolute baseline+delta targets. Each scenario therefore sees exactly the
        # baseline plus its own changes, touching O(changes) entities, not O(model).
        touched = touched_blocks(changes)
        state = subset_state(dict(baseline), touched)
        for change in changes:
            _change_state(self, change, state)
        self._write_blocks(baseline, stale_blocks(self._dirty, touched), update=False)
        self._write_blocks(state, touched)
        self._dirty = touched


def _scenario_certificate(constraints: Mapping[str, Any], blocks: Sequence[ConstraintBlock]) -> RepresentationCertificate:
    block_by_name = {block.name: block for block in blocks}
    mappings = {}
    for name, value in constraints.items():
        block = block_by_name[name]
        components = _components(value)
        mappings[block.id] = tuple(
            RepresentationRef(
                kind="gurobi_constraint_component",
                identifier=_component_name(name, index, len(components)),
            )
            for index, _ in components
        )
    return RepresentationCertificate(
        representation_kind="gurobi_scenario",
        problem_class="gurobi_native",
        status="verified",
        source="gurobi_handle_registration",
        block_mappings=mappings,
        capabilities=("solve", "scenario_analysis", "block_report"),
        limitations=(
            "Scenario execution restores modeled attributes but does not restore "
            "the native Gurobi model's cached status or solution values.",
        ),
    )


def _change_state(representation: GurobiScenarioRepresentation, change: Any, state: dict[str, Any]) -> None:
    if isinstance(change, ChangeRHS):
        name = _known_constraint(representation, change.constraint_name)
        if not _is_linear_constraint(representation.constraints[name]):
            raise ValueError(f"Gurobi scenario constraint {name!r} is not a linear constraint block.")
        values = _numeric_values(change.delta, len(state["rhs"][name]), label=f"RHS delta for {name!r}")
        state["rhs"][name] = [value + values[index] for index, value in enumerate(state["rhs"][name])]
        return
    if isinstance(change, RemoveConstraint):
        name = _known_constraint(representation, change.constraint_name)
        senses = _fast_removable_senses(representation.constraints[name])
        if senses is not None:
            # Fast route: free each inequality row to its unbounded side. The
            # snapshot round-trips the finite baseline on restore. The freed row
            # stays in the solve report as inactive (slack present, zero dual),
            # differing by design from the rebuild fallback, which drops it.
            gp = _import_gurobi()
            infinity = float(gp.GRB.INFINITY)
            state["rhs"][name] = [
                infinity if sense == "<" else -infinity for sense in senses
            ]
        # Otherwise this removal needs a structural rebuild, which the execution
        # loop performs against a copied, ablated model; nothing changes in place.
        return
    if isinstance(change, RelaxConstraint):
        name = _known_constraint(representation, change.constraint_name)
        components = _linear_components(representation.constraints[name])
        if not components:
            raise ValueError(f"Gurobi scenario constraint {name!r} is not a linear constraint block.")
        senses = [str(component.Sense) for component in components]
        if any(sense not in {"<", ">"} for sense in senses):
            raise ValueError("Gurobi native relaxation supports only linear inequality blocks.")
        values = _numeric_values(change.delta, len(components), label=f"RelaxConstraint delta for {name!r}", nonnegative=True)
        state["rhs"][name] = [
            rhs + values[index] if senses[index] == "<" else rhs - values[index]
            for index, rhs in enumerate(state["rhs"][name])
        ]
        return
    if isinstance(change, (SetObjectiveCoefficient, ChangeObjectiveCoefficient)):
        if int(representation.model.NumObj) != 1 or int(representation.model.NumPWLObjVars):
            raise ValueError(
                "Gurobi native objective-coefficient scenarios require one objective "
                "and no PWL objective variables."
            )
        name = _known_variable(representation, change.variable_name)
        current = state["objective"][name]
        raw = change.value if isinstance(change, SetObjectiveCoefficient) else change.delta
        values = _numeric_values(raw, len(current), label=f"objective coefficient values for {name!r}")
        state["objective"][name] = values if isinstance(change, SetObjectiveCoefficient) else [
            value + values[index] for index, value in enumerate(current)
        ]
        return
    if isinstance(change, SetVariableBounds):
        name = _known_variable(representation, change.variable_name)
        count = len(state["lower"][name])
        lower = _bound_values(change.lower, count, label=f"lower bounds for {name!r}")
        upper = _bound_values(change.upper, count, label=f"upper bounds for {name!r}")
        _validate_bounds(lower, upper, name=name)
        state["lower"][name], state["upper"][name] = lower, upper
        return
    if isinstance(change, ChangeVariableBounds):
        name = _known_variable(representation, change.variable_name)
        count = len(state["lower"][name])
        lower_delta = _numeric_values(change.lower_delta, count, label=f"lower-bound delta for {name!r}")
        upper_delta = _numeric_values(change.upper_delta, count, label=f"upper-bound delta for {name!r}")
        lower = _changed_bounds(state["lower"][name], lower_delta, name=name, side="lower")
        upper = _changed_bounds(state["upper"][name], upper_delta, name=name, side="upper")
        _validate_bounds(lower, upper, name=name)
        state["lower"][name], state["upper"][name] = lower, upper
        return
    raise ValueError(
        f"Gurobi native scenarios do not support change type {type(change).__name__!r}; "
        "expected ChangeRHS, RelaxConstraint, SetObjectiveCoefficient, "
        "ChangeObjectiveCoefficient, SetVariableBounds, or ChangeVariableBounds."
    )


def _known_constraint(representation: GurobiScenarioRepresentation, name: str) -> str:
    name = str(name)
    if name not in representation.constraints:
        raise KeyError(f"Unknown selected Gurobi constraint name: {name}")
    return name


def _known_variable(representation: GurobiScenarioRepresentation, name: str) -> str:
    name = str(name)
    if name not in representation.variables:
        raise KeyError(f"Unknown selected Gurobi variable name: {name}")
    return name


def _components(value: Any) -> list[tuple[tuple[int, ...], Any]]:
    try:
        value = value.tolist()
    except (AttributeError, TypeError):
        pass
    flattened = []

    def visit(item: Any, index: tuple[int, ...]) -> None:
        if isinstance(item, (list, tuple)):
            for position, component in enumerate(item):
                visit(component, (*index, position))
        else:
            flattened.append((index, item))

    visit(value, ())
    return flattened


def _linear_components(value: Any) -> list[Any]:
    gp = _import_gurobi()
    components = [component for _, component in _components(value)]
    return components if components and all(isinstance(component, gp.Constr) for component in components) else []


def _is_linear_constraint(value: Any) -> bool:
    return bool(_linear_components(value))


def _quadratic_inequality_components(value: Any) -> list[Any]:
    gp = _import_gurobi()
    components = [component for _, component in _components(value)]
    if (
        components
        and all(isinstance(component, gp.QConstr) for component in components)
        and all(str(component.QCSense) in {"<", ">"} for component in components)
    ):
        return components
    return []


def _rhs_components(value: Any) -> list[Any]:
    """Constraint components whose right-hand side this rep snapshots and restores.

    Linear constraints of any sense (touched by ``ChangeRHS``, ``RelaxConstraint``
    and restore) and quadratic inequalities (freed in place by a removal). Other
    blocks (SOS, general constraints, quadratic equalities) carry no in-place RHS
    state here and route to the rebuild fallback when removed.
    """
    return _linear_components(value) or _quadratic_inequality_components(value)


def _fast_removable_senses(value: Any) -> list[str] | None:
    """Per-component senses if the block is freed in place by removal, else ``None``.

    Returns the senses of an inequality block with a settable right-hand side
    (all linear inequalities, or all quadratic inequalities); ``None`` for any
    block that must be removed structurally (equalities, SOS, general).
    """
    linear = _linear_components(value)
    if linear:
        senses = [str(component.Sense) for component in linear]
        return senses if all(sense in {"<", ">"} for sense in senses) else None
    quadratic = _quadratic_inequality_components(value)
    if quadratic:
        return [str(component.QCSense) for component in quadratic]
    return None


def _component_rhs(component: Any) -> float:
    gp = _import_gurobi()
    return float(component.QCRHS if isinstance(component, gp.QConstr) else component.RHS)


def _set_component_rhs(component: Any, value: float) -> None:
    gp = _import_gurobi()
    if isinstance(component, gp.QConstr):
        component.QCRHS = value
    else:
        component.RHS = value


def _component_name(name: str, index: tuple[int, ...], count: int) -> str:
    if count == 1 and not index:
        return name
    suffix = ",".join(str(item) for item in index) if index else "0"
    return f"{name}[{suffix}]"


def _numeric_values(value: Any, count: int, *, label: str, nonnegative: bool = False) -> list[float]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        values = [float(array)] * count
    else:
        values = [float(item) for item in array.reshape(-1)]
        if len(values) != count:
            raise ValueError(f"{label} must be scalar or have length {count}; got {len(values)}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must contain only finite values.")
    if nonnegative and any(item < 0 for item in values):
        raise ValueError(f"{label} must be nonnegative.")
    return values


def _bound_values(value: Any, count: int, *, label: str) -> list[float | None]:
    if value is None:
        return [None] * count
    if isinstance(value, (list, tuple)) and any(item is None for item in value):
        values = list(value)
        if len(values) != count:
            raise ValueError(f"{label} must be scalar or have length {count}; got {len(values)}.")
        return [None if item is None else float(item) for item in values]
    return _numeric_values(value, count, label=label)


def _changed_bounds(values: Sequence[float | None], deltas: Sequence[float], *, name: str, side: str) -> list[float | None]:
    changed = []
    for value, delta in zip(values, deltas):
        if value is None:
            if delta != 0.0:
                raise ValueError(
                    f"Cannot apply nonzero {side}-bound delta to unbounded variable block {name!r}."
                )
            changed.append(None)
        else:
            changed.append(value + delta)
    return changed


def _validate_bounds(lower: Sequence[float | None], upper: Sequence[float | None], *, name: str) -> None:
    for index, (low, high) in enumerate(zip(lower, upper)):
        if low is not None and high is not None and low > high:
            raise ValueError(f"Variable block {name!r} has lower bound above upper bound at component {index}.")


def _finite_or_none(value: Any, *, lower: bool) -> float | None:
    gp = _import_gurobi()
    numeric = float(value)
    if lower and numeric <= -float(gp.GRB.INFINITY):
        return None
    if not lower and numeric >= float(gp.GRB.INFINITY):
        return None
    return numeric


def _import_gurobi():
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise ImportError(
            "GurobiScenarioRepresentation requires the optional 'gurobipy' dependency."
        ) from exc
    return gp
