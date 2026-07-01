"""Reversible native Pyomo scenario representation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyoptexplain.analysis.experiments import ChangeRHS, RelaxConstraint, RemoveConstraint
from pyoptexplain.core.blocks import ConstraintBlock
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.changes import ChangeVariableBounds, SetParameter, SetVariableBounds
from pyoptexplain.core.solvers import SolveParameters


@dataclass
class PyomoScenarioRepresentation:
    """Analysis-ready selection of reversible native Pyomo model attributes."""

    model: Any
    variables: Mapping[str, Any]
    constraints: Mapping[str, Any]
    parameters: Mapping[str, Any]
    constraint_groups: Mapping[str, Sequence[str]]
    solve_callback: Callable[..., SolveResult]
    metadata: Mapping[str, Any] | None = None
    certificate: RepresentationCertificate | None = None

    representation_kind = "pyomo_scenario"

    def __post_init__(self) -> None:
        self.variables = dict(self.variables)
        self.constraints = dict(self.constraints)
        self.parameters = dict(self.parameters)
        self.constraint_groups = {
            str(group): [str(name) for name in members]
            for group, members in self.constraint_groups.items()
        }
        self.metadata = dict(self.metadata or {})
        self.constraint_blocks = [
            ConstraintBlock(
                id=f"constraint:{name}",
                name=name,
                kind="pyomo_constraint",
                group=next(
                    (group for group, members in self.constraint_groups.items() if name in members),
                    None,
                ),
                native_object=component,
            )
            for name, component in self.constraints.items()
        ]
        if self.certificate is None:
            self.certificate = RepresentationCertificate(
                representation_kind=self.representation_kind,
                problem_class="pyomo_native",
                status="verified",
                source="pyomo_handle_registration",
                block_mappings={
                    block.id: tuple(
                        RepresentationRef(
                            kind="pyomo_constraint_component",
                            identifier=str(item.name),
                        )
                        for item in _component_data(self.constraints[block.name])
                    )
                    for block in self.constraint_blocks
                },
                capabilities=("solve", "scenario_analysis", "block_report"),
                limitations=(
                    "Scenario execution restores modeled attributes but does not "
                    "restore cached solver results or solution values.",
                    "Persistent-interface eligibility does not prove solver-internal reuse.",
                ),
            )

    def solve(self, options: SolveParameters | None = None) -> SolveResult:
        return self.solve_callback(options=options)

    def _snapshot_state(self) -> dict[str, Any]:
        pyo = _import_pyomo()
        return {
            "parameters": {
                name: [_copied_value(pyo.value(item)) for item in _component_data(component)]
                for name, component in self.parameters.items()
            },
            "bounds": {
                name: [
                    (
                        _value_or_none(item.lb, pyo),
                        _value_or_none(item.ub, pyo),
                        bool(item.fixed),
                        _value_or_none(item, pyo),
                    )
                    for item in _component_data(component)
                ]
                for name, component in self.variables.items()
            },
            "constraints": {
                name: [item.expr for item in _component_data(component)]
                for name, component in self.constraints.items()
            },
            "active": {
                name: [bool(item.active) for item in _component_data(component)]
                for name, component in self.constraints.items()
            },
        }

    def _restore_state(self, state: Mapping[str, Any]) -> None:
        for name, values in state["parameters"].items():
            for item, value in zip(_component_data(self.parameters[name]), values):
                item.set_value(_copied_value(value))
        for name, values in state["bounds"].items():
            for item, (lower, upper, fixed, value) in zip(
                _component_data(self.variables[name]), values
            ):
                item.setlb(lower)
                item.setub(upper)
                if fixed:
                    item.fix(value)
                else:
                    item.unfix()
        for name, expressions in state["constraints"].items():
            for item, expression in zip(_component_data(self.constraints[name]), expressions):
                item.set_value(expression)
        for name, flags in state["active"].items():
            for item, was_active in zip(_component_data(self.constraints[name]), flags):
                item.activate() if was_active else item.deactivate()

    def _validate_changes(self, changes: Sequence[Any], baseline: Mapping[str, Any]) -> None:
        state = _copy_state(baseline)
        try:
            for change in changes:
                _change_state(self, change, state)
                self._restore_state(state)
        finally:
            self._restore_state(baseline)

    def _apply_changes(self, changes: Sequence[Any], baseline: Mapping[str, Any]) -> None:
        # Work from the known baseline instead of re-snapshotting the live model;
        # ``_restore_state`` writes the full state, so this fully determines the
        # model without a prior restore-to-baseline in the loop.
        state = _copy_state(baseline)
        for change in changes:
            _change_state(self, change, state)
            self._restore_state(state)

    def _current_parameters(self) -> dict[str, float]:
        pyo = _import_pyomo()
        result = {}
        for name, component in self.parameters.items():
            items = _component_data(component)
            if len(items) == 1:
                result[name] = float(pyo.value(items[0]))
            else:
                result.update(
                    {str(item.name): float(pyo.value(item)) for item in items}
                )
        return result


def _change_state(
    representation: PyomoScenarioRepresentation, change: Any, state: dict[str, Any]
) -> None:
    if isinstance(change, RemoveConstraint):
        # Reversible in-place ablation: deactivate the constraint (Pyomo's solver
        # writer skips inactive constraints) and reactivate it on restore.
        name = _known(change.constraint_name, representation.constraints, label="constraint")
        state["active"][name] = [False] * len(state["active"][name])
        return
    if isinstance(change, SetParameter):
        name = _known(change.name, representation.parameters, label="parameter")
        state["parameters"][name] = _parameter_assignment(
            representation.parameters[name],
            change.value,
            label=name,
        )
        return
    if isinstance(change, SetVariableBounds):
        name = _known(change.variable_name, representation.variables, label="variable")
        count = len(state["bounds"][name])
        lower = _bound_values(change.lower, count, label=f"lower bounds for {name!r}")
        upper = _bound_values(change.upper, count, label=f"upper bounds for {name!r}")
        _validate_bounds(lower, upper, name=name)
        state["bounds"][name] = [
            (low, high, fixed, value)
            for low, high, (_, _, fixed, value) in zip(lower, upper, state["bounds"][name])
        ]
        return
    if isinstance(change, ChangeVariableBounds):
        name = _known(change.variable_name, representation.variables, label="variable")
        count = len(state["bounds"][name])
        low_delta = _numeric_values(change.lower_delta, count, label="lower-bound delta")
        high_delta = _numeric_values(change.upper_delta, count, label="upper-bound delta")
        changed = []
        for (low, high, fixed, value), dl, du in zip(
            state["bounds"][name], low_delta, high_delta
        ):
            if low is None and dl != 0.0 or high is None and du != 0.0:
                raise ValueError("Cannot apply a nonzero delta to an unbounded Pyomo variable.")
            changed.append(
                (
                    None if low is None else low + dl,
                    None if high is None else high + du,
                    fixed,
                    value,
                )
            )
        _validate_bounds([item[0] for item in changed], [item[1] for item in changed], name=name)
        state["bounds"][name] = changed
        return
    if isinstance(change, (ChangeRHS, RelaxConstraint)):
        name = _known(change.constraint_name, representation.constraints, label="constraint")
        pyo = _import_pyomo()
        components = _component_data(representation.constraints[name])
        deltas = _numeric_values(
            change.delta,
            len(components),
            label=f"constraint change for {name!r}",
            nonnegative=isinstance(change, RelaxConstraint),
        )
        expressions = []
        for component, original, delta in zip(components, state["constraints"][name], deltas):
            component.set_value(original)
            lower = _value_or_none(component.lower, pyo)
            upper = _value_or_none(component.upper, pyo)
            body = component.body
            if isinstance(change, ChangeRHS):
                lower = None if lower is None else lower + delta
                upper = None if upper is None else upper + delta
            else:
                if lower is not None and upper is not None and np.isclose(lower, upper):
                    raise ValueError(
                        "Pyomo native RelaxConstraint supports inequalities only."
                    )
                lower = None if lower is None else lower - delta
                upper = None if upper is None else upper + delta
            expressions.append((lower, body, upper))
        state["constraints"][name] = expressions
        return
    raise ValueError(
        f"Pyomo native scenarios do not support change type {type(change).__name__!r}; "
        "expected SetParameter, ChangeRHS, RelaxConstraint, RemoveConstraint, "
        "SetVariableBounds, or ChangeVariableBounds."
    )


def _component_data(component: Any) -> list[Any]:
    return list(component.values()) if hasattr(component, "values") else [component]


def _known(name: str, registered: Mapping[str, Any], *, label: str) -> str:
    name = str(name)
    if name not in registered:
        raise KeyError(f"Unknown selected Pyomo {label} name: {name}")
    return name


def _assigned_values(value: Any, count: int, *, label: str) -> list[Any]:
    array = np.asarray(value)
    values = [array.item()] * count if array.ndim == 0 else list(array.reshape(-1))
    if len(values) != count:
        raise ValueError(f"Values for {label!r} must be scalar or have length {count}.")
    return [_copied_value(item) for item in values]


def _parameter_assignment(component: Any, value: Any, *, label: str) -> list[Any]:
    items = _component_data(component)
    if not isinstance(value, Mapping):
        return _assigned_values(value, len(items), label=label)
    expected = [item.index() for item in items]
    unknown = sorted(set(value) - set(expected), key=str)
    missing = sorted(set(expected) - set(value), key=str)
    if unknown or missing:
        detail = []
        if unknown:
            detail.append(f"unknown indexes: {', '.join(map(str, unknown))}")
        if missing:
            detail.append(f"missing indexes: {', '.join(map(str, missing))}")
        raise ValueError(
            f"Indexed values for Pyomo parameter {label!r} must cover every "
            f"selected component exactly once ({'; '.join(detail)})."
        )
    return [_copied_value(value[index]) for index in expected]


def _numeric_values(
    value: Any, count: int, *, label: str, nonnegative: bool = False
) -> list[float]:
    values = [float(item) for item in _assigned_values(value, count, label=label)]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must contain finite values.")
    if nonnegative and any(value < 0 for value in values):
        raise ValueError(f"{label} must be nonnegative.")
    return values


def _bound_values(value: Any, count: int, *, label: str) -> list[float | None]:
    if value is None:
        return [None] * count
    if isinstance(value, (list, tuple)) and any(item is None for item in value):
        if len(value) != count:
            raise ValueError(f"{label} must have length {count}.")
        return [None if item is None else float(item) for item in value]
    return _numeric_values(value, count, label=label)


def _validate_bounds(
    lower: Sequence[float | None], upper: Sequence[float | None], *, name: str
) -> None:
    if any(low is not None and high is not None and low > high for low, high in zip(lower, upper)):
        raise ValueError(f"Pyomo variable block {name!r} has a lower bound above its upper bound.")


def _copied_value(value: Any) -> Any:
    array = np.asarray(value)
    return array.item() if array.ndim == 0 else np.array(array, copy=True)


def _copy_state(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "parameters": {
            name: [_copied_value(value) for value in values]
            for name, values in state["parameters"].items()
        },
        "bounds": {
            name: [tuple(item) for item in values]
            for name, values in state["bounds"].items()
        },
        # Expressions intentionally retain identity with the live model.
        "constraints": {
            name: list(expressions)
            for name, expressions in state["constraints"].items()
        },
        "active": {
            name: list(flags) for name, flags in state["active"].items()
        },
    }


def _value_or_none(value: Any, pyo: Any) -> float | None:
    if value is None:
        return None
    result = pyo.value(value, exception=False)
    return None if result is None else float(result)


def _import_pyomo():
    try:
        import pyomo.environ as pyo
    except ImportError as exc:
        raise ImportError(
            "PyomoScenarioRepresentation requires the optional 'pyomo' dependency."
        ) from exc
    return pyo
