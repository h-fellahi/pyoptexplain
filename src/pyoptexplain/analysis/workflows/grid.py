"""Multidimensional empirical scenario exploration."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from math import prod
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from pyoptexplain.analysis.workflows.batch import execution_provenance
from pyoptexplain.analysis.diagnostics import constraint_table
from pyoptexplain.analysis.experiments import ChangeRHS, RelaxConstraint
from pyoptexplain.analysis.workflows.scenarios import ScenarioExecution, execute_scenarios
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.changes import ScenarioCase, SetParameter
from pyoptexplain.core.solvers import SolveParameters, SolverBackend

_RESERVED_DIMENSIONS = {"variable", "constraint_block"}
_SCALAR_NUMERIC_FIELDS = (
    "objective_value",
    "objective_change",
    "best_bound",
    "mip_gap",
    "node_count",
    "solve_time",
)
_SCALAR_OBJECT_FIELDS = (
    "status",
    "solver_name",
    "message",
    "execution_mode",
    "session_solver_state_reuse",
    "session_fallback_reason",
    "native_reuse_scope",
)
_CONSTRAINT_FIELDS = (
    "constraint_activity",
    "constraint_rhs",
    "constraint_slack",
    "constraint_dual",
    "constraint_binding",
)


@dataclass(frozen=True)
class GridAxis:
    """One ordered grid dimension mapping coordinates to typed scenario cases."""

    name: str
    cases: Mapping[Any, ScenarioCase]

    def __post_init__(self) -> None:
        name = str(self.name)
        if not name:
            raise ValueError("GridAxis name must not be empty.")
        if name in _RESERVED_DIMENSIONS:
            raise ValueError(f"GridAxis name {name!r} is reserved.")
        if not isinstance(self.cases, Mapping):
            raise TypeError("GridAxis cases must map coordinates to ScenarioCase objects.")
        normalized: OrderedDict[Any, ScenarioCase] = OrderedDict()
        for coordinate, case in self.cases.items():
            try:
                hash(coordinate)
            except TypeError as exc:
                raise TypeError("GridAxis coordinates must be hashable scalar values.") from exc
            if coordinate in normalized:
                raise ValueError(f"Duplicate coordinate {coordinate!r} on axis {name!r}.")
            if not isinstance(case, ScenarioCase):
                raise TypeError(
                    f"GridAxis coordinate {coordinate!r} must map to ScenarioCase; "
                    f"got {type(case).__name__}."
                )
            normalized[coordinate] = case
        if not normalized:
            raise ValueError(f"GridAxis {name!r} must contain at least one coordinate.")
        if not pd.Index(list(normalized)).is_unique:
            raise ValueError(f"GridAxis {name!r} coordinates must be unique.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "cases", normalized)

    @property
    def coordinates(self) -> tuple[Any, ...]:
        return tuple(self.cases)

    @classmethod
    def parameter(
        cls,
        parameter_name: str,
        values: Sequence[Any],
        *,
        name: str | None = None,
    ) -> GridAxis:
        """Create an axis assigning a registered native-model parameter."""
        return cls(
            name or str(parameter_name),
            OrderedDict(
                (value, ScenarioCase((SetParameter(parameter_name, value),)))
                for value in values
            ),
        )

    @classmethod
    def relaxation(
        cls,
        constraint_name: str,
        deltas: Sequence[Any],
        *,
        name: str | None = None,
    ) -> GridAxis:
        """Create an axis relaxing one user-facing constraint block."""
        return cls(
            name or f"{constraint_name}_relaxation",
            OrderedDict(
                (delta, ScenarioCase((RelaxConstraint(constraint_name, delta),)))
                for delta in deltas
            ),
        )

    @classmethod
    def rhs_change(
        cls,
        constraint_name: str,
        deltas: Sequence[Any],
        *,
        name: str | None = None,
    ) -> GridAxis:
        """Create an axis changing one user-facing constraint block RHS."""
        return cls(
            name or f"{constraint_name}_rhs_change",
            OrderedDict(
                (delta, ScenarioCase((ChangeRHS(constraint_name, delta),)))
                for delta in deltas
            ),
        )


@dataclass
class GridResult:
    """An empirical Cartesian exploration backed by an xarray Dataset."""

    dataset: xr.Dataset
    axis_names: tuple[str, ...]
    regime_definitions: tuple[dict[str, Any], ...]

    def summary(self) -> pd.DataFrame:
        """Return one flat row per grid point."""
        scalar = [
            name
            for name in (
                *_SCALAR_OBJECT_FIELDS,
                "success",
                "session_reused",
                *_SCALAR_NUMERIC_FIELDS,
                "regime_id",
            )
            if name in self.dataset
        ]
        return self.dataset[scalar].to_dataframe().reset_index()

    def regimes(self) -> pd.DataFrame:
        """Return observed regime definitions and grid-point counts."""
        return pd.DataFrame(self.regime_definitions)

    def slice_2d(self, x: str, y: str, *, at: Mapping[str, Any]) -> xr.Dataset:
        """Return an exact 2D slice, fixing every remaining grid axis."""
        x, y = self._pair(x, y)
        remaining = set(self.axis_names) - {x, y}
        provided = set(at)
        if provided != remaining:
            missing = sorted(remaining - provided)
            extra = sorted(provided - remaining)
            raise ValueError(
                f"Exact 2D slice requires coordinates for every remaining axis; "
                f"missing={missing}, extra={extra}."
            )
        return self.dataset.sel(dict(at))

    def project_2d(
        self,
        x: str,
        y: str,
        *,
        metric: str = "objective_value",
        reduce: str = "mean",
    ) -> xr.DataArray:
        """Aggregate one numeric metric over every remaining grid axis."""
        x, y = self._pair(x, y)
        if metric not in self.dataset:
            raise KeyError(f"Unknown grid metric {metric!r}.")
        values = self.dataset[metric]
        if not np.issubdtype(values.dtype, np.number):
            raise TypeError(f"Grid metric {metric!r} is not numeric.")
        if reduce not in {"mean", "min", "max", "median"}:
            raise ValueError("reduce must be one of: mean, min, max, median.")
        remaining = [name for name in self.axis_names if name not in {x, y}]
        if not remaining:
            return values
        return getattr(values, reduce)(dim=remaining, skipna=True)

    def regime_count_2d(self, x: str, y: str) -> xr.DataArray:
        """Count distinct observed regimes across every remaining grid axis."""
        x, y = self._pair(x, y)
        values = self.dataset["regime_id"]
        remaining = [name for name in self.axis_names if name not in {x, y}]
        if not remaining:
            return xr.ones_like(values, dtype=int).rename("regime_count")
        ordered = values.transpose(x, y, *remaining)
        flat = np.asarray(ordered.values).reshape(
            len(self.dataset.coords[x]),
            len(self.dataset.coords[y]),
            -1,
        )
        counts = np.zeros(flat.shape[:2], dtype=int)
        for index in np.ndindex(counts.shape):
            finite = flat[index][np.isfinite(flat[index])]
            counts[index] = len(np.unique(finite))
        return xr.DataArray(
            counts,
            dims=(x, y),
            coords={x: self.dataset.coords[x], y: self.dataset.coords[y]},
            name="regime_count",
        )

    def pairwise(
        self,
        *,
        metric: str = "objective_value",
        reduce: str = "mean",
        at: Mapping[str, Any] | None = None,
    ) -> dict[tuple[str, str], xr.Dataset]:
        """Return objective/regime data for every pair of grid axes."""
        result = {}
        if at is not None:
            missing = sorted(set(self.axis_names) - set(at))
            extra = sorted(set(at) - set(self.axis_names))
            if missing or extra:
                raise ValueError(
                    "Exact pairwise views require a reference coordinate for every "
                    f"grid axis; missing={missing}, extra={extra}."
                )
        for x, y in combinations(self.axis_names, 2):
            if at is None:
                metric_values = self.project_2d(x, y, metric=metric, reduce=reduce)
                regimes = self.regime_count_2d(x, y)
            else:
                sliced = self.slice_2d(
                    x,
                    y,
                    at={name: value for name, value in at.items() if name not in {x, y}},
                )
                metric_values = sliced[metric]
                regimes = sliced["regime_id"]
            result[(x, y)] = xr.Dataset(
                {metric: metric_values, regimes.name or "regime_id": regimes}
            )
        return result

    def plot_pairwise(
        self,
        *,
        metric: str = "objective_value",
        reduce: str = "mean",
        at: Mapping[str, Any] | None = None,
        cmap: str = "viridis",
    ):
        """Plot diagonal 1D views and lower-triangle pairwise heatmaps."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "plot_pairwise() requires matplotlib; install pyoptexplain[plot]."
            ) from exc

        count = len(self.axis_names)
        figure, axes = plt.subplots(count, count, squeeze=False, figsize=(4 * count, 4 * count))
        pairwise = self.pairwise(metric=metric, reduce=reduce, at=at)
        for row, y in enumerate(self.axis_names):
            for column, x in enumerate(self.axis_names):
                axis = axes[row, column]
                if row < column:
                    axis.set_visible(False)
                    continue
                if row == column:
                    values = self.dataset[metric]
                    remaining = [name for name in self.axis_names if name != x]
                    if at is not None:
                        selected = {name: at[name] for name in remaining}
                        values = values.sel(selected)
                    elif remaining:
                        values = getattr(values, reduce)(dim=remaining, skipna=True)
                    axis.plot(self.dataset.coords[x].values, values.values)
                    axis.set_xlabel(x)
                    axis.set_ylabel(metric)
                    continue
                view = pairwise[(x, y)]
                image = axis.pcolormesh(
                    view.coords[x].values,
                    view.coords[y].values,
                    view[metric].transpose(y, x).values,
                    shading="auto",
                    cmap=cmap,
                )
                figure.colorbar(image, ax=axis, label=metric)
                regime_name = "regime_id" if at is not None else "regime_count"
                regime_values = view[regime_name].transpose(y, x).values
                for yi, y_value in enumerate(view.coords[y].values):
                    for xi, x_value in enumerate(view.coords[x].values):
                        axis.text(x_value, y_value, str(regime_values[yi, xi]), ha="center", va="center")
                axis.set_xlabel(x)
                axis.set_ylabel(y)
        figure.tight_layout()
        return figure

    def _pair(self, x: str, y: str) -> tuple[str, str]:
        if x == y:
            raise ValueError("A 2D view requires two different grid axes.")
        unknown = [name for name in (x, y) if name not in self.axis_names]
        if unknown:
            raise KeyError(f"Unknown grid axis name(s): {', '.join(unknown)}.")
        return x, y


def explore_grid(
    representation: Any,
    axes: Sequence[GridAxis],
    *,
    base_result: SolveResult,
    options: SolveParameters | None,
    backend: SolverBackend | None,
    reuse_sessions: bool,
    max_cases: int | None,
    binding_tolerance: float,
) -> GridResult:
    """Execute a full Cartesian grid through the shared scenario engine."""
    normalized = _validate_axes(axes, max_cases=max_cases)
    points = list(product(*(axis.coordinates for axis in normalized)))
    cases: OrderedDict[str, ScenarioCase] = OrderedDict()
    for index, coordinates in enumerate(points):
        changes = tuple(
            change
            for axis, coordinate in zip(normalized, coordinates)
            for change in axis.cases[coordinate].changes
        )
        cases[f"grid:{index}"] = ScenarioCase(changes)
    executions = execute_scenarios(
        representation,
        cases,
        options=options,
        backend=backend,
        reuse_sessions=reuse_sessions,
    )
    return _grid_result(
        normalized,
        points,
        executions,
        base_representation=representation,
        base_result=base_result,
        binding_tolerance=binding_tolerance,
    )


def _validate_axes(axes: Sequence[GridAxis], *, max_cases: int | None) -> tuple[GridAxis, ...]:
    normalized = tuple(axes)
    if not normalized:
        raise ValueError("Grid exploration requires at least one GridAxis.")
    if any(not isinstance(axis, GridAxis) for axis in normalized):
        raise TypeError("axes must contain only GridAxis objects.")
    names = [axis.name for axis in normalized]
    if len(set(names)) != len(names):
        raise ValueError("GridAxis names must be unique.")
    if max_cases is not None:
        if int(max_cases) != max_cases or max_cases <= 0:
            raise ValueError("max_cases must be a positive integer or None.")
        case_count = prod(len(axis.coordinates) for axis in normalized)
        if case_count > max_cases:
            raise ValueError(
                f"Grid contains {case_count} cases, exceeding max_cases={max_cases}; "
                "raise max_cases or pass max_cases=None explicitly."
            )
    _validate_axis_conflicts(normalized)
    return normalized


def _validate_axis_conflicts(axes: Sequence[GridAxis]) -> None:
    ownership: dict[tuple[str, str], str] = {}
    for axis in axes:
        targets = {
            target
            for case in axis.cases.values()
            for change in case.changes
            for target in (_change_target(change.describe()),)
            if target is not None
        }
        for target in targets:
            previous = ownership.get(target)
            if previous is not None:
                raise ValueError(
                    f"Grid axes {previous!r} and {axis.name!r} both modify "
                    f"logical target {target[1]!r} ({target[0]})."
                )
            ownership[target] = axis.name


def _change_target(description: Mapping[str, Any]) -> tuple[str, str] | None:
    operation = str(description.get("operation", ""))
    if "parameter_name" in description:
        return ("parameter", str(description["parameter_name"]))
    if "block_name" in description:
        return ("constraint_block", str(description["block_name"]))
    if "variable_name" in description:
        family = "variable_bounds" if "bound" in operation else "objective_coefficient"
        return (family, str(description["variable_name"]))
    if operation == "relax_integrality":
        return ("integrality", str(description.get("variable_names")))
    return None


def _grid_result(
    axes: Sequence[GridAxis],
    points: Sequence[tuple[Any, ...]],
    executions: Sequence[ScenarioExecution],
    *,
    base_representation: Any,
    base_result: SolveResult,
    binding_tolerance: float,
) -> GridResult:
    axis_names = tuple(axis.name for axis in axes)
    coords = {axis.name: list(axis.coordinates) for axis in axes}
    shape = tuple(len(axis.coordinates) for axis in axes)
    index_by_point = {
        point: tuple(axis.coordinates.index(value) for axis, value in zip(axes, point))
        for point in points
    }
    variable_names = _stable_names(
        base_result.variable_values,
        *(execution.result.variable_values for execution in executions),
    )
    block_names = _stable_block_names(base_representation, executions)
    variable_index = {name: index for index, name in enumerate(variable_names)}
    block_index = {name: index for index, name in enumerate(block_names)}
    data: dict[str, tuple[tuple[str, ...], Any]] = {}
    numeric = {name: np.full(shape, np.nan) for name in _SCALAR_NUMERIC_FIELDS}
    objects = {name: np.full(shape, None, dtype=object) for name in _SCALAR_OBJECT_FIELDS}
    success = np.zeros(shape, dtype=bool)
    session_reused = np.zeros(shape, dtype=bool)
    variable_values = np.full((*shape, len(variable_names)), np.nan)
    constraint_values = {
        name: np.full((*shape, len(block_names)), np.nan) for name in _CONSTRAINT_FIELDS
    }
    signatures: list[tuple[Any, ...]] = []
    signature_details: list[dict[str, Any]] = []
    for point, execution in zip(points, executions):
        index = index_by_point[point]
        result = execution.result
        scalar_values = {
            "objective_value": result.objective_value,
            "objective_change": _difference(result.objective_value, base_result.objective_value),
            "best_bound": result.best_bound,
            "mip_gap": result.mip_gap,
            "node_count": result.node_count,
            "solve_time": result.solve_time,
        }
        for name, value in scalar_values.items():
            numeric[name][index] = _numeric(value)
        provenance = execution_provenance(result)
        object_values = {
            "status": result.status,
            "solver_name": result.solver_name,
            "message": result.message,
            "execution_mode": provenance["execution_mode"],
            "session_solver_state_reuse": provenance["session_solver_state_reuse"],
            "session_fallback_reason": provenance["session_fallback_reason"],
            "native_reuse_scope": result.metadata.get("native_reuse_scope"),
        }
        for name, value in object_values.items():
            objects[name][index] = value
        success[index] = result.success
        session_reused[index] = provenance["session_reused"]
        for name, value in result.variable_values.items():
            variable_values[(*index, variable_index[name])] = _numeric(value)
        constraints = constraint_table(
            execution.representation,
            result,
            tol=binding_tolerance,
        )
        binding_names = []
        unknown_binding_names = []
        observed_blocks = set()
        for row in constraints.to_dict(orient="records"):
            if row["name"] not in block_names:
                continue
            observed_blocks.add(row["name"])
            constraint_index = block_index[row["name"]]
            for field, column in (
                ("constraint_activity", "lhs"),
                ("constraint_rhs", "rhs"),
                ("constraint_slack", "slack"),
                ("constraint_dual", "dual"),
            ):
                constraint_values[field][(*index, constraint_index)] = _numeric(row[column])
            lhs_known = np.isfinite(_numeric(row["lhs"]))
            rhs_known = np.isfinite(_numeric(row["rhs"]))
            slack_known = np.isfinite(_numeric(row["slack"]))
            known_binding = slack_known or (lhs_known and rhs_known)
            if known_binding:
                binding = bool(row["binding"])
                constraint_values["constraint_binding"][(*index, constraint_index)] = float(binding)
                if binding:
                    binding_names.append(str(row["name"]))
            else:
                unknown_binding_names.append(str(row["name"]))
        unknown_binding_names.extend(
            name for name in block_names if name not in observed_blocks
        )
        discrete = _discrete_assignment(execution.representation, result)
        signatures.append(
            (
                result.status,
                tuple(sorted(binding_names)),
                tuple(sorted(unknown_binding_names)),
                discrete,
            )
        )
        signature_details.append(
            {
                "status": result.status,
                "binding_blocks": tuple(sorted(binding_names)),
                "unknown_binding_blocks": tuple(sorted(unknown_binding_names)),
                "discrete_assignment": dict(discrete),
            }
        )
    regime_ids, regimes = _regimes(signatures, signature_details, shape)
    for name, values in numeric.items():
        data[name] = (axis_names, values)
    for name, values in objects.items():
        data[name] = (axis_names, values)
    data["success"] = (axis_names, success)
    data["session_reused"] = (axis_names, session_reused)
    data["regime_id"] = (axis_names, regime_ids)
    if variable_names:
        data["variable_value"] = ((*axis_names, "variable"), variable_values)
        coords["variable"] = variable_names
    if block_names:
        for name, values in constraint_values.items():
            data[name] = ((*axis_names, "constraint_block"), values)
        coords["constraint_block"] = block_names
    dataset = xr.Dataset(data, coords=coords)
    dataset.attrs.update(
        {
            "analysis": "empirical_cartesian_scenario_grid",
            "regime_definition": (
                "solve status + known binding blocks + binding observability "
                "+ discrete assignment"
            ),
            "regime_warning": "Observed regimes are not simplex bases or exact critical regions.",
        }
    )
    return GridResult(dataset, axis_names, regimes)


def _regimes(signatures, details, shape):
    ids = np.full(shape, np.nan)
    seen: OrderedDict[tuple[Any, ...], int] = OrderedDict()
    definitions: list[dict[str, Any]] = []
    for flat_index, (signature, detail) in enumerate(zip(signatures, details)):
        if signature not in seen:
            regime_id = len(seen)
            seen[signature] = regime_id
            definitions.append({"regime_id": regime_id, "case_count": 0, **detail})
        regime_id = seen[signature]
        definitions[regime_id]["case_count"] += 1
        ids[np.unravel_index(flat_index, shape)] = regime_id
    return ids, tuple(definitions)


def _stable_names(*mappings: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for mapping in mappings:
        for name in mapping:
            if name not in names:
                names.append(str(name))
    return names


def _stable_block_names(
    base_representation: Any,
    executions: Sequence[ScenarioExecution],
) -> list[str]:
    names = [block.name for block in base_representation.constraint_blocks]
    for execution in executions:
        for block in execution.representation.constraint_blocks:
            if block.name not in names:
                names.append(block.name)
    return names


def _discrete_assignment(representation: Any, result: SolveResult) -> tuple[tuple[str, float], ...]:
    names = getattr(representation, "variable_names", ())
    types = getattr(representation, "variable_types", ())
    if names and types:
        return tuple(
            (str(name), float(result.variable_values[name]))
            for name, variable_type in zip(names, types)
            if variable_type != "continuous" and name in result.variable_values
        )
    discrete_names = []
    for registered_name, native in getattr(representation, "variables", {}).items():
        matched = [
            name
            for name in result.variable_values
            if name == registered_name or name.startswith(f"{registered_name}[")
        ]
        components = _native_components(native)
        flags = [_native_component_is_discrete(component) for component in components]
        if len(flags) == len(matched):
            discrete_names.extend(
                name for name, is_discrete in zip(matched, flags) if is_discrete
            )
        elif any(flags):
            discrete_names.extend(matched)
    return tuple(
        (name, float(result.variable_values[name]))
        for name in discrete_names
    )


def _native_components(value: Any) -> list[Any]:
    values = getattr(value, "values", None)
    if callable(values):
        try:
            items = list(values())
            if items:
                return items
        except (TypeError, ValueError):
            pass
    try:
        value = value.tolist()
    except (AttributeError, TypeError):
        pass
    flattened: list[Any] = []

    def visit(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            flattened.append(item)

    visit(value)
    return flattened


def _native_component_is_discrete(component: Any) -> bool:
    for method_name in ("is_binary", "is_integer"):
        method = getattr(component, method_name, None)
        if callable(method):
            try:
                if bool(method()):
                    return True
            except (TypeError, ValueError):
                pass
    variable_type = getattr(component, "VType", None)
    if variable_type is not None and str(variable_type).upper() not in {"C", "CONTINUOUS"}:
        return True
    attributes = getattr(component, "attributes", {})
    return any(
        bool(np.asarray(attributes.get(name, False)).any())
        for name in ("boolean", "integer")
    )


def _difference(value: Any, baseline: Any) -> float:
    value = _numeric(value)
    baseline = _numeric(baseline)
    return value - baseline if np.isfinite(value) and np.isfinite(baseline) else np.nan


def _numeric(value: Any) -> float:
    if value is None:
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan
