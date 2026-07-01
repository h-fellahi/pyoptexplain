"""Problem handle for user-authored Google OR-Tools models.

This first increment wraps a native ``pywraplp.Solver`` for native observation
and solving (``basic_representation`` + ``solve``). Verified matrix inspection
(``linear_representation`` / ``quadratic_representation``) and native scenarios
land in later increments; the MathOpt-backed quadratic path is separate again.

OR-Tools is imported lazily: nothing at module scope pulls in ``ortools`` so the
package imports without the optional dependency installed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from pyoptexplain.core.blocks import ConstraintBlock, constraint_block
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.solvers import SolveParameters, is_successful_status
from pyoptexplain.handles._common import (
    basic_certificate,
    bound_blocks_and_mappings,
    normalize_constraint_groups,
)
from pyoptexplain.representations.basic import BasicProblemRepresentation
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import (
    QuadraticMatrixRepresentation,
    _validate_curvature,
)


class UnsupportedOrToolsStructureError(ValueError):
    """Raised when OR-Tools inspection cannot verify a representation."""


class OrToolsProblemHandle:
    """Gateway from a native OR-Tools model to explicit representations.

    Accepts either a ``pywraplp.Solver`` (LP/MILP) or a MathOpt
    ``mathopt.Model`` (LP/MILP/QP/MIQP — the only OR-Tools surface that carries a
    quadratic objective). A registered constraint is one user
    :class:`ConstraintBlock`; registrations default to every native component,
    keyed by its OR-Tools name.
    """

    def __init__(
        self,
        model: Any,
        *,
        variables: Mapping[str, Any] | None = None,
        constraints: Mapping[str, Any] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._backend = _backend_of(model)
        self.model = model
        if self._backend == "mathopt":
            self.variables = _registered_mathopt(
                model.variables(), variables, label="variable"
            )
            self.constraints = _registered_mathopt(
                model.linear_constraints(), constraints, label="constraint"
            )
        else:
            self.variables = _registered(model.variables(), variables, label="variable")
            self.constraints = _registered(
                model.constraints(), constraints, label="constraint"
            )
        self.constraint_groups = normalize_constraint_groups(
            constraint_groups, known_names=set(self.constraints)
        )
        self.metadata = dict(metadata or {})

    @property
    def constraint_blocks(self) -> list[ConstraintBlock]:
        return _constraint_blocks(self.constraints, self.constraint_groups)

    def basic_representation(self) -> BasicProblemRepresentation:
        return self._basic_representation_for(
            model=self.model,
            variables=self.variables,
            constraints=self.constraints,
            constraint_groups=self.constraint_groups,
            metadata=self.metadata,
        )

    def _basic_representation_for(
        self,
        *,
        model: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        metadata: Mapping[str, Any],
    ) -> BasicProblemRepresentation:
        solve_native = (
            _solve_native_mathopt if self._backend == "mathopt" else _solve_native
        )
        return BasicProblemRepresentation(
            native_object=model,
            solve_callback=lambda options=None: solve_native(
                model,
                variables,
                constraints,
                metadata=metadata,
                options=options,
            ),
            ablation_callback=lambda constraint_name: self._ablate_basic_problem(
                model=model,
                variables=variables,
                constraints=constraints,
                constraint_groups=constraint_groups,
                metadata=metadata,
                constraint_name=constraint_name,
            ),
            constraint_blocks=_constraint_blocks(constraints, constraint_groups),
            constraint_groups=constraint_groups,
            certificate=basic_certificate(
                "ortools_basic",
                limitations=(
                    "No structural LP/QP claims are made for the native OR-Tools model.",
                    "Native observations depend on the configured pywraplp solver.",
                    "Block ablation solves an independent rebuilt OR-Tools model.",
                ),
            ),
            metadata=metadata,
        )

    def _ablate_basic_problem(
        self,
        *,
        model: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        metadata: Mapping[str, Any],
        constraint_name: str,
    ) -> BasicProblemRepresentation:
        if constraint_name not in constraints:
            raise KeyError(f"Unknown registered OR-Tools constraint {constraint_name!r}.")
        rebuild = (
            _rebuild_without_mathopt if self._backend == "mathopt" else _rebuild_without
        )
        reduced_model, reduced_variables, reduced_constraints = rebuild(
            model, variables, constraints, removed=constraint_name
        )
        groups = {
            group: [name for name in members if name != constraint_name]
            for group, members in constraint_groups.items()
            if any(name != constraint_name for name in members)
        }
        return self._basic_representation_for(
            model=reduced_model,
            variables=reduced_variables,
            constraints=reduced_constraints,
            constraint_groups=groups,
            metadata={
                **dict(metadata),
                "transformation": "remove_constraint",
                "removed_constraint": constraint_name,
            },
        )

    def linear_representation(self) -> LinearMatrixRepresentation:
        if self._backend == "mathopt":
            return _inspect_linear_mathopt(self)
        return _inspect_linear(self)

    def quadratic_representation(self) -> QuadraticMatrixRepresentation:
        if self._backend == "mathopt":
            return _inspect_quadratic_mathopt(self)
        # A pywraplp.Solver is structurally linear, so it can never carry a
        # quadratic objective — wrap a MathOpt model for QP/MIQP.
        raise UnsupportedOrToolsStructureError(
            "A pywraplp.Solver is a linear model with no quadratic objective; "
            "request handle.linear_representation() instead, or wrap a MathOpt "
            "model for quadratic problems."
        )

    def solve(self, *args: Any, **kwargs: Any) -> SolveResult:
        return self.basic_representation().solve(*args, **kwargs)


# --- Native solving ---------------------------------------------------------
def _solve_native(
    model: Any,
    variables: Mapping[str, Any],
    constraints: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any],
    options: SolveParameters | None = None,
    representation_kind: str = "basic_representation",
) -> SolveResult:
    pywraplp = _import_pywraplp()
    _apply_parameters(model, options)
    started = perf_counter()
    raw_status = model.Solve()
    elapsed = perf_counter() - started
    status = _normalized_status(raw_status, pywraplp, options=options)
    has_solution = raw_status in {pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE}
    is_mip = _is_mip(model)

    objective = model.Objective()
    objective_value = float(objective.Value()) if has_solution else None
    native_variables = list(model.variables())
    variable_values = (
        {name: float(variable.solution_value()) for name, variable in variables.items()}
        if has_solution
        else {}
    )
    primal_solution = (
        np.asarray([variable.solution_value() for variable in native_variables], dtype=float)
        if has_solution
        else None
    )
    activity, rhs, slack, duals = _constraint_observations(
        native_variables, constraints, has_solution=has_solution, is_mip=is_mip
    )
    return SolveResult(
        status=status,
        success=is_successful_status(status),
        objective_value=objective_value,
        primal_solution=primal_solution,
        variable_values=variable_values,
        constraint_activity=activity,
        constraint_rhs=rhs,
        constraint_slack=slack,
        constraint_duals=duals,
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name=_solver_name(model),
        solve_time=_solver_time(model, elapsed),
        best_bound=_safe_objective_bound(model) if is_mip and has_solution else None,
        mip_gap=None,
        node_count=_safe_node_count(model) if is_mip else None,
        raw_result=raw_status,
        message=f"OR-Tools pywraplp status code: {raw_status}",
        metadata={
            **dict(metadata),
            "representation_kind": representation_kind,
            "ortools_version": _ortools_version(),
            "pywraplp_status_code": int(raw_status),
            "solver_problem_type": "mip" if is_mip else "lp",
            "variable_names": list(variable_values),
            "constraint_names": list(constraints),
        },
    )


def _constraint_observations(
    native_variables: Sequence[Any],
    constraints: Mapping[str, Any],
    *,
    has_solution: bool,
    is_mip: bool,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    activity: dict[str, float] = {}
    rhs: dict[str, float] = {}
    slack: dict[str, float] = {}
    duals: dict[str, float] = {}
    if not has_solution:
        return activity, rhs, slack, duals
    for name, constraint in constraints.items():
        value = sum(
            constraint.GetCoefficient(variable) * variable.solution_value()
            for variable in native_variables
        )
        activity[name] = float(value)
        lower, upper = constraint.lb(), constraint.ub()
        if math.isfinite(upper):
            rhs[name] = float(upper)
            slack[name] = float(upper - value)
        elif math.isfinite(lower):
            rhs[name] = float(lower)
            slack[name] = float(value - lower)
        if not is_mip:
            dual = _safe_dual(constraint)
            if dual is not None:
                duals[name] = dual
    return activity, rhs, slack, duals


# --- Verified linear inspection ---------------------------------------------
def _inspect_linear(handle: OrToolsProblemHandle) -> LinearMatrixRepresentation:
    model = handle.model
    native_variables = list(model.variables())
    native_constraints = list(model.constraints())
    variable_names = _complete_coverage(
        handle.variables, native_variables, label="variable"
    )
    block_name_by_row = _complete_coverage(
        handle.constraints, native_constraints, label="constraint"
    )

    objective = model.Objective()
    c = np.asarray(
        [objective.GetCoefficient(variable) for variable in native_variables],
        dtype=float,
    )
    variable_types = [_variable_type(variable) for variable in native_variables]
    is_mip = any(value != "continuous" for value in variable_types)
    bounds = [_variable_bounds(variable) for variable in native_variables]

    ineq_rows: list[dict[int, float]] = []
    ineq_rhs: list[float] = []
    ineq_names: list[str] = []
    eq_rows: list[dict[int, float]] = []
    eq_rhs: list[float] = []
    eq_names: list[str] = []
    block_mappings: dict[str, list[RepresentationRef]] = {
        f"constraint:{name}": [] for name in handle.constraints
    }

    for row_index, constraint in enumerate(native_constraints):
        block_name = block_name_by_row[row_index]
        block_id = f"constraint:{block_name}"
        row = {
            column: constraint.GetCoefficient(variable)
            for column, variable in enumerate(native_variables)
            if constraint.GetCoefficient(variable) != 0.0
        }
        lower, upper = constraint.lb(), constraint.ub()
        has_lower, has_upper = math.isfinite(lower), math.isfinite(upper)
        if not has_lower and not has_upper:
            raise UnsupportedOrToolsStructureError(
                f"OR-Tools constraint {constraint.name()!r} has no finite side."
            )
        if has_lower and has_upper and np.isclose(lower, upper):
            index = len(eq_rows)
            eq_rows.append(row)
            eq_rhs.append(float(upper))
            eq_names.append(block_name)
            block_mappings[block_id].append(
                _row_ref("eq_row", index, constraint.name(), "==", block_name)
            )
            continue
        if has_upper:
            index = len(ineq_rows)
            ineq_rows.append(row)
            ineq_rhs.append(float(upper))
            ineq_names.append(block_name if not has_lower else f"{block_name}:upper")
            block_mappings[block_id].append(
                _row_ref("ineq_row", index, constraint.name(), "<=", block_name)
            )
        if has_lower:
            index = len(ineq_rows)
            ineq_rows.append({column: -value for column, value in row.items()})
            ineq_rhs.append(float(-lower))
            ineq_names.append(block_name if not has_upper else f"{block_name}:lower")
            block_mappings[block_id].append(
                _row_ref("ineq_row", index, constraint.name(), ">=", block_name)
            )

    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    bound_blocks, bound_mappings = bound_blocks_and_mappings(variable_names, bounds)
    blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    certificate = _inspection_certificate(
        is_mip=is_mip,
        block_mappings={key: tuple(refs) for key, refs in block_mappings.items()},
        n_variables=len(native_variables),
        n_constraints=len(native_constraints),
    )
    return LinearMatrixRepresentation(
        sense="min" if objective.minimization() else "max",
        c=c,
        variable_types=variable_types,
        A_ub=_rows_to_csr(ineq_rows, len(native_variables)),
        b_ub=np.asarray(ineq_rhs, dtype=float) if ineq_rhs else None,
        A_eq=_rows_to_csr(eq_rows, len(native_variables)),
        b_eq=np.asarray(eq_rhs, dtype=float) if eq_rhs else None,
        bounds=bounds,
        variable_names=variable_names,
        inequality_names=ineq_names,
        equality_names=eq_names,
        constraint_groups=handle.constraint_groups,
        constraint_blocks=blocks,
        certificate=certificate,
        objective_constant=float(objective.offset()),
        metadata={**handle.metadata, "source": "ortools"},
        block_observation_provider=_block_observation_provider(
            native_variables, handle.constraints
        ),
    )


def _inspection_certificate(
    *,
    is_mip: bool,
    block_mappings: Mapping[str, tuple[RepresentationRef, ...]],
    n_variables: int,
    n_constraints: int,
) -> RepresentationCertificate:
    capabilities = (
        "solve_mip" if is_mip else "solve_lp",
        *(() if is_mip else ("lp_duals",)),
        "block_report",
        "block_experiments",
        "scenario_analysis",
        "perturbation_robustness",
        *(("integrality_relaxation",) if is_mip else ()),
    )
    return RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="milp" if is_mip else "lp",
        status="verified",
        source="ortools_milp_inspection" if is_mip else "ortools_lp_inspection",
        block_mappings=block_mappings,
        capabilities=capabilities,
        warnings=(
            "This representation is a verified snapshot read from the native "
            "pywraplp model, not a solver-writer canonicalization.",
        ),
        limitations=(
            "Changes made to the OR-Tools model after inspection are not "
            "reflected in this matrix representation.",
        ),
        metadata={
            "ortools_version": _ortools_version(),
            "inspection_method": "pywraplp_public_model",
            "snapshot_semantics": True,
            "source_variable_count": n_variables,
            "source_constraint_count": n_constraints,
        },
    )


def _block_observation_provider(
    native_variables: Sequence[Any], constraints: Mapping[str, Any]
):
    snapshots = {
        name: (
            np.asarray(
                [constraint.GetCoefficient(variable) for variable in native_variables],
                dtype=float,
            ),
            constraint.lb(),
            constraint.ub(),
        )
        for name, constraint in constraints.items()
    }

    def observe(result: SolveResult):
        activity: dict[str, float] = {}
        rhs: dict[str, float] = {}
        slack: dict[str, float] = {}
        if result.primal_solution is None:
            return activity, rhs, slack
        primal = np.asarray(result.primal_solution, dtype=float)
        for name, (row, lower, upper) in snapshots.items():
            value = float(row @ primal)
            activity[name] = value
            if math.isfinite(upper):
                rhs[name] = float(upper)
                slack[name] = float(upper - value)
            elif math.isfinite(lower):
                rhs[name] = float(lower)
                slack[name] = float(value - lower)
        return activity, rhs, slack

    return observe


def _complete_coverage(
    registered: Mapping[str, Any], native_objects: Sequence[Any], *, label: str
) -> list[str]:
    """Return the registered name for each native object, in native order.

    Verified inspection requires every native component to be registered
    exactly once; otherwise the matrix columns/rows cannot be named honestly.
    """
    pointers = [native_object.this for native_object in native_objects]
    name_by_index: dict[int, str] = {}
    for name, value in registered.items():
        matches = [
            index for index, pointer in enumerate(pointers) if value.this == pointer
        ]
        if len(matches) != 1:
            raise UnsupportedOrToolsStructureError(
                f"Registered OR-Tools {label} {name!r} does not identify exactly "
                "one model component."
            )
        index = matches[0]
        if index in name_by_index:
            raise UnsupportedOrToolsStructureError(
                f"OR-Tools {label} at index {index} is registered by both "
                f"{name_by_index[index]!r} and {name!r}."
            )
        name_by_index[index] = name
    missing = [index for index in range(len(native_objects)) if index not in name_by_index]
    if missing:
        raise UnsupportedOrToolsStructureError(
            f"Verified OR-Tools inspection requires every {label} to be registered "
            f"exactly once; missing native indices {missing}."
        )
    return [name_by_index[index] for index in range(len(native_objects))]


def _variable_type(variable: Any) -> str:
    if not variable.integer():
        return "continuous"
    lower, upper = variable.lb(), variable.ub()
    if math.isfinite(lower) and math.isfinite(upper) and lower >= 0.0 and upper <= 1.0:
        return "binary"
    return "integer"


def _variable_bounds(variable: Any) -> tuple[float | None, float | None]:
    lower, upper = variable.lb(), variable.ub()
    return (
        float(lower) if math.isfinite(lower) else None,
        float(upper) if math.isfinite(upper) else None,
    )


def _row_ref(
    kind: str, index: int, source_name: str, source_sense: str, label: str
) -> RepresentationRef:
    return RepresentationRef(
        kind=kind,
        identifier=index,
        metadata={
            "source_name": str(source_name),
            "source_sense": source_sense,
            "label": label,
        },
    )


def _rows_to_csr(
    rows: Sequence[Mapping[int, float]], columns: int
) -> sparse.csr_matrix | None:
    if not rows:
        return None
    matrix = sparse.lil_matrix((len(rows), columns), dtype=float)
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            matrix[row_index, column] = value
    return matrix.tocsr()


# --- Basic ablation (solver rebuild — pywraplp has no Solver.Clone) ----------
def _rebuild_without(
    model: Any,
    variables: Mapping[str, Any],
    constraints: Mapping[str, Any],
    *,
    removed: str,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Reconstruct the model into a fresh solver, dropping one constraint.

    pywraplp exposes no ``Solver.Clone()``, so ablation rebuilds an independent
    solver from the introspected variables/constraints/objective. The original
    model is never mutated.
    """
    pywraplp = _import_pywraplp()
    new_model = pywraplp.Solver.CreateSolver("SCIP" if _is_mip(model) else "GLOP")
    if new_model is None:
        raise RuntimeError("Could not create an OR-Tools solver for block ablation.")
    infinity = new_model.infinity()
    old_variables = list(model.variables())
    new_variables = [
        _rebuilt_variable(new_model, variable, infinity) for variable in old_variables
    ]
    # Within one solver ``index()`` is a stable, hashable column id (the SWIG
    # ``.this`` pointer is unhashable, and identity is only needed across solvers).
    column_by_index = {
        variable.index(): position for position, variable in enumerate(old_variables)
    }

    reduced_constraints: dict[str, Any] = {}
    for name, constraint in constraints.items():
        if name == removed:
            continue
        lower, upper = constraint.lb(), constraint.ub()
        rebuilt = new_model.Constraint(
            lower if math.isfinite(lower) else -infinity,
            upper if math.isfinite(upper) else infinity,
            constraint.name(),
        )
        for column, variable in enumerate(old_variables):
            coefficient = constraint.GetCoefficient(variable)
            if coefficient != 0.0:
                rebuilt.SetCoefficient(new_variables[column], coefficient)
        reduced_constraints[name] = rebuilt

    old_objective = model.Objective()
    new_objective = new_model.Objective()
    for column, variable in enumerate(old_variables):
        new_objective.SetCoefficient(
            new_variables[column], old_objective.GetCoefficient(variable)
        )
    new_objective.SetOffset(old_objective.offset())
    if old_objective.minimization():
        new_objective.SetMinimization()
    else:
        new_objective.SetMaximization()

    reduced_variables = {
        name: new_variables[column_by_index[variable.index()]]
        for name, variable in variables.items()
        if variable.index() in column_by_index
    }
    return new_model, reduced_variables, reduced_constraints


def _rebuilt_variable(new_model: Any, variable: Any, infinity: float) -> Any:
    lower = variable.lb()
    upper = variable.ub()
    lower = lower if math.isfinite(lower) else -infinity
    upper = upper if math.isfinite(upper) else infinity
    if variable.integer():
        return new_model.IntVar(lower, upper, variable.name())
    return new_model.NumVar(lower, upper, variable.name())


# --- Registration and blocks ------------------------------------------------
def _registered(
    native_objects: Sequence[Any],
    registered: Mapping[str, Any] | None,
    *,
    label: str,
) -> dict[str, Any]:
    discovered = list(native_objects)
    if registered is None:
        result: dict[str, Any] = {}
        for index, native_object in enumerate(discovered):
            candidate = native_object.name() or f"{label}_{index}"
            name = candidate if candidate not in result else f"{label}_{index}"
            result[name] = native_object
        return result
    result = {str(name): value for name, value in registered.items()}
    # pywraplp wrappers are not identity-stable and ``index()`` is only unique
    # within a solver, so membership is checked via the underlying SWIG pointer.
    pointers = [native_object.this for native_object in discovered]
    invalid = [
        name
        for name, value in result.items()
        if not any(value.this == pointer for pointer in pointers)
    ]
    if invalid:
        raise ValueError(
            f"Registered OR-Tools {label}(s) are not part of the model: "
            f"{', '.join(invalid)}."
        )
    seen: list[Any] = []
    for value in result.values():
        if any(value.this == pointer for pointer in seen):
            raise ValueError(f"Registered OR-Tools {label} components must be unique.")
        seen.append(value.this)
    return result


def _constraint_blocks(
    constraints: Mapping[str, Any], groups: Mapping[str, Sequence[str]]
) -> list[ConstraintBlock]:
    return [
        constraint_block(
            name,
            constraint,
            kind="ortools_linear_constraint",
            groups=groups,
            metadata={"source_name": _native_name(constraint)},
        )
        for name, constraint in constraints.items()
    ]


def _native_name(obj: Any) -> str:
    """Return an OR-Tools object's name across both APIs.

    pywraplp exposes ``name()`` (a method); MathOpt exposes ``name`` (an
    attribute). This is the only divergence in block construction.
    """
    name = obj.name
    return str(name() if callable(name) else name)


# --- Solver parameters and result helpers -----------------------------------
def _apply_parameters(model: Any, options: SolveParameters | None) -> None:
    if options is None:
        return
    if options.time_limit is not None:
        model.SetTimeLimit(int(float(options.time_limit) * 1000.0))


def _normalized_status(
    raw_status: int, pywraplp: Any, *, options: SolveParameters | None
) -> str:
    solver = pywraplp.Solver
    if raw_status == solver.OPTIMAL:
        return "optimal"
    if raw_status == solver.FEASIBLE:
        return "time_limit" if options is not None and options.time_limit is not None else "unknown"
    if raw_status == solver.INFEASIBLE:
        return "infeasible"
    if raw_status == solver.UNBOUNDED:
        return "unbounded"
    if raw_status == solver.ABNORMAL:
        return "solver_error"
    return "unknown"


def _is_mip(model: Any) -> bool:
    return any(variable.integer() for variable in model.variables())


def _solver_name(model: Any) -> str:
    name = _safe_call(model.SolverVersion)
    return f"ortools:{name}" if name else "ortools"


def _solver_time(model: Any, elapsed: float) -> float:
    milliseconds = _safe_call(model.wall_time)
    return float(milliseconds) / 1000.0 if milliseconds is not None else float(elapsed)


def _safe_objective_bound(model: Any) -> float | None:
    value = _safe_call(model.Objective().BestBound)
    return float(value) if value is not None else None


def _safe_node_count(model: Any) -> int | None:
    value = _safe_call(model.nodes)
    return int(value) if value is not None else None


def _safe_dual(constraint: Any) -> float | None:
    value = _safe_call(constraint.dual_value)
    return float(value) if value is not None else None


def _safe_call(method: Any) -> Any:
    try:
        return method()
    except Exception:
        return None


# --- MathOpt backend (LP/MILP/QP/MIQP) --------------------------------------
def _registered_mathopt(
    native_objects: Sequence[Any],
    registered: Mapping[str, Any] | None,
    *,
    label: str,
) -> dict[str, Any]:
    discovered = list(native_objects)
    if registered is None:
        result: dict[str, Any] = {}
        for index, native_object in enumerate(discovered):
            candidate = native_object.name or f"{label}_{index}"
            name = candidate if candidate not in result else f"{label}_{index}"
            result[name] = native_object
        return result
    result = {str(name): value for name, value in registered.items()}
    # MathOpt objects carry a stable, hashable integer ``id`` within their model.
    known_ids = {native_object.id for native_object in discovered}
    invalid = [name for name, value in result.items() if value.id not in known_ids]
    if invalid:
        raise ValueError(
            f"Registered OR-Tools {label}(s) are not part of the model: "
            f"{', '.join(invalid)}."
        )
    if len({value.id for value in result.values()}) != len(result):
        raise ValueError(f"Registered OR-Tools {label} components must be unique.")
    return result


def _solve_native_mathopt(
    model: Any,
    variables: Mapping[str, Any],
    constraints: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any],
    options: SolveParameters | None = None,
    representation_kind: str = "basic_representation",
) -> SolveResult:
    mathopt = _import_mathopt()
    native_variables = list(model.variables())
    is_mip = any(variable.integer for variable in native_variables)
    is_quadratic = _mathopt_has_quadratic(model)
    solver_type = (
        mathopt.SolverType.GSCIP if (is_mip or is_quadratic) else mathopt.SolverType.GLOP
    )
    params = None
    if options is not None and options.time_limit is not None:
        import datetime

        params = mathopt.SolveParameters(
            time_limit=datetime.timedelta(seconds=float(options.time_limit))
        )
    started = perf_counter()
    try:
        result = mathopt.solve(model, solver_type, params=params)
    except Exception as exc:
        return _mathopt_error_result(exc, solver_type, metadata)
    elapsed = perf_counter() - started
    status, success = _normalized_mathopt_status(result.termination.reason, mathopt)
    has_solution = result.has_primal_feasible_solution()
    objective_value = float(result.objective_value()) if has_solution else None
    variable_values = (
        {name: float(result.variable_values(variable)) for name, variable in variables.items()}
        if has_solution
        else {}
    )
    primal_solution = (
        np.asarray(
            [result.variable_values(variable) for variable in native_variables],
            dtype=float,
        )
        if has_solution
        else None
    )
    activity, rhs, slack, duals = _mathopt_constraint_observations(
        native_variables,
        constraints,
        result,
        has_solution=has_solution,
        allow_duals=not (is_mip or is_quadratic) and result.has_dual_feasible_solution(),
    )
    return SolveResult(
        status=status,
        success=success,
        objective_value=objective_value,
        primal_solution=primal_solution,
        variable_values=variable_values,
        constraint_activity=activity,
        constraint_rhs=rhs,
        constraint_slack=slack,
        constraint_duals=duals,
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name=f"ortools_mathopt:{solver_type}",
        solve_time=float(elapsed),
        best_bound=_mathopt_best_bound(result) if (is_mip and has_solution) else None,
        mip_gap=None,
        node_count=None,
        raw_result=result,
        message=f"OR-Tools MathOpt termination: {result.termination.reason}",
        metadata={
            **dict(metadata),
            "representation_kind": representation_kind,
            "ortools_version": _ortools_version(),
            "mathopt_solver_type": str(solver_type),
            "solver_problem_type": "miqp_or_qp" if is_quadratic else ("mip" if is_mip else "lp"),
            "variable_names": list(variable_values),
            "constraint_names": list(constraints),
        },
    )


def _mathopt_error_result(
    exc: Exception, solver_type: Any, metadata: Mapping[str, Any]
) -> SolveResult:
    return SolveResult(
        status="solver_error",
        success=False,
        objective_value=None,
        primal_solution=None,
        variable_values={},
        constraint_activity={},
        constraint_rhs={},
        constraint_slack={},
        constraint_duals={},
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name=f"ortools_mathopt:{solver_type}",
        solve_time=None,
        raw_result=None,
        metadata={**dict(metadata)},
        message=str(exc),
    )


def _mathopt_constraint_observations(
    native_variables: Sequence[Any],
    constraints: Mapping[str, Any],
    result: Any,
    *,
    has_solution: bool,
    allow_duals: bool,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    activity: dict[str, float] = {}
    rhs: dict[str, float] = {}
    slack: dict[str, float] = {}
    duals: dict[str, float] = {}
    if not has_solution:
        return activity, rhs, slack, duals
    dual_values = result.dual_values() if allow_duals else {}
    for name, constraint in constraints.items():
        value = sum(
            constraint.get_coefficient(variable) * result.variable_values(variable)
            for variable in native_variables
        )
        activity[name] = float(value)
        lower, upper = constraint.lower_bound, constraint.upper_bound
        if math.isfinite(upper):
            rhs[name] = float(upper)
            slack[name] = float(upper - value)
        elif math.isfinite(lower):
            rhs[name] = float(lower)
            slack[name] = float(value - lower)
        if constraint in dual_values:
            duals[name] = float(dual_values[constraint])
    return activity, rhs, slack, duals


# --- MathOpt verified inspection --------------------------------------------
def _inspect_linear_mathopt(handle: OrToolsProblemHandle) -> LinearMatrixRepresentation:
    if _mathopt_has_quadratic(handle.model):
        raise UnsupportedOrToolsStructureError(
            "The MathOpt objective is quadratic; request "
            "handle.quadratic_representation() instead."
        )
    return _build_mathopt_matrix(handle, quadratic=False)


def _inspect_quadratic_mathopt(
    handle: OrToolsProblemHandle,
) -> QuadraticMatrixRepresentation:
    if not _mathopt_has_quadratic(handle.model):
        raise UnsupportedOrToolsStructureError(
            "The MathOpt objective is linear; request "
            "handle.linear_representation() instead."
        )
    return _build_mathopt_matrix(handle, quadratic=True)


def _build_mathopt_matrix(handle: OrToolsProblemHandle, *, quadratic: bool) -> Any:
    model = handle.model
    native_variables = list(model.variables())
    native_constraints = list(model.linear_constraints())
    variable_names = _complete_coverage_mathopt(
        handle.variables, native_variables, label="variable"
    )
    block_name_by_row = _complete_coverage_mathopt(
        handle.constraints, native_constraints, label="constraint"
    )
    objective = model.objective
    c = np.asarray(
        [objective.get_linear_coefficient(variable) for variable in native_variables],
        dtype=float,
    )
    variable_types = [_mathopt_variable_type(variable) for variable in native_variables]
    is_mip = any(value != "continuous" for value in variable_types)
    bounds = [_mathopt_bounds(variable) for variable in native_variables]
    index_by_id = {variable.id: index for index, variable in enumerate(native_variables)}

    ineq_rows: list[dict[int, float]] = []
    ineq_rhs: list[float] = []
    ineq_names: list[str] = []
    eq_rows: list[dict[int, float]] = []
    eq_rhs: list[float] = []
    eq_names: list[str] = []
    block_mappings: dict[str, list[RepresentationRef]] = {
        f"constraint:{name}": [] for name in handle.constraints
    }
    for row_index, constraint in enumerate(native_constraints):
        block_id = f"constraint:{block_name_by_row[row_index]}"
        row = {
            column: constraint.get_coefficient(variable)
            for column, variable in enumerate(native_variables)
            if constraint.get_coefficient(variable) != 0.0
        }
        lower, upper = constraint.lower_bound, constraint.upper_bound
        has_lower, has_upper = math.isfinite(lower), math.isfinite(upper)
        if not has_lower and not has_upper:
            raise UnsupportedOrToolsStructureError(
                f"MathOpt constraint {constraint.name!r} has no finite side."
            )
        source_name = _native_name(constraint)
        if has_lower and has_upper and np.isclose(lower, upper):
            index = len(eq_rows)
            eq_rows.append(row)
            eq_rhs.append(float(upper))
            eq_names.append(block_name_by_row[row_index])
            block_mappings[block_id].append(_row_ref("eq_row", index, source_name, "==", block_name_by_row[row_index]))
            continue
        if has_upper:
            index = len(ineq_rows)
            ineq_rows.append(row)
            ineq_rhs.append(float(upper))
            ineq_names.append(
                block_name_by_row[row_index] if not has_lower else f"{block_name_by_row[row_index]}:upper"
            )
            block_mappings[block_id].append(_row_ref("ineq_row", index, source_name, "<=", block_name_by_row[row_index]))
        if has_lower:
            index = len(ineq_rows)
            ineq_rows.append({column: -value for column, value in row.items()})
            ineq_rhs.append(float(-lower))
            ineq_names.append(
                block_name_by_row[row_index] if not has_upper else f"{block_name_by_row[row_index]}:lower"
            )
            block_mappings[block_id].append(_row_ref("ineq_row", index, source_name, ">=", block_name_by_row[row_index]))

    Q = None
    if quadratic:
        size = len(native_variables)
        matrix = sparse.lil_matrix((size, size), dtype=float)
        for term in objective.quadratic_terms():
            left = index_by_id[term.key.first_var.id]
            right = index_by_id[term.key.second_var.id]
            value = float(term.coefficient)
            if left == right:
                matrix[left, right] += 2.0 * value
            else:
                matrix[left, right] += value
                matrix[right, left] += value
        Q = matrix.tocsr()

    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    bound_blocks, bound_mappings = bound_blocks_and_mappings(variable_names, bounds)
    blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    sense = "max" if objective.is_maximize else "min"
    certificate = _mathopt_certificate(
        is_mip=is_mip,
        quadratic=quadratic,
        block_mappings={key: tuple(refs) for key, refs in block_mappings.items()},
        n_variables=len(native_variables),
        n_constraints=len(native_constraints),
    )
    common = dict(
        sense=sense,
        c=c,
        variable_types=variable_types,
        A_ub=_rows_to_csr(ineq_rows, len(native_variables)),
        b_ub=np.asarray(ineq_rhs, dtype=float) if ineq_rhs else None,
        A_eq=_rows_to_csr(eq_rows, len(native_variables)),
        b_eq=np.asarray(eq_rhs, dtype=float) if eq_rhs else None,
        bounds=bounds,
        variable_names=variable_names,
        inequality_names=ineq_names,
        equality_names=eq_names,
        constraint_groups=handle.constraint_groups,
        constraint_blocks=blocks,
        certificate=certificate,
        objective_constant=float(objective.offset),
        metadata={**handle.metadata, "source": "ortools_mathopt"},
        block_observation_provider=_mathopt_block_observation_provider(
            native_variables, handle.constraints
        ),
    )
    if quadratic:
        try:
            _validate_curvature(Q, sense=sense)
        except ValueError as exc:
            raise UnsupportedOrToolsStructureError(
                f"MathOpt QP inspection rejected the objective curvature: {exc}"
            ) from exc
        return QuadraticMatrixRepresentation(Q=Q, **common)
    return LinearMatrixRepresentation(**common)


def _mathopt_certificate(
    *,
    is_mip: bool,
    quadratic: bool,
    block_mappings: Mapping[str, tuple[RepresentationRef, ...]],
    n_variables: int,
    n_constraints: int,
) -> RepresentationCertificate:
    problem_class = (
        "miqp" if quadratic and is_mip else "qp" if quadratic else "milp" if is_mip else "lp"
    )
    solve_capability = {
        "lp": "solve_lp",
        "milp": "solve_mip",
        "qp": "solve_qp",
        "miqp": "solve_miqp",
    }[problem_class]
    capabilities = [
        solve_capability,
        *(("qp_duals",) if problem_class == "qp" else ()),
        *(("lp_duals",) if problem_class == "lp" else ()),
        "block_report",
        "block_experiments",
        "scenario_analysis",
        "perturbation_robustness",
        *(("integrality_relaxation",) if is_mip else ()),
    ]
    return RepresentationCertificate(
        representation_kind="quadratic_matrix" if quadratic else "linear_matrix",
        problem_class=problem_class,
        status="verified",
        source=f"ortools_{problem_class}_inspection",
        block_mappings=block_mappings,
        capabilities=tuple(capabilities),
        warnings=(
            "This representation is a verified snapshot read from the native "
            "MathOpt model, not a solver-writer canonicalization.",
        ),
        limitations=(
            "Changes made to the MathOpt model after inspection are not reflected "
            "in this matrix representation.",
            *(
                (
                    "Quadratic-program duals are available only through an "
                    "explicit QP relaxation.",
                )
                if problem_class == "miqp"
                else ()
            ),
        ),
        metadata={
            "ortools_version": _ortools_version(),
            "inspection_method": "mathopt_model",
            "snapshot_semantics": True,
            "source_variable_count": n_variables,
            "source_constraint_count": n_constraints,
        },
    )


def _mathopt_block_observation_provider(
    native_variables: Sequence[Any], constraints: Mapping[str, Any]
):
    snapshots = {
        name: (
            np.asarray(
                [constraint.get_coefficient(variable) for variable in native_variables],
                dtype=float,
            ),
            constraint.lower_bound,
            constraint.upper_bound,
        )
        for name, constraint in constraints.items()
    }

    def observe(result: SolveResult):
        activity: dict[str, float] = {}
        rhs: dict[str, float] = {}
        slack: dict[str, float] = {}
        if result.primal_solution is None:
            return activity, rhs, slack
        primal = np.asarray(result.primal_solution, dtype=float)
        for name, (row, lower, upper) in snapshots.items():
            value = float(row @ primal)
            activity[name] = value
            if math.isfinite(upper):
                rhs[name] = float(upper)
                slack[name] = float(upper - value)
            elif math.isfinite(lower):
                rhs[name] = float(lower)
                slack[name] = float(value - lower)
        return activity, rhs, slack

    return observe


def _complete_coverage_mathopt(
    registered: Mapping[str, Any], native_objects: Sequence[Any], *, label: str
) -> list[str]:
    name_by_index: dict[int, str] = {}
    index_by_id = {obj.id: index for index, obj in enumerate(native_objects)}
    for name, value in registered.items():
        index = index_by_id.get(value.id)
        if index is None:
            raise UnsupportedOrToolsStructureError(
                f"Registered MathOpt {label} {name!r} is not part of the model."
            )
        if index in name_by_index:
            raise UnsupportedOrToolsStructureError(
                f"MathOpt {label} at index {index} is registered by both "
                f"{name_by_index[index]!r} and {name!r}."
            )
        name_by_index[index] = name
    missing = [index for index in range(len(native_objects)) if index not in name_by_index]
    if missing:
        raise UnsupportedOrToolsStructureError(
            f"Verified MathOpt inspection requires every {label} to be registered "
            f"exactly once; missing native indices {missing}."
        )
    return [name_by_index[index] for index in range(len(native_objects))]


def _mathopt_variable_type(variable: Any) -> str:
    if not variable.integer:
        return "continuous"
    lower, upper = variable.lower_bound, variable.upper_bound
    if math.isfinite(lower) and math.isfinite(upper) and lower >= 0.0 and upper <= 1.0:
        return "binary"
    return "integer"


def _mathopt_bounds(variable: Any) -> tuple[float | None, float | None]:
    lower, upper = variable.lower_bound, variable.upper_bound
    return (
        float(lower) if math.isfinite(lower) else None,
        float(upper) if math.isfinite(upper) else None,
    )


def _mathopt_has_quadratic(model: Any) -> bool:
    return any(True for _ in model.objective.quadratic_terms())


def _normalized_mathopt_status(reason: Any, mathopt: Any) -> tuple[str, bool]:
    reasons = mathopt.TerminationReason
    return {
        reasons.OPTIMAL: ("optimal", True),
        reasons.IMPRECISE: ("optimal_inaccurate", True),
        reasons.INFEASIBLE: ("infeasible", False),
        reasons.UNBOUNDED: ("unbounded", False),
        reasons.INFEASIBLE_OR_UNBOUNDED: ("infeasible_or_unbounded", False),
        reasons.FEASIBLE: ("unknown", False),
        reasons.NO_SOLUTION_FOUND: ("unknown", False),
        reasons.NUMERICAL_ERROR: ("solver_error", False),
        reasons.OTHER_ERROR: ("solver_error", False),
    }.get(reason, ("unknown", False))


def _mathopt_best_bound(result: Any) -> float | None:
    try:
        return float(result.best_objective_bound)
    except (AttributeError, TypeError, ValueError):
        return None


def _rebuild_without_mathopt(
    model: Any,
    variables: Mapping[str, Any],
    constraints: Mapping[str, Any],
    *,
    removed: str,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Reconstruct a MathOpt model dropping one constraint; original untouched."""
    mathopt = _import_mathopt()
    new_model = mathopt.Model(name="ablated")
    old_variables = list(model.variables())
    new_variables = [
        new_model.add_variable(
            lb=variable.lower_bound,
            ub=variable.upper_bound,
            is_integer=variable.integer,
            name=variable.name,
        )
        for variable in old_variables
    ]
    column_by_id = {variable.id: index for index, variable in enumerate(old_variables)}

    reduced_constraints: dict[str, Any] = {}
    for name, constraint in constraints.items():
        if name == removed:
            continue
        rebuilt = new_model.add_linear_constraint(name=constraint.name)
        rebuilt.lower_bound = constraint.lower_bound
        rebuilt.upper_bound = constraint.upper_bound
        for variable in old_variables:
            coefficient = constraint.get_coefficient(variable)
            if coefficient != 0.0:
                rebuilt.set_coefficient(new_variables[column_by_id[variable.id]], coefficient)
        reduced_constraints[name] = rebuilt

    objective = model.objective
    new_objective_expr = sum(
        objective.get_linear_coefficient(variable) * new_variables[column_by_id[variable.id]]
        for variable in old_variables
        if objective.get_linear_coefficient(variable) != 0.0
    )
    for term in objective.quadratic_terms():
        left = new_variables[column_by_id[term.key.first_var.id]]
        right = new_variables[column_by_id[term.key.second_var.id]]
        new_objective_expr = new_objective_expr + term.coefficient * left * right
    new_objective_expr = new_objective_expr + objective.offset
    if objective.is_maximize:
        new_model.maximize(new_objective_expr)
    else:
        new_model.minimize(new_objective_expr)

    reduced_variables = {
        name: new_variables[column_by_id[variable.id]]
        for name, variable in variables.items()
        if variable.id in column_by_id
    }
    return new_model, reduced_variables, reduced_constraints


# --- Backend detection and imports ------------------------------------------
def _backend_of(model: Any) -> str:
    pywraplp = _try_import_pywraplp()
    if pywraplp is not None and isinstance(model, pywraplp.Solver):
        return "pywraplp"
    mathopt = _try_import_mathopt()
    if mathopt is not None and isinstance(model, mathopt.Model):
        return "mathopt"
    raise TypeError(
        "model must be an ortools.linear_solver.pywraplp.Solver or a MathOpt "
        "model (ortools.math_opt.python.mathopt.Model)."
    )


def _try_import_pywraplp():
    try:
        from ortools.linear_solver import pywraplp
    except ImportError:
        return None
    return pywraplp


def _try_import_mathopt():
    try:
        from ortools.math_opt.python import mathopt
    except ImportError:
        return None
    return mathopt


def _import_mathopt():
    mathopt = _try_import_mathopt()
    if mathopt is None:
        raise ImportError(
            "OR-Tools MathOpt support requires the optional 'ortools' dependency "
            "(>=9.8). Install it with 'pip install pyoptexplain[ortools]'."
        )
    return mathopt


# --- Imports and version ----------------------------------------------------
def _ortools_version() -> str:
    import ortools

    return str(getattr(ortools, "__version__", "unknown"))


def _import_pywraplp():
    try:
        from ortools.linear_solver import pywraplp
    except ImportError as exc:
        raise ImportError(
            "OrToolsProblemHandle requires the optional 'ortools' dependency. "
            "Install it with 'pip install pyoptexplain[ortools]' or install "
            "'ortools' in your environment."
        ) from exc
    return pywraplp
