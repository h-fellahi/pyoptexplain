"""Problem handle for user-authored Pyomo models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from pyoptexplain.core.blocks import ConstraintBlock, constraint_block
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.core.results import SolveResult
from pyoptexplain.handles._common import (
    structured_scenario_representation,
    basic_certificate,
    bound_blocks_and_mappings,
    normalize_constraint_groups,
    select_registered,
)
from pyoptexplain.representations.basic import BasicProblemRepresentation
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.pyomo_scenario import PyomoScenarioRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.core.solvers import SolveParameters


class UnsupportedPyomoStructureError(ValueError):
    """Raised when Pyomo algebraic inspection cannot verify a representation."""


@dataclass(frozen=True)
class _InspectedPyomoModel:
    sense: str
    Q: sparse.csr_matrix | None
    c: np.ndarray
    variable_types: list[str]
    A_ub: sparse.csr_matrix | None
    b_ub: np.ndarray | None
    A_eq: sparse.csr_matrix | None
    b_eq: np.ndarray | None
    bounds: list[tuple[float | None, float | None]]
    variable_names: list[str]
    inequality_names: list[str]
    equality_names: list[str]
    constraint_blocks: list[ConstraintBlock]
    block_mappings: dict[str, tuple[RepresentationRef, ...]]
    objective_constant: float
    metadata: dict[str, Any]


class PyomoProblemHandle:
    """Gateway from a constructed Pyomo model to explicit representations."""

    def __init__(
        self,
        model: Any,
        *,
        variables: Mapping[str, Any] | None = None,
        constraints: Mapping[str, Any] | None = None,
        parameters: Mapping[str, Any] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        solver: str | Any | None = None,
        solver_options: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        pyo = _import_pyomo()
        if not hasattr(model, "component_objects") or not bool(model.is_constructed()):
            raise TypeError("model must be an already-constructed Pyomo model instance.")
        self.model = model
        self.variables = _registered_components(
            model, pyo.Var, variables, active=True, label="variable"
        )
        self.constraints = _registered_components(
            model, pyo.Constraint, constraints, active=True, label="constraint"
        )
        self.parameters = _registered_components(
            model, pyo.Param, parameters, active=None, label="parameter", mutable_only=True
        )
        self.constraint_groups = normalize_constraint_groups(
            constraint_groups, known_names=set(self.constraints)
        )
        self.solver = solver
        self.solver_options = dict(solver_options or {})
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

    def linear_representation(self) -> LinearMatrixRepresentation:
        inspected = _inspect_pyomo(self)
        if inspected.Q is not None:
            raise UnsupportedPyomoStructureError(
                "Pyomo algebraic inspection found a quadratic objective; request "
                "handle.quadratic_representation() instead."
            )
        certificate = _inspection_certificate(inspected, quadratic=False)
        return LinearMatrixRepresentation(
            sense=inspected.sense,
            c=inspected.c,
            variable_types=inspected.variable_types,
            A_ub=inspected.A_ub,
            b_ub=inspected.b_ub,
            A_eq=inspected.A_eq,
            b_eq=inspected.b_eq,
            bounds=inspected.bounds,
            variable_names=inspected.variable_names,
            inequality_names=inspected.inequality_names,
            equality_names=inspected.equality_names,
            constraint_groups=self.constraint_groups,
            constraint_blocks=inspected.constraint_blocks,
            certificate=certificate,
            objective_constant=inspected.objective_constant,
            metadata={**self.metadata, **inspected.metadata},
            block_observation_provider=_pyomo_block_observation_provider(self),
        )

    def quadratic_representation(self) -> QuadraticMatrixRepresentation:
        inspected = _inspect_pyomo(self)
        if inspected.Q is None:
            raise UnsupportedPyomoStructureError(
                "Pyomo algebraic inspection found a linear objective; request "
                "handle.linear_representation() instead."
            )
        certificate = _inspection_certificate(inspected, quadratic=True)
        return QuadraticMatrixRepresentation(
            sense=inspected.sense,
            Q=inspected.Q,
            c=inspected.c,
            variable_types=inspected.variable_types,
            A_ub=inspected.A_ub,
            b_ub=inspected.b_ub,
            A_eq=inspected.A_eq,
            b_eq=inspected.b_eq,
            bounds=inspected.bounds,
            variable_names=inspected.variable_names,
            inequality_names=inspected.inequality_names,
            equality_names=inspected.equality_names,
            constraint_groups=self.constraint_groups,
            constraint_blocks=inspected.constraint_blocks,
            certificate=certificate,
            objective_constant=inspected.objective_constant,
            metadata={**self.metadata, **inspected.metadata},
            block_observation_provider=_pyomo_block_observation_provider(self),
        )

    def scenario_representation(
        self,
        *,
        extract_structure: bool = False,
        parameters: Sequence[str] | None = None,
        variables: Sequence[str] | None = None,
        constraints: Sequence[str] | None = None,
    ):
        if extract_structure:
            return structured_scenario_representation(self)
        selected_parameters = select_registered(
            self.parameters, parameters, label="Pyomo parameter"
        )
        selected_variables = select_registered(
            self.variables, variables, label="Pyomo variable"
        )
        selected_constraints = select_registered(
            self.constraints, constraints, label="Pyomo constraint"
        )
        selected_groups = {
            group: [name for name in members if name in selected_constraints]
            for group, members in self.constraint_groups.items()
            if any(name in selected_constraints for name in members)
        }
        # One solver instance reused for every case in the loop. With no solver
        # configured this is a persistent appsi HiGHS solver, so each scenario is
        # an incremental update instead of a full model re-export; an explicitly
        # configured solver is honored as-is (object → reused; name → rebuilt).
        scenario_solver = self._scenario_solver()
        # Cache the linear constraint matrix once so per-scenario activity is a
        # matmul instead of an O(m·n) ``pyo.value`` walk over every constraint.
        activity_cache = _LinearActivityCache(self.constraints, _import_pyomo())
        return PyomoScenarioRepresentation(
            model=self.model,
            variables=selected_variables,
            constraints=selected_constraints,
            parameters=selected_parameters,
            constraint_groups=selected_groups,
            solve_callback=lambda options=None: _solve_native(
                self.model,
                self.variables,
                self.constraints,
                solver=scenario_solver,
                solver_options=self.solver_options,
                metadata=self.metadata,
                options=options,
                representation_kind="pyomo_scenario",
                activity_cache=activity_cache,
            ),
            metadata=self.metadata,
        )

    def _scenario_solver(self) -> str | Any:
        """Solver reused across a scenario loop.

        With no solver configured, upgrade the default to a persistent appsi
        HiGHS solver so the loop reuses one solver instance (incremental updates)
        rather than re-exporting the model on every solve; fall back to the
        ``"highs"`` name if the appsi interface is unavailable. An explicitly
        configured solver is returned unchanged — a persistent/appsi *object* is
        naturally reused, while a solver *name* is rebuilt per solve (not reused).
        """
        if self.solver is not None:
            return self.solver
        try:
            from pyomo.contrib.appsi.solvers import Highs as _AppsiHighs
        except ImportError:
            return "highs"
        candidate = _AppsiHighs()
        return candidate if _solver_available(candidate) else "highs"

    def solve(self, *args: Any, **kwargs: Any) -> SolveResult:
        return self.basic_representation().solve(*args, **kwargs)

    def _basic_representation_for(
        self,
        *,
        model: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        metadata: Mapping[str, Any],
    ) -> BasicProblemRepresentation:
        return BasicProblemRepresentation(
            native_object=model,
            solve_callback=lambda options=None: _solve_native(
                model,
                variables,
                constraints,
                solver=self.solver,
                solver_options=self.solver_options,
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
                "pyomo_basic",
                limitations=(
                    "No structural LP/QP/nonlinear claims.",
                    "Native observations depend on the configured Pyomo solver interface.",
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
            raise KeyError(f"Unknown registered Pyomo constraint {constraint_name!r}.")
        from pyomo.core.base.componentuid import ComponentUID

        cloned = model.clone()
        target = ComponentUID(constraints[constraint_name]).find_component_on(cloned)
        if target is None:
            raise ValueError(
                f"Could not locate cloned Pyomo constraint {constraint_name!r}."
            )
        target.deactivate()
        cloned_variables = {
            name: ComponentUID(value).find_component_on(cloned)
            for name, value in variables.items()
        }
        cloned_constraints = {
            name: ComponentUID(value).find_component_on(cloned)
            for name, value in constraints.items()
            if name != constraint_name
        }
        groups = {
            group: [name for name in members if name != constraint_name]
            for group, members in constraint_groups.items()
            if any(name != constraint_name for name in members)
        }
        return self._basic_representation_for(
            model=cloned,
            variables=cloned_variables,
            constraints=cloned_constraints,
            constraint_groups=groups,
            metadata={
                **dict(metadata),
                "transformation": "remove_constraint",
                "removed_constraint": constraint_name,
            },
        )

# --- Algebraic inspection ---------------------------------------------------
def _inspect_pyomo(handle: PyomoProblemHandle) -> _InspectedPyomoModel:
    pyo = _import_pyomo()
    from pyomo.repn.standard_repn import generate_standard_repn

    _require_complete_registration(handle)
    _reject_unsupported_active_components(handle.model)
    objectives = list(
        handle.model.component_data_objects(pyo.Objective, active=True, descend_into=True)
    )
    if len(objectives) != 1:
        raise UnsupportedPyomoStructureError(
            "Verified Pyomo inspection requires exactly one active objective."
        )
    objective = objectives[0]
    objective_repn = generate_standard_repn(objective.expr, compute_values=True)
    _require_polynomial_repn(objective_repn, label="objective", allow_quadratic=True)

    variable_data = [
        item for component in handle.variables.values() for item in _component_data(component)
    ]
    if len({id(item) for item in variable_data}) != len(variable_data):
        raise UnsupportedPyomoStructureError(
            "Registered Pyomo variable components overlap."
        )
    variable_index = {id(item): index for index, item in enumerate(variable_data)}
    names = [str(item.name) for item in variable_data]
    types = [_variable_type(item) for item in variable_data]
    bounds = [_variable_bounds(item, pyo) for item in variable_data]

    c = np.zeros(len(variable_data), dtype=float)
    for variable, coefficient in zip(
        objective_repn.linear_vars, objective_repn.linear_coefs
    ):
        c[_known_variable_index(variable, variable_index)] += float(coefficient)
    Q = sparse.lil_matrix((len(variable_data), len(variable_data)), dtype=float)
    for pair, coefficient in zip(
        objective_repn.quadratic_vars, objective_repn.quadratic_coefs
    ):
        left = _known_variable_index(pair[0], variable_index)
        right = _known_variable_index(pair[1], variable_index)
        value = float(coefficient)
        if left == right:
            Q[left, right] += 2.0 * value
        else:
            Q[left, right] += value
            Q[right, left] += value
    Q = Q.tocsr()
    if Q.nnz == 0:
        Q = None

    ineq_rows: list[dict[int, float]] = []
    ineq_rhs: list[float] = []
    ineq_names: list[str] = []
    eq_rows: list[dict[int, float]] = []
    eq_rhs: list[float] = []
    eq_names: list[str] = []
    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    mappings: dict[str, tuple[RepresentationRef, ...]] = {}

    for block in blocks:
        component = handle.constraints[block.name]
        refs: list[RepresentationRef] = []
        for constraint in _component_data(component):
            repn = generate_standard_repn(constraint.body, compute_values=True)
            _require_polynomial_repn(
                repn, label=f"constraint {constraint.name!r}", allow_quadratic=False
            )
            row = {
                _known_variable_index(variable, variable_index): float(coefficient)
                for variable, coefficient in zip(repn.linear_vars, repn.linear_coefs)
            }
            constant = float(repn.constant or 0.0)
            lower = _value_or_none(constraint.lower, pyo)
            upper = _value_or_none(constraint.upper, pyo)
            if lower is None and upper is None:
                raise UnsupportedPyomoStructureError(
                    f"Pyomo constraint {constraint.name!r} has no finite side."
                )
            if lower is not None and upper is not None and np.isclose(lower, upper):
                index = len(eq_rows)
                eq_rows.append(row)
                eq_rhs.append(upper - constant)
                eq_names.append(str(constraint.name))
                refs.append(_row_ref("eq_row", index, constraint, "=="))
            else:
                if upper is not None:
                    index = len(ineq_rows)
                    ineq_rows.append(row)
                    ineq_rhs.append(upper - constant)
                    ineq_names.append(
                        str(constraint.name)
                        if lower is None
                        else f"{constraint.name}:upper"
                    )
                    refs.append(_row_ref("ineq_row", index, constraint, "<="))
                if lower is not None:
                    index = len(ineq_rows)
                    ineq_rows.append({column: -value for column, value in row.items()})
                    ineq_rhs.append(-(lower - constant))
                    ineq_names.append(
                        str(constraint.name)
                        if upper is None
                        else f"{constraint.name}:lower"
                    )
                    refs.append(_row_ref("ineq_row", index, constraint, ">="))
        mappings[block.id] = tuple(refs)

    bound_blocks, bound_mappings = bound_blocks_and_mappings(names, bounds)
    mappings.update(bound_mappings)
    blocks.extend(bound_blocks)
    metadata = {
        "inspection_method": "pyomo_standard_repn",
        "pyomo_version": _pyomo_version(),
        "snapshot_semantics": True,
        "parameter_values": _parameter_values(handle.parameters, pyo),
        "component_paths": {
            name: str(component.name) for name, component in handle.constraints.items()
        },
    }
    return _InspectedPyomoModel(
        sense="min" if objective.sense == pyo.minimize else "max",
        Q=Q,
        c=c,
        variable_types=types,
        A_ub=_rows_to_csr(ineq_rows, len(names)),
        b_ub=np.asarray(ineq_rhs, dtype=float) if ineq_rhs else None,
        A_eq=_rows_to_csr(eq_rows, len(names)),
        b_eq=np.asarray(eq_rhs, dtype=float) if eq_rhs else None,
        bounds=bounds,
        variable_names=names,
        inequality_names=ineq_names,
        equality_names=eq_names,
        constraint_blocks=blocks,
        block_mappings=mappings,
        objective_constant=float(objective_repn.constant or 0.0),
        metadata=metadata,
    )


def _inspection_certificate(
    inspected: _InspectedPyomoModel, *, quadratic: bool
) -> RepresentationCertificate:
    is_mip = any(value != "continuous" for value in inspected.variable_types)
    problem_class = (
        "miqp" if quadratic and is_mip else "qp" if quadratic else "milp" if is_mip else "lp"
    )
    capabilities = [
        "solve_miqp" if problem_class == "miqp" else
        "solve_qp" if problem_class == "qp" else
        "solve_mip" if problem_class == "milp" else "solve_lp",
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
        source=f"pyomo_{problem_class}_inspection",
        block_mappings=inspected.block_mappings,
        capabilities=tuple(capabilities),
        warnings=(
            "This representation is a verified snapshot from Pyomo algebraic "
            "inspection, not a solver-writer canonicalization.",
        ),
        limitations=(
            "Changes made to the Pyomo model after inspection are not reflected "
            "in this matrix representation.",
        ),
        metadata=inspected.metadata,
    )


# --- Native solving ---------------------------------------------------------
def _solve_native(
    model: Any,
    variables: Mapping[str, Any],
    constraints: Mapping[str, Any],
    *,
    solver: str | Any | None,
    solver_options: Mapping[str, Any],
    metadata: Mapping[str, Any],
    options: SolveParameters | None,
    representation_kind: str = "basic_representation",
    activity_cache: "_LinearActivityCache | None" = None,
) -> SolveResult:
    pyo = _import_pyomo()
    solver_object = _solver_object(solver, pyo)
    solve_options = dict(solver_options)
    if options is not None:
        solve_options.update(dict(options.extra_options))
        if options.time_limit is not None:
            solve_options.setdefault("time_limit", options.time_limit)
        if options.relative_mip_gap is not None:
            solve_options.setdefault("mip_gap", options.relative_mip_gap)
    started = perf_counter()
    try:
        raw = _invoke_solver(solver_object, model, solve_options)
    except Exception as exc:
        return _solver_error_result(
            exc, solver_object=solver_object, model=model, metadata=metadata
        )
    elapsed = perf_counter() - started
    # The appsi persistent interface does not populate the model's ``dual``
    # suffix on solve (unlike SolverFactory); mirror that behavior so duals are
    # extracted identically by ``_existing_duals`` below.
    if _is_appsi(solver_object):
        _load_appsi_duals(solver_object, model, pyo)
    termination = str(
        getattr(raw, "termination_condition", None)
        or getattr(getattr(raw, "solver", None), "termination_condition", "unknown")
    )
    status, success = _normalize_termination(termination)
    objective = next(
        iter(model.component_data_objects(pyo.Objective, active=True, descend_into=True)),
        None,
    )
    objective_value = _value_or_none(objective, pyo) if success and objective is not None else None
    variable_values = {
        str(item.name): float(pyo.value(item))
        for component in variables.values()
        for item in _component_data(component)
        if item.value is not None
    }
    activity, rhs, slack = (
        activity_cache.observe(constraints, pyo)
        if activity_cache is not None
        else _constraint_observations(constraints, pyo)
    )
    best_bound = _best_bound(raw, objective, pyo)
    is_mip = any(
        item.is_integer() or item.is_binary()
        for component in variables.values()
        for item in _component_data(component)
    )
    result_metadata = {
        **metadata,
        "representation_kind": representation_kind,
        "pyomo_termination_condition": termination,
        "pyomo_solver_status": str(
            getattr(getattr(raw, "solver", None), "status", "unknown")
        ),
        **_solver_interface_metadata(solver_object),
    }
    return SolveResult(
        status=status,
        success=success,
        objective_value=objective_value,
        primal_solution=np.asarray(list(variable_values.values()), dtype=float)
        if variable_values
        else None,
        variable_values=variable_values,
        constraint_activity=activity,
        constraint_rhs=rhs,
        constraint_slack=slack,
        constraint_duals=_existing_duals(model, constraints, pyo),
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name=_solver_name(solver_object),
        solve_time=_solver_time(raw, elapsed),
        best_bound=best_bound,
        mip_gap=_relative_gap(objective_value, best_bound) if is_mip else None,
        node_count=None,
        raw_result=raw,
        metadata=result_metadata,
        message=f"Pyomo termination condition: {termination}",
    )


def _solver_error_result(
    exc: Exception, *, solver_object: Any, model: Any, metadata: Mapping[str, Any]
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
        solver_name=_solver_name(solver_object),
        solve_time=None,
        raw_result=None,
        metadata={**metadata, **_solver_interface_metadata(solver_object)},
        message=str(exc),
    )


# --- Registration -----------------------------------------------------------
def _registered_components(
    model: Any,
    component_type: Any,
    registered: Mapping[str, Any] | None,
    *,
    active: bool | None,
    label: str,
    mutable_only: bool = False,
) -> dict[str, Any]:
    discovered = list(
        model.component_objects(component_type, active=active, descend_into=True)
    )
    if mutable_only:
        discovered = [item for item in discovered if bool(getattr(item, "mutable", False))]
    if registered is None:
        return {str(item.name): item for item in discovered}
    result = {str(name): value for name, value in registered.items()}
    if len({id(value) for value in result.values()}) != len(result):
        raise ValueError(f"Registered Pyomo {label} components must be unique.")
    discovered_ids = {id(item) for item in discovered}
    invalid = [name for name, value in result.items() if id(value) not in discovered_ids]
    if invalid:
        raise ValueError(
            f"Registered Pyomo {label}(s) are not eligible active model components: "
            f"{', '.join(invalid)}."
        )
    return result


def _require_complete_registration(handle: PyomoProblemHandle) -> None:
    pyo = _import_pyomo()
    for label, component_type, registered in (
        ("variable", pyo.Var, handle.variables),
        ("constraint", pyo.Constraint, handle.constraints),
    ):
        active = list(
            handle.model.component_objects(component_type, active=True, descend_into=True)
        )
        if {id(value) for value in active} != {id(value) for value in registered.values()}:
            raise UnsupportedPyomoStructureError(
                f"Verified Pyomo inspection requires every active {label} component "
                "to be registered exactly once."
            )


# --- Blocks, variables, and algebraic helpers -------------------------------
def _constraint_blocks(
    constraints: Mapping[str, Any], groups: Mapping[str, Sequence[str]]
) -> list[ConstraintBlock]:
    return [
        constraint_block(
            name,
            component,
            kind="pyomo_constraint",
            groups=groups,
            metadata={
                "component_path": str(component.name),
                "component_count": len(_component_data(component)),
            },
        )
        for name, component in constraints.items()
    ]


def _component_data(component: Any) -> list[Any]:
    return list(component.values()) if hasattr(component, "values") else [component]


def _variable_type(variable: Any) -> str:
    if variable.is_binary():
        return "binary"
    if variable.is_integer():
        return "integer"
    if variable.is_continuous():
        return "continuous"
    raise UnsupportedPyomoStructureError(
        f"Pyomo variable {variable.name!r} uses an unsupported domain."
    )


def _variable_bounds(variable: Any, pyo: Any) -> tuple[float | None, float | None]:
    if variable.fixed:
        value = _value_or_none(variable, pyo)
        return value, value
    return _value_or_none(variable.lb, pyo), _value_or_none(variable.ub, pyo)


def _require_polynomial_repn(repn: Any, *, label: str, allow_quadratic: bool) -> None:
    if repn.nonlinear_expr is not None:
        raise UnsupportedPyomoStructureError(
            f"Pyomo {label} contains unsupported nonlinear expressions."
        )
    if not allow_quadratic and tuple(repn.quadratic_vars or ()):
        raise UnsupportedPyomoStructureError(
            f"Pyomo {label} is quadratic; extracted representations support only "
            "linear constraints."
        )


def _known_variable_index(variable: Any, indexes: Mapping[int, int]) -> int:
    try:
        return indexes[id(variable)]
    except KeyError as exc:
        raise UnsupportedPyomoStructureError(
            f"Expression references unregistered Pyomo variable {variable.name!r}."
        ) from exc


def _rows_to_csr(rows: Sequence[Mapping[int, float]], columns: int) -> sparse.csr_matrix | None:
    if not rows:
        return None
    matrix = sparse.lil_matrix((len(rows), columns), dtype=float)
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            matrix[row_index, column] = value
    return matrix.tocsr()


def _row_ref(kind: str, index: int, constraint: Any, source_sense: str) -> RepresentationRef:
    return RepresentationRef(
        kind=kind,
        identifier=index,
        metadata={
            "source_constraint": str(constraint.name),
            "source_sense": source_sense,
            "component_path": str(constraint.parent_component().name),
        },
    )


def _parameter_values(parameters: Mapping[str, Any], pyo: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, component in parameters.items():
        values = [_value_or_none(item, pyo) for item in _component_data(component)]
        result[name] = values[0] if len(values) == 1 else values
    return result


# --- Block observation and duals --------------------------------------------
def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class _LinearActivityCache:
    """Cached linear-coefficient matrix for fast constraint-activity extraction.

    Built once and reused across a scenario loop: instead of re-walking every
    constraint body with ``pyo.value`` each solve (O(m·n) expression evaluation),
    activity is ``A @ primal`` for the constraints whose coefficients are static
    numeric constants. Constraints that are nonlinear/quadratic, or whose
    coefficients depend on a mutable Param (so ``A`` could change between solves),
    are left out of the matrix and fall back to ``pyo.value`` — correctness is
    never traded for speed. Bounds (read per solve) are cheap and stay exact.
    """

    def __init__(self, constraints: Mapping[str, Any], pyo: Any) -> None:
        from pyomo.repn import generate_standard_repn

        column_of: dict[int, int] = {}
        self._columns: list[Any] = []
        self._row_of: dict[int, int] = {}
        constants: list[float] = []
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        row = 0
        for component in constraints.values():
            for constraint in _component_data(component):
                repn = generate_standard_repn(constraint.body, compute_values=False)
                if (
                    repn.nonlinear_expr is not None
                    or repn.quadratic_coefs
                    or not _is_number(repn.constant)
                    or not all(_is_number(coef) for coef in repn.linear_coefs)
                ):
                    continue  # fall back to pyo.value for this constraint
                self._row_of[id(constraint)] = row
                constants.append(float(repn.constant))
                for coef, variable in zip(repn.linear_coefs, repn.linear_vars):
                    if id(variable) not in column_of:
                        column_of[id(variable)] = len(self._columns)
                        self._columns.append(variable)
                    rows.append(row)
                    cols.append(column_of[id(variable)])
                    data.append(float(coef))
                row += 1
        self._constants = np.asarray(constants, dtype=float)
        self._matrix = (
            sparse.csr_matrix((data, (rows, cols)), shape=(row, len(self._columns)))
            if row
            else None
        )

    def observe(
        self, constraints: Mapping[str, Any], pyo: Any
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        cached = None
        if self._matrix is not None:
            primal = [variable.value for variable in self._columns]
            if all(value is not None for value in primal):
                cached = self._matrix @ np.asarray(primal, dtype=float) + self._constants
        activity: dict[str, float] = {}
        rhs: dict[str, float] = {}
        slack: dict[str, float] = {}
        for component in constraints.values():
            for constraint in _component_data(component):
                if not constraint.active:
                    continue
                name = str(constraint.name)
                row = self._row_of.get(id(constraint))
                if cached is not None and row is not None:
                    value = float(cached[row])
                else:
                    value = float(pyo.value(constraint.body))
                lower = _value_or_none(constraint.lower, pyo)
                upper = _value_or_none(constraint.upper, pyo)
                activity[name] = value
                if upper is not None:
                    rhs[name] = upper
                    slack[name] = upper - value
                elif lower is not None:
                    rhs[name] = lower
                    slack[name] = value - lower
        return activity, rhs, slack


def _constraint_observations(
    constraints: Mapping[str, Any], pyo: Any
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    activity: dict[str, float] = {}
    rhs: dict[str, float] = {}
    slack: dict[str, float] = {}
    for component in constraints.values():
        for constraint in _component_data(component):
            if not constraint.active:
                continue
            name = str(constraint.name)
            value = float(pyo.value(constraint.body))
            lower = _value_or_none(constraint.lower, pyo)
            upper = _value_or_none(constraint.upper, pyo)
            activity[name] = value
            if upper is not None:
                rhs[name] = upper
                slack[name] = upper - value
            elif lower is not None:
                rhs[name] = lower
                slack[name] = value - lower
    return activity, rhs, slack


def _pyomo_block_observation_provider(handle: PyomoProblemHandle):
    pyo = _import_pyomo()
    variable_data = [
        item
        for component in handle.variables.values()
        for item in _component_data(component)
    ]
    constraints = dict(handle.constraints)

    def observe(result: SolveResult):
        previous_values = {id(variable): variable.value for variable in variable_data}
        try:
            for variable in variable_data:
                name = str(variable.name)
                if name not in result.variable_values:
                    return {}, {}, {}
                variable.set_value(result.variable_values[name], skip_validation=True)
            return _constraint_observations(constraints, pyo)
        finally:
            for variable in variable_data:
                variable.set_value(previous_values[id(variable)], skip_validation=True)

    return observe


def _existing_duals(model: Any, constraints: Mapping[str, Any], pyo: Any) -> dict[str, float]:
    suffix = getattr(model, "dual", None)
    if suffix is None or not isinstance(suffix, pyo.Suffix):
        return {}
    result = {}
    for component in constraints.values():
        for constraint in _component_data(component):
            value = suffix.get(constraint, None)
            if value is not None:
                result[str(constraint.name)] = float(value)
    return result


# --- Solver interface and result extraction ---------------------------------
def _solver_object(solver: str | Any | None, pyo: Any) -> Any:
    if solver is None:
        solver = "highs"
    result = pyo.SolverFactory(solver) if isinstance(solver, str) else solver
    if result is None or not _solver_available(result):
        raise ValueError(f"Configured Pyomo solver {solver!r} is not available.")
    return result


def _normalize_termination(value: str) -> tuple[str, bool]:
    normalized = value.lower().replace(" ", "").split(".")[-1]
    if normalized in {"optimal", "globallyoptimal", "locallyoptimal"}:
        return "optimal", True
    if "infeasibleorunbounded" in normalized:
        return "infeasible_or_unbounded", False
    if "infeasible" in normalized:
        return "infeasible", False
    if "unbounded" in normalized:
        return "unbounded", False
    if "maxtime" in normalized or "timelimit" in normalized:
        return "time_limit", False
    return value.lower().replace(" ", "_"), False


def _solver_interface_metadata(solver: Any) -> dict[str, Any]:
    module = type(solver).__module__.lower()
    is_appsi = "appsi" in module
    is_persistent = is_appsi or "persistent" in module
    return {
        "pyomo_solver_interface": f"{type(solver).__module__}.{type(solver).__name__}",
        "pyomo_persistent_solver_eligible": is_persistent,
        "pyomo_native_solver_model_update": (
            "appsi_interface_managed_unverified" if is_appsi else "unknown"
        ),
        "solver_state_reuse": "unknown",
    }


def _solver_name(solver: Any) -> str:
    return str(getattr(solver, "name", None) or type(solver).__name__)


def _solver_time(raw: Any, elapsed: float) -> float:
    value = getattr(raw, "wallclock_time", None)
    if value is None:
        value = getattr(getattr(raw, "solver", None), "time", None)
    return float(value) if value is not None else float(elapsed)


def _result_number(raw: Any, section: str, name: str) -> float | None:
    try:
        value = getattr(getattr(raw, section)[0], name)
        return None if value is None else float(value)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def _best_bound(raw: Any, objective: Any, pyo: Any) -> float | None:
    appsi_value = getattr(raw, "best_objective_bound", None)
    if appsi_value is not None:
        return float(appsi_value)
    if objective is None:
        return None
    side = "lower_bound" if objective.sense == pyo.minimize else "upper_bound"
    return _result_number(raw, "problem", side)


def _relative_gap(objective: float | None, bound: float | None) -> float | None:
    if objective is None or bound is None:
        return None
    return abs(objective - bound) / max(abs(objective), 1e-12)


def _solver_available(solver: Any) -> bool:
    try:
        return bool(solver.available(exception_flag=False))
    except TypeError:
        return bool(solver.available())


def _invoke_solver(solver: Any, model: Any, solve_options: Mapping[str, Any]) -> Any:
    if not _is_appsi(solver):
        return solver.solve(model, options=dict(solve_options))
    config = getattr(solver, "config", None)
    native_options = getattr(solver, "highs_options", None)
    if native_options is None:
        native_options = getattr(solver, "gurobi_options", None)
    for name, value in solve_options.items():
        if config is not None and name in config:
            config[name] = value
        elif native_options is not None:
            native_options[name] = value
        else:
            raise ValueError(
                f"APPSI solver {type(solver).__name__} cannot accept option {name!r}."
            )
    return solver.solve(model)


def _is_appsi(solver: Any) -> bool:
    return "appsi" in type(solver).__module__.lower()


def _load_appsi_duals(solver: Any, model: Any, pyo: Any) -> None:
    """Populate the model's ``dual`` suffix from an appsi solver.

    Only acts when the model carries a ``dual`` suffix (matching SolverFactory,
    which loads duals only then) and the solve exposes duals (LP/QP, not MIP);
    failures leave the suffix untouched so duals are simply absent.
    """
    suffix = getattr(model, "dual", None)
    if suffix is None or not isinstance(suffix, pyo.Suffix):
        return
    try:
        duals = solver.get_duals()
    except Exception:
        return
    for constraint, value in duals.items():
        suffix[constraint] = value


def _reject_unsupported_active_components(model: Any) -> None:
    unsupported = []
    markers = ("sosconstraint", "piecewise", "disjunction", "disjunct", "complementarity")
    for component in model.component_objects(active=True, descend_into=True):
        type_name = type(component).__name__.lower()
        module_name = type(component).__module__.lower()
        if any(marker in type_name or marker in module_name for marker in markers):
            unsupported.append(str(component.name))
    if unsupported:
        raise UnsupportedPyomoStructureError(
            "Verified Pyomo inspection does not support active SOS, Piecewise, "
            "GDP, or complementarity components: "
            + ", ".join(sorted(set(unsupported)))
            + "."
        )


def _value_or_none(value: Any, pyo: Any) -> float | None:
    if value is None:
        return None
    try:
        result = pyo.value(value, exception=False)
    except TypeError:
        result = pyo.value(value)
    return None if result is None else float(result)


# --- Imports and version ----------------------------------------------------
def _pyomo_version() -> str:
    import pyomo

    return str(pyomo.__version__)


def _import_pyomo():
    try:
        import pyomo.environ as pyo
    except ImportError as exc:
        raise ImportError(
            "Pyomo support requires the optional 'pyomo' dependency. Install it "
            "with 'pip install pyoptexplain[pyomo]' or install Pyomo directly."
        ) from exc
    return pyo
