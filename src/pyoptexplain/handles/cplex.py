"""Problem handle for user-authored docplex (CPLEX) models.

Wraps a high-level ``docplex.mp.model.Model``. This first increment provides
native observation/solving (``basic_representation`` + ``solve``) and clone-based
block ablation; verified matrix inspection and native scenarios land in later
increments. docplex is imported lazily so the package imports without it.
"""

from __future__ import annotations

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
    structured_scenario_representation,
    basic_certificate,
    bound_blocks_and_mappings,
    normalize_constraint_groups,
    select_registered,
)
from pyoptexplain.representations.basic import BasicProblemRepresentation
from pyoptexplain.representations.cplex_scenario import CplexScenarioRepresentation
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import (
    QuadraticMatrixRepresentation,
    _validate_curvature,
)
from pyoptexplain.solvers.cplex import _normalized_status


class UnsupportedCplexStructureError(ValueError):
    """Raised when docplex inspection cannot verify a representation."""


class CplexProblemHandle:
    """Gateway from a constructed docplex model to explicit representations.

    A registered constraint is one user :class:`ConstraintBlock`; registrations
    default to every model component, keyed by its docplex name.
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
        docplex_model = _import_docplex_model()
        if not isinstance(model, docplex_model):
            raise TypeError("model must be a docplex.mp.model.Model instance.")
        self.model = model
        self.variables = _registered(model.iter_variables(), variables, label="variable")
        self.constraints = _registered(
            model.iter_constraints(), constraints, label="constraint"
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
        return BasicProblemRepresentation(
            native_object=model,
            solve_callback=lambda options=None: _solve_native(
                model, variables, constraints, metadata=metadata, options=options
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
                "cplex_basic",
                limitations=(
                    "No structural LP/QP claims are made for the native docplex model.",
                    "Block ablation solves an independent cloned docplex model.",
                ),
            ),
            metadata=metadata,
        )

    def _clone_with_removed_constraint(
        self,
        *,
        model: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        constraint_name: str,
    ) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, list[str]]]:
        if constraint_name not in constraints:
            raise KeyError(f"Unknown registered CPLEX constraint {constraint_name!r}.")
        # Map source objects to their clones by position in iteration order, which
        # ``clone()`` preserves. ``.index`` is not usable as a key here: linear and
        # quadratic constraints occupy separate index spaces (both can be index 0),
        # and ``remove_constraint`` invalidates the indexes of the objects we still
        # hold, which breaks chained removals.
        cloned = model.clone()
        cloned_variables_by_position = list(cloned.iter_variables())
        cloned_constraints_by_position = list(cloned.iter_constraints())
        variable_position = {id(variable): position for position, variable in enumerate(model.iter_variables())}
        constraint_position = {id(constraint): position for position, constraint in enumerate(model.iter_constraints())}
        target = cloned_constraints_by_position[constraint_position[id(constraints[constraint_name])]]
        cloned_variables = {
            name: cloned_variables_by_position[variable_position[id(variable)]]
            for name, variable in variables.items()
        }
        cloned_constraints = {
            name: cloned_constraints_by_position[constraint_position[id(constraint)]]
            for name, constraint in constraints.items()
            if name != constraint_name
        }
        cloned.remove_constraint(target)
        groups = {
            group: [name for name in members if name != constraint_name]
            for group, members in constraint_groups.items()
            if any(name != constraint_name for name in members)
        }
        return cloned, cloned_variables, cloned_constraints, groups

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
        cloned, cloned_variables, cloned_constraints, groups = (
            self._clone_with_removed_constraint(
                model=model,
                variables=variables,
                constraints=constraints,
                constraint_groups=constraint_groups,
                constraint_name=constraint_name,
            )
        )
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

    def _ablate_scenario_problem(
        self,
        *,
        model: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        metadata: Mapping[str, Any],
        constraint_name: str,
    ) -> CplexScenarioRepresentation:
        cloned, cloned_variables, cloned_constraints, groups = (
            self._clone_with_removed_constraint(
                model=model,
                variables=variables,
                constraints=constraints,
                constraint_groups=constraint_groups,
                constraint_name=constraint_name,
            )
        )
        return self._scenario_representation_for(
            model=cloned,
            variables=cloned_variables,
            constraints=cloned_constraints,
            constraint_groups=groups,
            metadata={**dict(metadata), "removed_constraint": constraint_name},
        )

    def linear_representation(self) -> LinearMatrixRepresentation:
        if _objective_is_quadratic(self.model):
            raise UnsupportedCplexStructureError(
                "The docplex objective is quadratic; request "
                "handle.quadratic_representation() instead."
            )
        return _build_matrix(self, quadratic=False)

    def quadratic_representation(self) -> QuadraticMatrixRepresentation:
        if not _objective_is_quadratic(self.model):
            raise UnsupportedCplexStructureError(
                "The docplex objective is linear; request "
                "handle.linear_representation() instead."
            )
        return _build_matrix(self, quadratic=True)

    def scenario_representation(
        self,
        *,
        extract_structure: bool = False,
        variables: Sequence[str] | None = None,
        constraints: Sequence[str] | None = None,
    ):
        if extract_structure:
            return structured_scenario_representation(self)
        # A bare-Var objective (e.g. ``max x``) lacks coefficient accessors, so
        # coerce it into a LinearExpr. An existing linear/quadratic objective
        # already exposes a mutable linear part and is left untouched: re-setting
        # the objective to its own expression corrupts a docplex QuadExpr.
        objective = self.model.get_objective_expr()
        linear = objective.linear_part if hasattr(objective, "linear_part") else objective
        if not hasattr(linear, "get_coef"):
            sense = "min" if self.model.objective_sense.name.lower().startswith("min") else "max"
            self.model.set_objective(sense, objective + 0.0)
        selected_variables = select_registered(
            self.variables, variables, label="CPLEX variable"
        )
        selected_constraints = select_registered(
            self.constraints, constraints, label="CPLEX constraint"
        )
        selected_groups = {
            group: [name for name in members if name in selected_constraints]
            for group, members in self.constraint_groups.items()
            if any(name in selected_constraints for name in members)
        }
        return self._scenario_representation_for(
            model=self.model,
            variables=selected_variables,
            constraints=selected_constraints,
            constraint_groups=selected_groups,
            metadata=self.metadata,
        )

    def _scenario_representation_for(
        self,
        *,
        model: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        metadata: Mapping[str, Any],
    ) -> CplexScenarioRepresentation:
        # Cache the constraint coefficient matrix once so per-scenario activity is
        # a matmul instead of a docplex ``lhs.solution_value`` walk per constraint.
        activity_cache = _CplexActivityCache(constraints)
        return CplexScenarioRepresentation(
            model=model,
            variables=variables,
            constraints=constraints,
            constraint_groups=constraint_groups,
            solve_callback=lambda options=None: _solve_native(
                model,
                variables,
                constraints,
                metadata=metadata,
                options=options,
                representation_kind="cplex_scenario",
                activity_cache=activity_cache,
            ),
            constraint_blocks=_constraint_blocks(constraints, constraint_groups),
            metadata=metadata,
            ablation_callback=lambda constraint_name: self._ablate_scenario_problem(
                model=model,
                variables=variables,
                constraints=constraints,
                constraint_groups=constraint_groups,
                metadata=metadata,
                constraint_name=constraint_name,
            ),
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
    activity_cache: "_CplexActivityCache | None" = None,
) -> SolveResult:
    _apply_parameters(model, options)
    started = perf_counter()
    solution = model.solve()
    elapsed = perf_counter() - started
    details = model.solve_details
    status = _normalized_status(str(details.status))
    has_solution = solution is not None
    is_mip = any(not variable.is_continuous() for variable in model.iter_variables())
    objective_value = float(solution.get_objective_value()) if has_solution else None
    variable_values = (
        {name: float(variable.solution_value) for name, variable in variables.items()}
        if has_solution
        else {}
    )
    primal_solution = (
        np.asarray(
            [variable.solution_value for variable in model.iter_variables()], dtype=float
        )
        if has_solution
        else None
    )
    activity, rhs, slack, duals = (
        activity_cache.observe(constraints, has_solution=has_solution, is_mip=is_mip)
        if activity_cache is not None
        else _constraint_observations(constraints, has_solution=has_solution, is_mip=is_mip)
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
        solver_name="cplex",
        solve_time=float(getattr(details, "time", None) or elapsed),
        best_bound=_safe_float(getattr(details, "best_bound", None)) if is_mip else None,
        mip_gap=_safe_float(getattr(details, "mip_relative_gap", None))
        if is_mip and has_solution
        else None,
        node_count=None,
        raw_result=solution,
        message=f"CPLEX status: {details.status}",
        metadata={
            **dict(metadata),
            "representation_kind": representation_kind,
            "cplex_status_code": int(getattr(details, "status_code", -1)),
            "solver_problem_type": "mip" if is_mip else "lp",
            "variable_names": list(variable_values),
            "constraint_names": list(constraints),
        },
    )


class _CplexActivityCache:
    """Cached linear-coefficient matrix for fast constraint-activity extraction.

    Built once and reused across a scenario loop: instead of evaluating every
    constraint's ``lhs.solution_value`` each solve (docplex walks the expression,
    O(m·n)), activity is ``A @ primal`` over a cached coefficient matrix. RHS,
    slack and duals are O(m) docplex reads and stay as-is. Non-linear constraints
    are skipped exactly as ``_constraint_observations`` skips them.
    """

    def __init__(self, constraints: Mapping[str, Any]) -> None:
        column_of: dict[int, int] = {}
        self._columns: list[Any] = []
        self._rows: list[tuple[str, Any, int | None]] = []
        constants: list[float] = []
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        row = 0
        for name, constraint in constraints.items():
            if not _is_linear_constraint(constraint):
                self._rows.append((name, constraint, None))
                continue
            lhs = constraint.lhs
            self._rows.append((name, constraint, row))
            # A bare ``Var`` left-hand side (e.g. ``x <= 5``) iterates to a single
            # ``1 * var`` term and carries no constant attribute.
            constants.append(float(getattr(lhs, "constant", 0.0)))
            for variable, coefficient in lhs.iter_terms():
                if id(variable) not in column_of:
                    column_of[id(variable)] = len(self._columns)
                    self._columns.append(variable)
                rows.append(row)
                cols.append(column_of[id(variable)])
                data.append(float(coefficient))
            row += 1
        self._constants = np.asarray(constants, dtype=float)
        self._matrix = (
            sparse.csr_matrix((data, (rows, cols)), shape=(row, len(self._columns)))
            if row
            else None
        )

    def observe(
        self, constraints: Mapping[str, Any], *, has_solution: bool, is_mip: bool
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        activity: dict[str, float] = {}
        rhs: dict[str, float] = {}
        slack: dict[str, float] = {}
        duals: dict[str, float] = {}
        if not has_solution:
            return activity, rhs, slack, duals
        activities = None
        if self._matrix is not None:
            primal = np.asarray(
                [variable.solution_value for variable in self._columns], dtype=float
            )
            activities = self._matrix @ primal + self._constants
        for name, constraint, row in self._rows:
            if row is None:
                continue
            value = float(activities[row])
            right = float(constraint.cplex_num_rhs())
            sense = constraint.sense.name
            activity[name] = value
            rhs[name] = right
            if sense == "LE":
                slack[name] = right - value
            elif sense == "GE":
                slack[name] = value - right
            else:
                slack[name] = abs(value - right)
            if not is_mip:
                dual = _safe_float(lambda: constraint.dual_value)
                if dual is not None:
                    duals[name] = dual
        return activity, rhs, slack, duals


def _constraint_observations(
    constraints: Mapping[str, Any], *, has_solution: bool, is_mip: bool
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    activity: dict[str, float] = {}
    rhs: dict[str, float] = {}
    slack: dict[str, float] = {}
    duals: dict[str, float] = {}
    if not has_solution:
        return activity, rhs, slack, duals
    for name, constraint in constraints.items():
        if not _is_linear_constraint(constraint):
            continue
        value = float(constraint.lhs.solution_value)
        right = float(constraint.cplex_num_rhs())
        sense = constraint.sense.name
        activity[name] = value
        rhs[name] = right
        if sense == "LE":
            slack[name] = right - value
        elif sense == "GE":
            slack[name] = value - right
        else:
            slack[name] = abs(value - right)
        if not is_mip:
            dual = _safe_float(lambda: constraint.dual_value)
            if dual is not None:
                duals[name] = dual
    return activity, rhs, slack, duals


# --- Verified matrix inspection ---------------------------------------------
def _build_matrix(handle: CplexProblemHandle, *, quadratic: bool) -> Any:
    model = handle.model
    native_variables = list(model.iter_variables())
    native_constraints = list(model.iter_constraints())
    variable_names = _complete_coverage(
        handle.variables, native_variables, label="variable"
    )
    block_name_by_position = _complete_coverage(
        handle.constraints, native_constraints, label="constraint"
    )
    column_by_index = {variable.index: column for column, variable in enumerate(native_variables)}
    n_variables = len(native_variables)

    objective = _objective_expr(model)
    c = np.zeros(n_variables, dtype=float)
    for variable, coefficient in objective.iter_terms():
        c[column_by_index[variable.index]] += float(coefficient)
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
    for position, constraint in enumerate(native_constraints):
        _emit_constraint_rows(
            constraint,
            block_name=block_name_by_position[position],
            column_by_index=column_by_index,
            ineq_rows=ineq_rows,
            ineq_rhs=ineq_rhs,
            ineq_names=ineq_names,
            eq_rows=eq_rows,
            eq_rhs=eq_rhs,
            eq_names=eq_names,
            block_mappings=block_mappings,
        )

    Q = None
    if quadratic:
        matrix = sparse.lil_matrix((n_variables, n_variables), dtype=float)
        for left, right, coefficient in objective.iter_quad_triplets():
            i = column_by_index[left.index]
            j = column_by_index[right.index]
            value = float(coefficient)
            if i == j:
                matrix[i, i] += 2.0 * value
            else:
                matrix[i, j] += value
                matrix[j, i] += value
        Q = matrix.tocsr()

    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    bound_blocks, bound_mappings = bound_blocks_and_mappings(variable_names, bounds)
    blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    sense = "min" if model.objective_sense.name.lower().startswith("min") else "max"
    certificate = _inspection_certificate(
        is_mip=is_mip,
        quadratic=quadratic,
        block_mappings={key: tuple(refs) for key, refs in block_mappings.items()},
        n_variables=n_variables,
        n_constraints=len(native_constraints),
    )
    common = dict(
        sense=sense,
        c=c,
        variable_types=variable_types,
        A_ub=_rows_to_csr(ineq_rows, n_variables),
        b_ub=np.asarray(ineq_rhs, dtype=float) if ineq_rhs else None,
        A_eq=_rows_to_csr(eq_rows, n_variables),
        b_eq=np.asarray(eq_rhs, dtype=float) if eq_rhs else None,
        bounds=bounds,
        variable_names=variable_names,
        inequality_names=ineq_names,
        equality_names=eq_names,
        constraint_groups=handle.constraint_groups,
        constraint_blocks=blocks,
        certificate=certificate,
        objective_constant=float(objective.constant),
        metadata={**handle.metadata, "source": "cplex"},
        block_observation_provider=_block_observation_provider(handle),
    )
    if quadratic:
        try:
            _validate_curvature(Q, sense=sense)
        except ValueError as exc:
            raise UnsupportedCplexStructureError(
                f"docplex QP inspection rejected the objective curvature: {exc}"
            ) from exc
        return QuadraticMatrixRepresentation(Q=Q, **common)
    return LinearMatrixRepresentation(**common)


def _emit_constraint_rows(
    constraint: Any,
    *,
    block_name: str,
    column_by_index: Mapping[int, int],
    ineq_rows: list[dict[int, float]],
    ineq_rhs: list[float],
    ineq_names: list[str],
    eq_rows: list[dict[int, float]],
    eq_rhs: list[float],
    eq_names: list[str],
    block_mappings: dict[str, list[RepresentationRef]],
) -> None:
    block_id = f"constraint:{block_name}"
    source_name = str(constraint.name or block_name)
    if _is_linear_constraint(constraint):
        row = {
            column_by_index[variable.index]: float(coefficient)
            for variable, coefficient in constraint.iter_net_linear_coefs()
            if float(coefficient) != 0.0
        }
        rhs = float(constraint.cplex_num_rhs())
        sense = constraint.sense.name
        if sense == "EQ":
            index = len(eq_rows)
            eq_rows.append(row)
            eq_rhs.append(rhs)
            eq_names.append(block_name)
            block_mappings[block_id].append(_row_ref("eq_row", index, source_name, "==", block_name))
        elif sense == "LE":
            index = len(ineq_rows)
            ineq_rows.append(row)
            ineq_rhs.append(rhs)
            ineq_names.append(block_name)
            block_mappings[block_id].append(_row_ref("ineq_row", index, source_name, "<=", block_name))
        elif sense == "GE":
            index = len(ineq_rows)
            ineq_rows.append({column: -value for column, value in row.items()})
            ineq_rhs.append(-rhs)
            ineq_names.append(block_name)
            block_mappings[block_id].append(_row_ref("ineq_row", index, source_name, ">=", block_name))
        else:
            raise UnsupportedCplexStructureError(
                f"CPLEX constraint {block_name!r} has unsupported sense {sense!r}."
            )
        return
    if _is_range_constraint(constraint):
        constant = float(getattr(constraint.expr, "constant", 0.0))
        row = {
            column_by_index[variable.index]: float(coefficient)
            for variable, coefficient in constraint.expr.iter_terms()
            if float(coefficient) != 0.0
        }
        upper = float(constraint.ub) - constant
        lower = float(constraint.lb) - constant
        index = len(ineq_rows)
        ineq_rows.append(row)
        ineq_rhs.append(upper)
        ineq_names.append(f"{block_name}:upper")
        block_mappings[block_id].append(_row_ref("ineq_row", index, source_name, "<=", block_name))
        index = len(ineq_rows)
        ineq_rows.append({column: -value for column, value in row.items()})
        ineq_rhs.append(-lower)
        ineq_names.append(f"{block_name}:lower")
        block_mappings[block_id].append(_row_ref("ineq_row", index, source_name, ">=", block_name))
        return
    raise UnsupportedCplexStructureError(
        f"CPLEX constraint {block_name!r} is not a supported linear or range "
        "constraint; quadratic, indicator, SOS and PWL constraints are not "
        "inspectable. Use handle.basic_representation() instead."
    )


def _inspection_certificate(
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
        source=f"cplex_{problem_class}_inspection",
        block_mappings=block_mappings,
        capabilities=tuple(capabilities),
        warnings=(
            "This representation is a verified snapshot read from the native "
            "docplex model, not a solver-writer canonicalization.",
        ),
        limitations=(
            "Changes made to the docplex model after inspection are not reflected "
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
            "inspection_method": "docplex_model",
            "snapshot_semantics": True,
            "source_variable_count": n_variables,
            "source_constraint_count": n_constraints,
        },
    )


def _block_observation_provider(handle: CplexProblemHandle):
    native_variables = list(handle.model.iter_variables())
    column_by_index = {variable.index: column for column, variable in enumerate(native_variables)}
    snapshots = {}
    for name, constraint in handle.constraints.items():
        if not _is_linear_constraint(constraint):
            continue
        row = np.zeros(len(native_variables), dtype=float)
        for variable, coefficient in constraint.iter_net_linear_coefs():
            row[column_by_index[variable.index]] = float(coefficient)
        snapshots[name] = (row, constraint.sense.name, float(constraint.cplex_num_rhs()))

    def observe(result: SolveResult):
        activity: dict[str, float] = {}
        rhs: dict[str, float] = {}
        slack: dict[str, float] = {}
        if result.primal_solution is None:
            return activity, rhs, slack
        primal = np.asarray(result.primal_solution, dtype=float)
        for name, (row, sense, right) in snapshots.items():
            value = float(row @ primal)
            activity[name] = value
            rhs[name] = right
            if sense == "LE":
                slack[name] = right - value
            elif sense == "GE":
                slack[name] = value - right
            else:
                slack[name] = abs(value - right)
        return activity, rhs, slack

    return observe


def _complete_coverage(
    registered: Mapping[str, Any], native_objects: Sequence[Any], *, label: str
) -> list[str]:
    position_by_index = {obj.index: position for position, obj in enumerate(native_objects)}
    name_by_position: dict[int, str] = {}
    for name, value in registered.items():
        position = position_by_index.get(value.index)
        if position is None:
            raise UnsupportedCplexStructureError(
                f"Registered CPLEX {label} {name!r} is not part of the model."
            )
        if position in name_by_position:
            raise UnsupportedCplexStructureError(
                f"CPLEX {label} at position {position} is registered by both "
                f"{name_by_position[position]!r} and {name!r}."
            )
        name_by_position[position] = name
    missing = [
        position for position in range(len(native_objects)) if position not in name_by_position
    ]
    if missing:
        raise UnsupportedCplexStructureError(
            f"Verified CPLEX inspection requires every {label} to be registered "
            f"exactly once; missing native positions {missing}."
        )
    return [name_by_position[position] for position in range(len(native_objects))]


def _objective_expr(model: Any) -> Any:
    """Return the objective as a proper expression.

    docplex returns a bare ``Var`` for single-variable objectives (e.g.
    ``max x``), which lacks ``.constant`` / ``.get_coef``; adding ``0.0`` coerces
    it to a ``LinearExpr`` (a ``QuadExpr`` is preserved).
    """
    return model.get_objective_expr() + 0.0


def _objective_is_quadratic(model: Any) -> bool:
    objective = _objective_expr(model)
    if not hasattr(objective, "iter_quad_triplets"):
        return False
    return any(True for _ in objective.iter_quad_triplets())


def _variable_type(variable: Any) -> str:
    if variable.is_binary():
        return "binary"
    if variable.is_integer():
        return "integer"
    return "continuous"


def _variable_bounds(variable: Any) -> tuple[float | None, float | None]:
    lower = float(variable.lb)
    upper = float(variable.ub)
    return (
        None if lower <= -1e19 else lower,
        None if upper >= 1e19 else upper,
    )


def _is_range_constraint(constraint: Any) -> bool:
    return (
        hasattr(constraint, "expr")
        and hasattr(constraint, "lb")
        and hasattr(constraint, "ub")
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


# --- Registration and blocks ------------------------------------------------
def _registered(
    discovered: Any, registered: Mapping[str, Any] | None, *, label: str
) -> dict[str, Any]:
    discovered = list(discovered)
    if registered is None:
        result: dict[str, Any] = {}
        for index, native_object in enumerate(discovered):
            candidate = native_object.name or f"{label}_{index}"
            name = candidate if candidate not in result else f"{label}_{index}"
            result[name] = native_object
        return result
    result = {str(name): value for name, value in registered.items()}
    known = {id(native_object) for native_object in discovered}
    invalid = [name for name, value in result.items() if id(value) not in known]
    if invalid:
        raise ValueError(
            f"Registered CPLEX {label}(s) are not part of the model: "
            f"{', '.join(invalid)}."
        )
    if len({id(value) for value in result.values()}) != len(result):
        raise ValueError(f"Registered CPLEX {label} components must be unique.")
    return result


def _constraint_blocks(
    constraints: Mapping[str, Any], groups: Mapping[str, Sequence[str]]
) -> list[ConstraintBlock]:
    return [
        constraint_block(
            name,
            constraint,
            kind="cplex_constraint",
            groups=groups,
            metadata={"source_name": str(constraint.name or name)},
        )
        for name, constraint in constraints.items()
    ]


def _is_linear_constraint(constraint: Any) -> bool:
    # A docplex QuadraticConstraint also exposes ``iter_net_linear_coefs`` (its
    # linear part) and ``cplex_num_rhs``, so ``is_linear()`` is what distinguishes
    # it from a genuine linear constraint.
    return (
        hasattr(constraint, "iter_net_linear_coefs")
        and hasattr(constraint, "cplex_num_rhs")
        and bool(constraint.is_linear())
    )


# --- Parameters and helpers -------------------------------------------------
def _apply_parameters(model: Any, options: SolveParameters | None) -> None:
    if options is None:
        return
    if options.time_limit is not None:
        model.parameters.timelimit.set(float(options.time_limit))
    if options.relative_mip_gap is not None:
        model.parameters.mip.tolerances.mipgap.set(float(options.relative_mip_gap))


def _safe_float(callable_or_value: Any) -> float | None:
    try:
        value = callable_or_value() if callable(callable_or_value) else callable_or_value
        if value is None:
            return None
        number = float(value)
        return number if np.isfinite(number) else None
    except Exception:
        return None


# --- Imports ----------------------------------------------------------------
def _import_docplex_model():
    try:
        from docplex.mp.model import Model
    except ImportError as exc:
        raise ImportError(
            "CplexProblemHandle requires the optional 'docplex' dependency. "
            "Install it with 'pip install pyoptexplain[cplex]' or install "
            "'docplex' in your environment."
        ) from exc
    return Model
