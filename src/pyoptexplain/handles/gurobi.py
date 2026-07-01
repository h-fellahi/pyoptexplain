"""Problem handle for user-authored native Gurobi models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from pyoptexplain.representations.gurobi_scenario import GurobiScenarioRepresentation
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import (
    QuadraticMatrixRepresentation,
    _validate_curvature,
)
from pyoptexplain.core.solvers import SolveParameters
from pyoptexplain.core.solvers import is_successful_status
from pyoptexplain.solvers.gurobi import (
    _gurobi_version,
    _has_solution,
    _normalized_status,
    _raw_status_name,
)
from pyoptexplain.utils.names import ensure_unique


class UnsupportedGurobiStructureError(ValueError):
    """Raised when a native Gurobi model cannot be verified as a supported model."""


def _import_gurobi():
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise ImportError(
            "GurobiProblemHandle requires the optional 'gurobipy' dependency. "
            "Install it with 'pip install pyoptexplain[gurobi]' or install "
            "'gurobipy' in your environment."
        ) from exc
    return gp


class GurobiProblemHandle:
    """Gateway from an existing ``gurobipy.Model`` to supported representations."""

    def __init__(
        self,
        model: Any,
        *,
        variables: Mapping[str, Any] | None = None,
        constraints: Mapping[str, Any] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        gp = _import_gurobi()
        if not isinstance(model, gp.Model):
            raise TypeError("model must be an already-built gurobipy.Model.")
        _update_model(model, gp, context="GurobiProblemHandle construction")
        self.model = model
        self.variables = _registered_variables(model, variables, gp)
        self.constraints = _registered_constraints(model, constraints, gp)
        self.constraint_groups = normalize_constraint_groups(
            constraint_groups,
            known_names=set(self.constraints),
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
                "gurobi_basic",
                limitations=(
                    "No structural LP/QP claims are made for the native Gurobi model.",
                    "Block ablation solves an independent copied Gurobi model.",
                ),
            ),
            metadata=metadata,
        )

    def linear_representation(self) -> LinearMatrixRepresentation:
        return _inspect_gurobi_lp(self)

    def quadratic_representation(self) -> QuadraticMatrixRepresentation:
        return _inspect_gurobi_qp(self)

    def scenario_representation(
        self,
        *,
        extract_structure: bool = False,
        variables: Sequence[str] | None = None,
        constraints: Sequence[str] | None = None,
    ):
        if extract_structure:
            return structured_scenario_representation(self)
        selected_variables = select_registered(
            self.variables,
            variables,
            label="Gurobi variable",
        )
        selected_constraints = select_registered(
            self.constraints,
            constraints,
            label="Gurobi constraint",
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
    ) -> GurobiScenarioRepresentation:
        return GurobiScenarioRepresentation(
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
                representation_kind="gurobi_scenario",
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

    def _copy_with_removed_constraint(
        self,
        *,
        model: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        constraint_name: str,
        context: str,
    ) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, list[str]]]:
        if constraint_name not in constraints:
            raise KeyError(f"Unknown registered Gurobi constraint {constraint_name!r}.")
        gp = _import_gurobi()
        try:
            _update_model(model, gp, context=context)
            copied_model = model.copy()
            copied_variables = _copy_registrations(model, copied_model, variables, gp)
            copied_constraints = _copy_registrations(model, copied_model, constraints, gp)
            copied_model.remove(
                [component for _, component in _flatten_native(copied_constraints[constraint_name])]
            )
            copied_model.update()
        except gp.GurobiError as exc:
            raise RuntimeError(
                f"Native Gurobi block ablation failed for {constraint_name!r}: {exc}"
            ) from exc
        remaining_constraints = {
            name: value
            for name, value in copied_constraints.items()
            if name != constraint_name
        }
        remaining_groups = {
            group: [name for name in members if name != constraint_name]
            for group, members in constraint_groups.items()
            if any(name != constraint_name for name in members)
        }
        return copied_model, copied_variables, remaining_constraints, remaining_groups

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
        copied_model, copied_variables, remaining_constraints, remaining_groups = (
            self._copy_with_removed_constraint(
                model=model,
                variables=variables,
                constraints=constraints,
                constraint_groups=constraint_groups,
                constraint_name=constraint_name,
                context="Gurobi basic ablation",
            )
        )
        return self._basic_representation_for(
            model=copied_model,
            variables=copied_variables,
            constraints=remaining_constraints,
            constraint_groups=remaining_groups,
            metadata={**dict(metadata), "ablated_constraint": constraint_name},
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
    ) -> GurobiScenarioRepresentation:
        copied_model, copied_variables, remaining_constraints, remaining_groups = (
            self._copy_with_removed_constraint(
                model=model,
                variables=variables,
                constraints=constraints,
                constraint_groups=constraint_groups,
                constraint_name=constraint_name,
                context="Gurobi scenario ablation",
            )
        )
        return self._scenario_representation_for(
            model=copied_model,
            variables=copied_variables,
            constraints=remaining_constraints,
            constraint_groups=remaining_groups,
            metadata={**dict(metadata), "ablated_constraint": constraint_name},
        )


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
    gp = _import_gurobi()
    _update_model(model, gp, context="native Gurobi solve")
    started = perf_counter()
    changed_parameters = _native_parameter_values(options)
    original_parameters: dict[str, Any] = {}
    try:
        for name, value in changed_parameters.items():
            try:
                parameter_info = model.getParamInfo(name)
                if parameter_info is None:
                    raise ValueError(f"unknown Gurobi parameter {name!r}")
                original_parameters[name] = parameter_info[2]
                model.setParam(name, value)
            except (gp.GurobiError, AttributeError, IndexError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Native Gurobi optimization failed to apply parameter "
                    f"{name!r}: {exc}"
                ) from exc
        model.optimize()
    except gp.GurobiError as exc:
        raise RuntimeError(f"Native Gurobi optimization failed: {exc}") from exc
    finally:
        for name, value in original_parameters.items():
            try:
                model.setParam(name, value)
            except gp.GurobiError:
                pass

    raw_status = int(model.Status)
    status = _normalized_status(raw_status, gp)
    has_solution = _has_solution(model)
    variable_values, primal_solution = _native_variable_values(
        model,
        variables,
        has_solution=has_solution,
        gp=gp,
    )
    activity, rhs, slack, duals = _native_constraint_values(
        model,
        constraints,
        has_solution=has_solution,
        gp=gp,
    )
    objective_value = _safe_model_float(model, "ObjVal", gp) if has_solution else None
    is_mip = bool(model.IsMIP)
    if is_mip:
        duals = {}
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
        solver_name="gurobi",
        solve_time=perf_counter() - started,
        best_bound=_safe_model_float(model, "ObjBound", gp) if is_mip else None,
        mip_gap=_safe_model_float(model, "MIPGap", gp) if is_mip and has_solution else None,
        node_count=(
            int(value)
            if is_mip and (value := _safe_model_float(model, "NodeCount", gp)) is not None
            else None
        ),
        raw_result=model,
        message=f"Gurobi status: {_raw_status_name(raw_status, gp)}",
        metadata={
            **dict(metadata),
            "representation_kind": representation_kind,
            "gurobi_version": _gurobi_version(gp),
            "gurobi_status": raw_status,
            "raw_status_name": _raw_status_name(raw_status, gp),
            "variable_names": list(variable_values),
            "constraint_names": list(constraints),
        },
    )


# --- Inspection entry points ------------------------------------------------
def _inspect_gurobi_lp(handle: GurobiProblemHandle) -> LinearMatrixRepresentation:
    gp = _import_gurobi()
    model = handle.model
    _update_model(model, gp, context="Gurobi LP inspection")
    _require_pure_linear_model(model, gp)

    native_variables = list(model.getVars())
    native_rows = list(model.getConstrs())
    variable_names = _exact_component_coverage(
        handle.variables,
        native_variables,
        label="Gurobi variable",
    )
    row_components = _exact_component_coverage(
        handle.constraints,
        native_rows,
        label="Gurobi linear constraint",
    )

    c = np.asarray([float(variable.Obj) for variable in native_variables], dtype=float)
    variable_types = [_linear_variable_type(variable, gp) for variable in native_variables]
    is_mip = any(value != "continuous" for value in variable_types)
    bounds = [
        (
            _finite_bound(variable.LB, lower=True, gp=gp),
            _finite_bound(variable.UB, lower=False, gp=gp),
        )
        for variable in native_variables
    ]
    source_matrix = sparse.csr_matrix(model.getA(), dtype=float)
    inequality_rows: list[Any] = []
    inequality_rhs: list[float] = []
    inequality_names: list[str] = []
    equality_rows: list[Any] = []
    equality_rhs: list[float] = []
    equality_names: list[str] = []
    block_mappings: dict[str, list[RepresentationRef]] = {
        f"constraint:{name}": [] for name in handle.constraints
    }

    for source_index, native_row in enumerate(native_rows):
        block_name, component_name = row_components[source_index]
        source_sense = str(native_row.Sense)
        row = source_matrix.getrow(source_index)
        rhs = float(native_row.RHS)
        metadata = {
            "source_row_index": source_index,
            "source_row_name": str(native_row.ConstrName),
            "source_sense": source_sense,
            "label": component_name,
        }
        if source_sense == "=":
            identifier = len(equality_rows)
            equality_rows.append(row)
            equality_rhs.append(rhs)
            equality_names.append(component_name)
            ref = RepresentationRef("eq_row", identifier, metadata)
        elif source_sense in {"<", ">"}:
            if source_sense == ">":
                row = -row
                rhs = -rhs
            identifier = len(inequality_rows)
            inequality_rows.append(row)
            inequality_rhs.append(rhs)
            inequality_names.append(component_name)
            ref = RepresentationRef("ineq_row", identifier, metadata)
        else:
            raise UnsupportedGurobiStructureError(
                f"Gurobi linear constraint {native_row.ConstrName!r} has unsupported "
                f"sense {source_sense!r}; expected '<', '>', or '='."
            )
        block_mappings[f"constraint:{block_name}"].append(ref)

    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    bound_blocks, bound_mappings = bound_blocks_and_mappings(variable_names, bounds)
    blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    certificate = RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="milp" if is_mip else "lp",
        status="verified",
        source="gurobi_milp_inspection" if is_mip else "gurobi_lp_inspection",
        block_mappings={key: tuple(refs) for key, refs in block_mappings.items()},
        capabilities=(
            "solve_mip" if is_mip else "solve_lp",
            *(() if is_mip else ("lp_duals",)),
            "block_report",
            "block_experiments",
            "scenario_analysis",
            "perturbation_robustness",
            *(("integrality_relaxation",) if is_mip else ()),
        ),
        limitations=(
            "This representation is a snapshot; later native Gurobi model "
            "mutations are not reflected.",
        ),
        metadata={
            "gurobi_version": _gurobi_version(gp),
            "source_model_name": str(model.ModelName),
            "source_variable_count": len(native_variables),
            "source_row_count": len(native_rows),
            "inspection_mode": "public_model_matrix",
        },
    )
    sense = "max" if int(model.ModelSense) == -1 else "min"
    return LinearMatrixRepresentation(
        sense=sense,
        c=c,
        variable_types=variable_types,
        A_ub=_stack_rows_or_none(inequality_rows, len(native_variables)),
        b_ub=_vector_or_none(inequality_rhs),
        A_eq=_stack_rows_or_none(equality_rows, len(native_variables)),
        b_eq=_vector_or_none(equality_rhs),
        bounds=bounds,
        variable_names=variable_names,
        inequality_names=inequality_names,
        equality_names=equality_names,
        constraint_groups=handle.constraint_groups,
        constraint_blocks=blocks,
        certificate=certificate,
        objective_constant=float(model.ObjCon),
        metadata={
            **handle.metadata,
            "source": "gurobi",
            "source_model_name": str(model.ModelName),
        },
        block_observation_provider=_gurobi_block_observation_provider(handle),
    )


def _inspect_gurobi_qp(handle: GurobiProblemHandle) -> QuadraticMatrixRepresentation:
    gp = _import_gurobi()
    model = handle.model
    _update_model(model, gp, context="Gurobi QP inspection")
    _require_pure_quadratic_model(model, gp)

    native_variables = list(model.getVars())
    native_rows = list(model.getConstrs())
    variable_names = _exact_component_coverage(
        handle.variables,
        native_variables,
        label="Gurobi variable",
    )
    row_components = _exact_component_coverage(
        handle.constraints,
        native_rows,
        label="Gurobi linear constraint",
    )
    c = np.asarray([float(variable.Obj) for variable in native_variables], dtype=float)
    Q = _canonical_gurobi_q(model.getObjective(), native_variables, gp)
    variable_types = [_linear_variable_type(variable, gp) for variable in native_variables]
    is_miqp = any(value != "continuous" for value in variable_types)
    bounds = [
        (
            _finite_bound(variable.LB, lower=True, gp=gp),
            _finite_bound(variable.UB, lower=False, gp=gp),
        )
        for variable in native_variables
    ]
    (
        A_ub,
        b_ub,
        inequality_names,
        A_eq,
        b_eq,
        equality_names,
        block_mappings,
    ) = _inspected_linear_rows(model, native_rows, row_components)
    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    bound_blocks, bound_mappings = bound_blocks_and_mappings(variable_names, bounds)
    blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    certificate = RepresentationCertificate(
        representation_kind="quadratic_matrix",
        problem_class="miqp" if is_miqp else "qp",
        status="verified",
        source="gurobi_miqp_inspection" if is_miqp else "gurobi_qp_inspection",
        block_mappings={key: tuple(refs) for key, refs in block_mappings.items()},
        capabilities=(
            "solve_miqp" if is_miqp else "solve_qp",
            *(() if is_miqp else ("qp_duals",)),
            "block_report",
            "block_experiments",
            "scenario_analysis",
            "perturbation_robustness",
            *(("integrality_relaxation",) if is_miqp else ()),
        ),
        limitations=(
            "This representation is a snapshot; later native Gurobi model "
            "mutations are not reflected.",
            "Classical LP sensitivity and local stability diagnostics are "
            "unavailable for quadratic matrix representations.",
            *(
                (
                    "Quadratic-program duals are available only through an "
                    "explicit QP relaxation.",
                )
                if is_miqp
                else ()
            ),
        ),
        metadata={
            "gurobi_version": _gurobi_version(gp),
            "source_model_name": str(model.ModelName),
            "source_variable_count": len(native_variables),
            "source_row_count": len(native_rows),
            "inspection_mode": "public_quadratic_expression_and_model_matrix",
        },
    )
    sense = "max" if int(model.ModelSense) == -1 else "min"
    try:
        _validate_curvature(Q, sense=sense)
    except ValueError as exc:
        raise UnsupportedGurobiStructureError(
            f"Gurobi QP inspection rejected the objective curvature: {exc}"
        ) from exc
    return QuadraticMatrixRepresentation(
        sense=sense,
        Q=Q,
        c=c,
        variable_types=variable_types,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        variable_names=variable_names,
        inequality_names=inequality_names,
        equality_names=equality_names,
        constraint_groups=handle.constraint_groups,
        constraint_blocks=blocks,
        certificate=certificate,
        objective_constant=float(model.ObjCon),
        metadata={
            **handle.metadata,
            "source": "gurobi",
            "source_model_name": str(model.ModelName),
        },
        block_observation_provider=_gurobi_block_observation_provider(handle),
    )


# --- Model structure validation and extraction ------------------------------
def _inspected_linear_rows(
    model: Any,
    native_rows: Sequence[Any],
    row_components: Sequence[tuple[str, str]],
):
    source_matrix = sparse.csr_matrix(model.getA(), dtype=float)
    inequality_rows: list[Any] = []
    inequality_rhs: list[float] = []
    inequality_names: list[str] = []
    equality_rows: list[Any] = []
    equality_rhs: list[float] = []
    equality_names: list[str] = []
    block_mappings: dict[str, list[RepresentationRef]] = {
        f"constraint:{name}": [] for name, _ in row_components
    }
    for source_index, native_row in enumerate(native_rows):
        block_name, component_name = row_components[source_index]
        source_sense = str(native_row.Sense)
        row = source_matrix.getrow(source_index)
        rhs = float(native_row.RHS)
        metadata = {
            "source_row_index": source_index,
            "source_row_name": str(native_row.ConstrName),
            "source_sense": source_sense,
            "label": component_name,
        }
        if source_sense == "=":
            identifier = len(equality_rows)
            equality_rows.append(row)
            equality_rhs.append(rhs)
            equality_names.append(component_name)
            ref = RepresentationRef("eq_row", identifier, metadata)
        elif source_sense in {"<", ">"}:
            if source_sense == ">":
                row = -row
                rhs = -rhs
            identifier = len(inequality_rows)
            inequality_rows.append(row)
            inequality_rhs.append(rhs)
            inequality_names.append(component_name)
            ref = RepresentationRef("ineq_row", identifier, metadata)
        else:
            raise UnsupportedGurobiStructureError(
                f"Gurobi linear constraint {native_row.ConstrName!r} has unsupported "
                f"sense {source_sense!r}; expected '<', '>', or '='."
            )
        block_mappings[f"constraint:{block_name}"].append(ref)
    return (
        _stack_rows_or_none(inequality_rows, len(model.getVars())),
        _vector_or_none(inequality_rhs),
        inequality_names,
        _stack_rows_or_none(equality_rows, len(model.getVars())),
        _vector_or_none(equality_rhs),
        equality_names,
        block_mappings,
    )


def _canonical_gurobi_q(objective: Any, variables: Sequence[Any], gp: Any):
    if not isinstance(objective, gp.QuadExpr):
        raise UnsupportedGurobiStructureError(
            "Gurobi QP inspection could not read a quadratic objective expression."
        )
    indexes = {int(variable.index): position for position, variable in enumerate(variables)}
    Q = sparse.dok_matrix((len(variables), len(variables)), dtype=float)
    for term_index in range(objective.size()):
        first = indexes[int(objective.getVar1(term_index).index)]
        second = indexes[int(objective.getVar2(term_index).index)]
        coefficient = float(objective.getCoeff(term_index))
        if first == second:
            Q[first, second] = float(Q[first, second]) + 2.0 * coefficient
        else:
            Q[first, second] = float(Q[first, second]) + coefficient
            Q[second, first] = float(Q[second, first]) + coefficient
    return Q.tocsr()


def _require_pure_linear_model(model: Any, gp: Any) -> None:
    unsupported_counts = {
        "quadratic objective terms": int(model.NumQNZs),
        "quadratic constraints": int(model.NumQConstrs),
        "general constraints": int(model.NumGenConstrs),
        "SOS constraints": int(model.NumSOS),
        "PWL objective variables": int(model.NumPWLObjVars),
    }
    present = [f"{label} ({count})" for label, count in unsupported_counts.items() if count]
    if int(model.NumObj) != 1:
        present.append(f"multiple objectives ({int(model.NumObj)})")
    unsupported_variables = [
        str(variable.VarName)
        for variable in model.getVars()
        if str(variable.VType)
        not in {str(gp.GRB.CONTINUOUS), str(gp.GRB.INTEGER), str(gp.GRB.BINARY)}
    ]
    if unsupported_variables:
        present.append(
            f"unsupported variable domains ({', '.join(unsupported_variables)})"
        )
    if present:
        raise UnsupportedGurobiStructureError(
            "Gurobi linear inspection requires one linear "
            f"objective and only linear constraints; found {', '.join(present)}."
        )
    if int(model.ModelSense) not in {-1, 1}:
        raise UnsupportedGurobiStructureError(
            "Gurobi linear inspection requires a supported min/max objective sense."
        )


def _linear_variable_type(variable: Any, gp: Any) -> str:
    return {
        str(gp.GRB.CONTINUOUS): "continuous",
        str(gp.GRB.INTEGER): "integer",
        str(gp.GRB.BINARY): "binary",
    }[str(variable.VType)]


def _require_pure_quadratic_model(model: Any, gp: Any) -> None:
    unsupported_counts = {
        "quadratic constraints": int(model.NumQConstrs),
        "general constraints": int(model.NumGenConstrs),
        "SOS constraints": int(model.NumSOS),
        "PWL objective variables": int(model.NumPWLObjVars),
    }
    present = [f"{label} ({count})" for label, count in unsupported_counts.items() if count]
    if int(model.NumQNZs) == 0:
        present.append("no quadratic objective terms")
    if int(model.NumObj) != 1:
        present.append(f"multiple objectives ({int(model.NumObj)})")
    unsupported_variables = [
        str(variable.VarName)
        for variable in model.getVars()
        if str(variable.VType)
        not in {str(gp.GRB.CONTINUOUS), str(gp.GRB.INTEGER), str(gp.GRB.BINARY)}
    ]
    if unsupported_variables:
        present.append(
            f"unsupported variable domains ({', '.join(unsupported_variables)})"
        )
    if present:
        raise UnsupportedGurobiStructureError(
            "Gurobi quadratic inspection requires one quadratic "
            f"objective and only linear constraints; found {', '.join(present)}."
        )
    if int(model.ModelSense) not in {-1, 1}:
        raise UnsupportedGurobiStructureError(
            "Gurobi QP inspection requires a supported min/max objective sense."
        )


# --- Native object registration and identity --------------------------------
def _update_model(model: Any, gp: Any, *, context: str) -> None:
    try:
        model.update()
    except gp.GurobiError as exc:
        raise RuntimeError(f"{context} failed while updating the native model: {exc}") from exc


def _registered_variables(model: Any, registrations: Mapping[str, Any] | None, gp: Any) -> dict[str, Any]:
    if registrations is None:
        return _fallback_registration(model.getVars(), prefix="var")
    result = {str(name): value for name, value in registrations.items()}
    ensure_unique(list(result), label="registered Gurobi variable names")
    for name, value in result.items():
        components = _flatten_native(value)
        if not components or any(not isinstance(component, gp.Var) for _, component in components):
            raise TypeError(
                f"Registered Gurobi variable {name!r} must be a Var or MVar."
            )
        _require_components_from_model(
            components,
            list(model.getVars()),
            label=f"registered Gurobi variable {name!r}",
        )
    _reject_duplicate_registered_components(result, label="Gurobi variable")
    return result


def _registered_constraints(model: Any, registrations: Mapping[str, Any] | None, gp: Any) -> dict[str, Any]:
    if registrations is None:
        native_objects = [
            *model.getConstrs(),
            *model.getQConstrs(),
            *model.getGenConstrs(),
            *model.getSOSs(),
        ]
        return _fallback_registration(native_objects, prefix="constraint")
    result = {str(name): value for name, value in registrations.items()}
    ensure_unique(list(result), label="registered Gurobi constraint names")
    allowed_types = tuple(
        value
        for value in (
            getattr(gp, "Constr", None),
            getattr(gp, "MConstr", None),
            getattr(gp, "QConstr", None),
            getattr(gp, "GenConstr", None),
            getattr(gp, "SOS", None),
        )
        if value is not None
    )
    native_objects = [
        *model.getConstrs(),
        *model.getQConstrs(),
        *model.getGenConstrs(),
        *model.getSOSs(),
    ]
    for name, value in result.items():
        if not isinstance(value, allowed_types):
            raise TypeError(
                f"Registered Gurobi constraint {name!r} must be a Constr, MConstr, "
                "QConstr, GenConstr, or SOS."
            )
        _require_components_from_model(
            _flatten_native(value),
            native_objects,
            label=f"registered Gurobi constraint {name!r}",
        )
    _reject_duplicate_registered_components(result, label="Gurobi constraint")
    return result


def _copy_registrations(
    source_model: Any,
    copied_model: Any,
    registrations: Mapping[str, Any],
    gp: Any,
) -> dict[str, Any]:
    return {
        name: _copy_registered_object(source_model, copied_model, value, gp)
        for name, value in registrations.items()
    }


def _copy_registered_object(source_model: Any, copied_model: Any, value: Any, gp: Any) -> Any:
    is_mvar = isinstance(value, gp.MVar)
    is_mconstr = isinstance(value, gp.MConstr)
    try:
        nested = value.tolist()
    except (AttributeError, TypeError):
        nested = value

    def replace(component: Any) -> Any:
        if isinstance(component, (list, tuple)):
            return [replace(item) for item in component]
        source_objects, copied_objects = _native_object_collections(
            source_model,
            copied_model,
            component,
            gp,
        )
        matches = [
            index
            for index, source_object in enumerate(source_objects)
            if _same_native(component, source_object)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Could not reconstruct a registered Gurobi object in the copied model."
            )
        return copied_objects[matches[0]]

    copied = replace(nested)
    if is_mvar:
        return gp.MVar.fromlist(copied)
    if is_mconstr:
        return gp.MConstr.fromlist(copied)
    return copied


def _native_object_collections(
    source_model: Any,
    copied_model: Any,
    component: Any,
    gp: Any,
) -> tuple[list[Any], list[Any]]:
    if isinstance(component, gp.Var):
        return list(source_model.getVars()), list(copied_model.getVars())
    if isinstance(component, gp.Constr):
        return list(source_model.getConstrs()), list(copied_model.getConstrs())
    if isinstance(component, gp.QConstr):
        return list(source_model.getQConstrs()), list(copied_model.getQConstrs())
    if isinstance(component, gp.GenConstr):
        return list(source_model.getGenConstrs()), list(copied_model.getGenConstrs())
    if isinstance(component, gp.SOS):
        return list(source_model.getSOSs()), list(copied_model.getSOSs())
    raise RuntimeError(
        f"Cannot reconstruct unsupported registered Gurobi object type "
        f"{type(component).__name__!r}."
    )


def _fallback_registration(objects: Sequence[Any], *, prefix: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for index, native_object in enumerate(objects):
        candidate = _native_name(native_object) or f"{prefix}_{index}"
        name = candidate if candidate not in result else f"{prefix}_{index}"
        result[name] = native_object
    return result


def _native_name(value: Any) -> str | None:
    for attribute in ("VarName", "ConstrName", "QCName", "GenConstrName"):
        try:
            name = str(getattr(value, attribute))
        except (AttributeError, TypeError, ValueError):
            continue
        if name:
            return name
    return None


def _flatten_native(value: Any) -> list[tuple[tuple[int, ...], Any]]:
    try:
        value = value.tolist()
    except (AttributeError, TypeError):
        pass
    flattened: list[tuple[tuple[int, ...], Any]] = []

    def visit(item: Any, index: tuple[int, ...]) -> None:
        if isinstance(item, (list, tuple)):
            for position, component in enumerate(item):
                visit(component, (*index, position))
        else:
            flattened.append((index, item))

    visit(value, ())
    return flattened


def _component_name(name: str, index: tuple[int, ...], *, count: int) -> str:
    if count == 1 and not index:
        return name
    suffix = ",".join(str(value) for value in index) if index else "0"
    return f"{name}[{suffix}]"


def _same_native(left: Any, right: Any) -> bool:
    if left is right:
        return True
    try:
        return bool(left.sameAs(right))
    except (AttributeError, TypeError, ValueError):
        return False


def _require_components_from_model(components: Sequence[tuple[tuple[int, ...], Any]], native: Sequence[Any], *, label: str) -> None:
    for _, component in components:
        if not any(_same_native(component, candidate) for candidate in native):
            raise ValueError(f"{label} contains an object from another Gurobi model.")


def _reject_duplicate_registered_components(registrations: Mapping[str, Any], *, label: str) -> None:
    seen: list[tuple[str, Any]] = []
    for name, value in registrations.items():
        for _, component in _flatten_native(value):
            for previous_name, previous in seen:
                if _same_native(component, previous):
                    raise ValueError(
                        f"{label} component is registered by both {previous_name!r} "
                        f"and {name!r}."
                    )
            seen.append((name, component))


def _exact_component_coverage(registrations: Mapping[str, Any], native: Sequence[Any], *, label: str) -> Any:
    by_native_index: dict[int, Any] = {}
    for name, value in registrations.items():
        components = _flatten_native(value)
        for component_index, component in components:
            matches = [
                index for index, candidate in enumerate(native) if _same_native(component, candidate)
            ]
            if len(matches) != 1:
                raise UnsupportedGurobiStructureError(
                    f"{label} registration {name!r} does not identify exactly one "
                    "object in the source model."
                )
            native_index = matches[0]
            if native_index in by_native_index:
                previous = by_native_index[native_index]
                raise UnsupportedGurobiStructureError(
                    f"{label} at native index {native_index} is covered by both "
                    f"{previous[0]!r} and {name!r}."
                )
            by_native_index[native_index] = (
                name,
                _component_name(name, component_index, count=len(components)),
            )
    missing = [index for index in range(len(native)) if index not in by_native_index]
    if missing:
        raise UnsupportedGurobiStructureError(
            f"Verified Gurobi LP inspection requires complete {label.lower()} "
            f"registration; missing native indices {missing}."
        )
    if label == "Gurobi variable":
        return [by_native_index[index][1] for index in range(len(native))]
    return [by_native_index[index] for index in range(len(native))]


# --- Constraint blocks ------------------------------------------------------
def _constraint_blocks(constraints: Mapping[str, Any], groups: Mapping[str, Sequence[str]]) -> list[ConstraintBlock]:
    return [
        constraint_block(
            name,
            value,
            kind=_constraint_kind(value),
            groups=groups,
            metadata={"component_count": len(_flatten_native(value))},
        )
        for name, value in constraints.items()
    ]


def _constraint_kind(value: Any) -> str:
    class_name = type(value).__name__.lower()
    if "genconstr" in class_name:
        return "gurobi_general_constraint"
    if "qconstr" in class_name:
        return "gurobi_quadratic_constraint"
    if class_name == "sos":
        return "gurobi_sos_constraint"
    return "gurobi_linear_constraint"


# --- Native result extraction and observation -------------------------------
def _native_parameter_values(options: SolveParameters | None) -> dict[str, Any]:
    if options is None:
        return {}
    values = {str(name): value for name, value in options.extra_options.items()}
    if options.time_limit is not None:
        values["TimeLimit"] = options.time_limit
    if options.presolve is not None:
        values["Presolve"] = int(options.presolve)
    if options.feasibility_tolerance is not None:
        values["FeasibilityTol"] = options.feasibility_tolerance
    if options.optimality_tolerance is not None:
        values["OptimalityTol"] = options.optimality_tolerance
    return values


def _native_variable_values(model: Any, registrations: Mapping[str, Any], *, has_solution: bool, gp: Any) -> tuple[dict[str, float], np.ndarray | None]:
    if not has_solution:
        return {}, None
    values: dict[str, float] = {}
    for name, value in registrations.items():
        components = _flatten_native(value)
        for index, component in components:
            component_value = _safe_object_float(component, "X", gp)
            if component_value is not None:
                values[_component_name(name, index, count=len(components))] = component_value
    primal = np.asarray(
        [_safe_object_float(variable, "X", gp) for variable in model.getVars()],
        dtype=float,
    )
    return values, primal


def _native_constraint_values(model: Any, registrations: Mapping[str, Any], *, has_solution: bool, gp: Any) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    if not has_solution:
        return {}, {}, {}, {}
    # Resolve each registered linear constraint to its model row index once, using
    # the native row index that Gurobi exposes, rather than rescanning every row
    # per component (which was quadratic in the number of constraints and dominated
    # batch scenario solves). Row activities are then read for all rows at once as a
    # single sparse matrix-vector product, and the per-constraint right-hand sides
    # and duals are read in one batched attribute fetch each.
    names: list[str] = []
    components: list[Any] = []
    indices: list[int] = []
    for name, value in registrations.items():
        flattened = _flatten_native(value)
        for index, component in flattened:
            row_index = _native_linear_row_index(component, gp)
            if row_index is None:
                continue
            names.append(_component_name(name, index, count=len(flattened)))
            components.append(component)
            indices.append(row_index)
    if not components:
        return {}, {}, {}, {}
    source = sparse.csr_matrix(model.getA(), dtype=float)
    primal = np.asarray(model.getAttr("X", model.getVars()), dtype=float)
    row_activity = np.asarray(source @ primal).reshape(-1)
    rhs_values = model.getAttr("RHS", components)
    sense_values = model.getAttr("Sense", components)
    try:
        dual_values = model.getAttr("Pi", components)
    except gp.GurobiError:
        dual_values = [None] * len(components)
    activity: dict[str, float] = {}
    rhs: dict[str, float] = {}
    slack: dict[str, float] = {}
    duals: dict[str, float] = {}
    for component_name, row_index, rhs_value, sense, dual in zip(
        names, indices, rhs_values, sense_values, dual_values
    ):
        component_activity = float(row_activity[row_index])
        component_rhs = float(rhs_value)
        activity[component_name] = component_activity
        rhs[component_name] = component_rhs
        if sense == "<":
            slack[component_name] = component_rhs - component_activity
        elif sense == ">":
            slack[component_name] = component_activity - component_rhs
        elif sense == "=":
            slack[component_name] = abs(component_activity - component_rhs)
        if dual is not None:
            duals[component_name] = float(dual)
    return activity, rhs, slack, duals


def _native_linear_row_index(component: Any, gp: Any) -> int | None:
    """Row index of a native linear constraint, or None if it is not one.

    Quadratic and general constraints index into separate spaces and have no row in
    the linear constraint matrix, so they are skipped, preserving the previous
    behavior of reporting only linear-constraint components.
    """
    if not isinstance(component, gp.Constr):
        return None
    try:
        index = int(component.index)
    except (AttributeError, TypeError, ValueError):
        return None
    return index if index >= 0 else None


def _gurobi_block_observation_provider(handle: GurobiProblemHandle):
    gp = _import_gurobi()
    model = handle.model
    _update_model(model, gp, context="Gurobi block-observation snapshot")
    native_rows = list(model.getConstrs())
    source_matrix = sparse.csr_matrix(model.getA(), dtype=float)
    observations = {}
    for name, value in handle.constraints.items():
        components = _flatten_native(value)
        if len(components) != 1:
            continue
        _, component = components[0]
        matches = [
            index
            for index, native_row in enumerate(native_rows)
            if _same_native(component, native_row)
        ]
        if len(matches) != 1:
            continue
        row_index = matches[0]
        observations[str(name)] = (
            source_matrix.getrow(row_index),
            str(native_rows[row_index].Sense),
            float(native_rows[row_index].RHS),
        )

    def observe(result: SolveResult):
        if result.primal_solution is None:
            return {}, {}, {}
        activity, rhs, slack = {}, {}, {}
        for name, (row, sense, row_rhs) in observations.items():
            row_activity = float(np.asarray(row @ result.primal_solution).reshape(-1)[0])
            activity[name] = row_activity
            rhs[name] = row_rhs
            if sense == "<":
                slack[name] = row_rhs - row_activity
            elif sense == ">":
                slack[name] = row_activity - row_rhs
            elif sense == "=":
                slack[name] = abs(row_activity - row_rhs)
        return activity, rhs, slack

    return observe


# --- Low-level value and matrix utilities -----------------------------------
def _safe_object_float(value: Any, attribute: str, gp: Any) -> float | None:
    try:
        return float(getattr(value, attribute))
    except (gp.GurobiError, AttributeError, TypeError, ValueError):
        return None


def _safe_model_float(model: Any, attribute: str, gp: Any) -> float | None:
    try:
        return float(model.getAttr(attribute))
    except (gp.GurobiError, AttributeError, TypeError, ValueError):
        return None


def _finite_bound(value: Any, *, lower: bool, gp: Any) -> float | None:
    numeric = float(value)
    if lower and numeric <= -float(gp.GRB.INFINITY):
        return None
    if not lower and numeric >= float(gp.GRB.INFINITY):
        return None
    return numeric


def _stack_rows_or_none(rows: Sequence[Any], n_variables: int) -> sparse.csr_matrix | None:
    if not rows:
        return None
    matrix = sparse.vstack(rows, format="csr")
    if matrix.shape != (len(rows), n_variables):
        raise ValueError("Extracted Gurobi row matrix has inconsistent dimensions.")
    return matrix


def _vector_or_none(values: Sequence[float]) -> np.ndarray | None:
    return np.asarray(values, dtype=float) if values else None
