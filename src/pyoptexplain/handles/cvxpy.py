"""Problem handle for user-authored CVXPY problems."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from pyoptexplain.representations._cvxpy_common import (
    _flatten_named_values,
    _import_cvxpy,
    _normalize_status,
    _primal_solution,
    _solve_time,
    _solver_name,
    _solver_used,
)
from pyoptexplain.representations.basic import BasicProblemRepresentation
from pyoptexplain.representations.cvxpy_scenario import CvxpyScenarioRepresentation
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.core.solvers import SolveParameters
from pyoptexplain.utils.matrices import (
    _Matrix,
    _matrix_row,
    _matrix_row_matches,
    _remove_matrix_rows,
)

_EXERCISED_CVXPY_VERSION_FAMILY = "1.7.x"


class UnsupportedCvxpyStructureError(ValueError):
    """Raised when automatic CVXPY inspection cannot verify an LP representation."""


class CvxpyProblemHandle:
    """Gateway from a user-authored CVXPY problem to supported representations."""

    def __init__(
        self,
        problem,
        *,
        variables: Mapping[str, Any] | None = None,
        constraints: Mapping[str, Any] | None = None,
        parameters: Mapping[str, Any] | None = None,
        constraint_groups: Mapping[str, Sequence[str]] | None = None,
        solver: str | None = None,
        solver_options: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        cp = _import_cvxpy()
        if not isinstance(problem, cp.Problem):
            raise TypeError("problem must be an already-built cvxpy.Problem.")
        self.problem = problem
        self.variables = (
            dict(variables)
            if variables is not None
            else _fallback_mapping("var", problem.variables())
        )
        self.constraints = (
            dict(constraints)
            if constraints is not None
            else _fallback_mapping("constr", problem.constraints)
        )
        self.parameters = (
            dict(parameters)
            if parameters is not None
            else _fallback_mapping("param", problem.parameters())
        )
        self.constraint_groups = normalize_constraint_groups(
            constraint_groups,
            known_names=set(self.constraints),
        )
        self.solver = solver
        self.solver_options = dict(solver_options or {})
        self.metadata = dict(metadata or {})

    @property
    def constraint_blocks(self) -> list[ConstraintBlock]:
        return _constraint_blocks(self.constraints, self.constraint_groups)

    def basic_representation(self) -> BasicProblemRepresentation:
        return self._basic_representation_for(
            problem=self.problem,
            constraints=self.constraints,
            constraint_groups=self.constraint_groups,
            certificate=basic_certificate(
                "cvxpy_basic",
                limitations=("No structural LP/QP/conic claims.",),
            ),
            metadata=self.metadata,
        )

    def linear_representation(self) -> LinearMatrixRepresentation:
        return _inspect_cvxpy_lp(self)

    def quadratic_representation(self) -> QuadraticMatrixRepresentation:
        return _inspect_cvxpy_qp(self)

    def scenario_representation(
        self,
        *,
        extract_structure: bool = False,
        parameters: Sequence[str] | None = None,
        variables: Sequence[str] | None = None,
        constraints: Sequence[str] | None = None,
        auto_select_solver: bool = False,
    ):
        if extract_structure:
            return structured_scenario_representation(self)
        selected_parameters = select_registered(
            self.parameters,
            parameters,
            label="CVXPY parameter",
        )
        selected_variables = select_registered(
            self.variables,
            variables,
            label="CVXPY variable",
        )
        selected_constraints = select_registered(
            self.constraints,
            constraints,
            label="CVXPY constraint",
        )
        selected_groups = {
            group: [name for name in members if name in selected_constraints]
            for group, members in self.constraint_groups.items()
            if any(name in selected_constraints for name in members)
        }
        return self._scenario_representation_for(
            problem=self.problem,
            variables=selected_variables,
            constraints=selected_constraints,
            parameters=selected_parameters,
            constraint_groups=selected_groups,
            auto_select_solver=auto_select_solver,
        )

    def _scenario_representation_for(
        self,
        *,
        problem: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        parameters: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        auto_select_solver: bool,
    ) -> CvxpyScenarioRepresentation:
        return CvxpyScenarioRepresentation(
            problem=problem,
            variables=variables,
            constraints=constraints,
            parameters=parameters,
            constraint_groups=constraint_groups,
            solver=self.solver,
            auto_select_solver=auto_select_solver,
            solver_options=self.solver_options,
            metadata=self.metadata,
            ablation_callback=lambda constraint_name: self._ablate_scenario_problem(
                problem=problem,
                variables=variables,
                constraints=constraints,
                parameters=parameters,
                constraint_groups=constraint_groups,
                auto_select_solver=auto_select_solver,
                constraint_name=constraint_name,
            ),
        )

    def _ablate_scenario_problem(
        self,
        *,
        problem: Any,
        variables: Mapping[str, Any],
        constraints: Mapping[str, Any],
        parameters: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        auto_select_solver: bool,
        constraint_name: str,
    ) -> CvxpyScenarioRepresentation:
        if constraint_name not in constraints:
            raise KeyError(f"Unknown registered CVXPY constraint {constraint_name!r}.")
        cp = _import_cvxpy()
        removed = constraints[constraint_name]
        # Rebuild the problem without the removed block; every other constraint
        # (registered or not) and the shared variables/parameters are kept by
        # identity, so a re-solve reinspects canonicalization without the block.
        rebuilt = cp.Problem(
            problem.objective,
            [constraint for constraint in problem.constraints if constraint is not removed],
        )
        remaining_constraints = {
            name: constraint
            for name, constraint in constraints.items()
            if name != constraint_name
        }
        remaining_groups = {
            group: [name for name in members if name != constraint_name]
            for group, members in constraint_groups.items()
            if any(name != constraint_name for name in members)
        }
        return self._scenario_representation_for(
            problem=rebuilt,
            variables=variables,
            constraints=remaining_constraints,
            parameters=parameters,
            constraint_groups=remaining_groups,
            auto_select_solver=auto_select_solver,
        )

    def solve(self, *args: Any, **kwargs: Any) -> SolveResult:
        return self.basic_representation().solve(*args, **kwargs)

    def _basic_representation_for(
        self,
        *,
        problem: Any,
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        certificate: RepresentationCertificate,
        metadata: Mapping[str, Any],
    ) -> BasicProblemRepresentation:
        registered_constraints = dict(constraints)
        groups = {name: list(members) for name, members in constraint_groups.items()}
        metadata = dict(metadata)
        return BasicProblemRepresentation(
            native_object=problem,
            solve_callback=lambda options=None: self._solve_basic_problem(
                problem,
                registered_constraints,
                metadata=metadata,
                options=options,
            ),
            ablation_callback=lambda constraint_name: self._ablate_basic_problem(
                problem=problem,
                constraints=registered_constraints,
                constraint_groups=groups,
                certificate=certificate,
                metadata=metadata,
                constraint_name=constraint_name,
            ),
            constraint_blocks=_constraint_blocks(registered_constraints, groups),
            constraint_groups=groups,
            certificate=certificate,
            metadata=metadata,
        )

    def _ablate_basic_problem(
        self,
        *,
        problem: Any,
        constraints: Mapping[str, Any],
        constraint_groups: Mapping[str, Sequence[str]],
        certificate: RepresentationCertificate,
        metadata: Mapping[str, Any],
        constraint_name: str,
    ) -> BasicProblemRepresentation:
        if constraint_name not in constraints:
            raise KeyError(f"Unknown registered CVXPY constraint {constraint_name!r}.")
        cp = _import_cvxpy()
        remaining = {
            name: constraint
            for name, constraint in constraints.items()
            if name != constraint_name
        }
        remaining_groups = {
            group: [name for name in members if name != constraint_name]
            for group, members in constraint_groups.items()
        }
        return self._basic_representation_for(
            problem=cp.Problem(problem.objective, list(remaining.values())),
            constraints=remaining,
            constraint_groups=remaining_groups,
            certificate=certificate,
            metadata={**dict(metadata), "ablated_constraint": constraint_name},
        )

    def _solve_basic_problem(
        self,
        problem: Any,
        constraints: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any],
        options: SolveParameters | None = None,
    ) -> SolveResult:
        solve_options = dict(self.solver_options)
        if options is not None:
            solve_options.update(dict(options.extra_options))
        if self.solver is not None and "solver" not in solve_options:
            solve_options["solver"] = self.solver
        cp = _import_cvxpy()
        try:
            problem.solve(**solve_options)
        except cp.error.SolverError as exc:
            return _basic_solver_error(
                exc,
                problem=problem,
                requested_solver=self.solver,
                metadata=metadata,
            )
        cvxpy_status = str(problem.status)
        status, success = _normalize_status(cvxpy_status)
        activity, rhs, slack = _constraint_observations(constraints)
        solver_used = _solver_used(problem, self.solver)
        return SolveResult(
            status=status,
            success=success,
            objective_value=_numeric_scalar(problem.value),
            primal_solution=_primal_solution(self.variables),
            variable_values=_flatten_named_values(
                self.variables,
                value_attr="value",
                skip_missing=True,
            ),
            constraint_activity=activity,
            constraint_rhs=rhs,
            constraint_slack=slack,
            constraint_duals=_constraint_duals(constraints),
            lower_bound_duals={},
            upper_bound_duals={},
            solver_name=_solver_name(solver_used),
            solve_time=_solve_time(problem),
            raw_result=problem,
            message=f"CVXPY status: {cvxpy_status}",
            metadata={
                **dict(metadata),
                "representation_kind": "basic_representation",
                "solver": solver_used,
                "cvxpy_status": cvxpy_status,
                "variable_names": list(self.variables),
                "constraint_names": list(constraints),
            },
        )


# --- Inspection result containers -------------------------------------------
@dataclass(frozen=True)
class _CanonicalConstraintRows:
    constraint_id: int
    refs: tuple[RepresentationRef, ...]


@dataclass(frozen=True)
class _InspectedCvxpyLp:
    sense: str
    c: np.ndarray
    variable_types: list[str]
    A_ub: _Matrix | None
    b_ub: np.ndarray | None
    A_eq: _Matrix | None
    b_eq: np.ndarray | None
    bounds: list[tuple[float | None, float | None]]
    variable_names: list[str]
    inequality_names: list[str]
    equality_names: list[str]
    constraint_blocks: list[ConstraintBlock]
    block_mappings: dict[str, tuple[RepresentationRef, ...]]
    objective_constant: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _InspectedCvxpyQp:
    sense: str
    Q: _Matrix
    c: np.ndarray
    variable_types: list[str]
    A_ub: _Matrix | None
    b_ub: np.ndarray | None
    A_eq: _Matrix | None
    b_eq: np.ndarray | None
    bounds: list[tuple[float | None, float | None]]
    variable_names: list[str]
    inequality_names: list[str]
    equality_names: list[str]
    constraint_blocks: list[ConstraintBlock]
    block_mappings: dict[str, tuple[RepresentationRef, ...]]
    internal_mappings: dict[str, tuple[RepresentationRef, ...]]
    objective_constant: float
    metadata: dict[str, Any]


# --- Inspection entry points ------------------------------------------------
def _inspect_cvxpy_lp(handle: CvxpyProblemHandle) -> LinearMatrixRepresentation:
    _validate_problem_registration(handle)
    _validate_parameters_assigned(handle.problem)
    _validate_affine_scalar_objective(handle.problem)
    _validate_variable_shapes_and_attributes(handle.variables, allow_integrality=True)
    cp = _import_cvxpy()
    try:
        raw_data, chain, inverse_data = handle.problem.get_problem_data(solver="SCIPY")
    except (cp.error.DCPError, cp.error.SolverError, ValueError) as exc:
        raise UnsupportedCvxpyStructureError(
            "CVXPY SCIPY-target inspection failed; only pure linear "
            "models with supported reduction provenance are automatic."
        ) from exc
    _validate_scipy_lp_data(raw_data, allow_integrality=True)
    inspected = _build_inspected_lp(handle, raw_data, chain, inverse_data)
    is_mip = any(value != "continuous" for value in inspected.variable_types)
    certificate = RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="milp" if is_mip else "lp",
        status="verified",
        source="cvxpy_milp_inspection" if is_mip else "cvxpy_lp_inspection",
        block_mappings=inspected.block_mappings,
        capabilities=(
            "solve_mip" if is_mip else "solve_lp",
            *(() if is_mip else ("lp_duals",)),
            "block_report",
            "block_experiments",
            "scenario_analysis",
            "perturbation_robustness",
            *(("integrality_relaxation",) if is_mip else ()),
        ),
        warnings=_cvxpy_inspection_warnings(inspected.metadata),
        metadata=inspected.metadata,
    )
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
        constraint_groups=handle.constraint_groups,
        constraint_blocks=inspected.constraint_blocks,
        certificate=certificate,
        objective_constant=inspected.objective_constant,
        metadata={**dict(handle.metadata), **inspected.metadata},
        block_observation_provider=_cvxpy_block_observation_provider(handle),
    )


def _inspect_cvxpy_qp(handle: CvxpyProblemHandle) -> QuadraticMatrixRepresentation:
    _validate_problem_registration(handle)
    _validate_parameters_assigned(handle.problem)
    _validate_variable_shapes_and_attributes(handle.variables, allow_integrality=True)
    if not bool(handle.problem.is_dcp()) or not bool(handle.problem.is_qp()):
        raise UnsupportedCvxpyStructureError(
            "Automatic CVXPY QP inspection requires a DCP quadratic "
            "objective with linear constraints."
        )
    is_miqp = bool(handle.problem.is_mixed_integer())
    canonicalization_target = "GUROBI" if is_miqp else "OSQP"
    cp = _import_cvxpy()
    try:
        raw_data, chain, inverse_data = handle.problem.get_problem_data(
            solver=canonicalization_target
        )
    except (cp.error.DCPError, cp.error.SolverError, ValueError) as exc:
        raise UnsupportedCvxpyStructureError(
            f"CVXPY {canonicalization_target}-target inspection failed; only "
            "convex-min or concave-max QPs and MIQPs with linear constraints "
            "are automatic."
        ) from exc
    _validate_osqp_qp_data(raw_data, allow_integrality=is_miqp)
    inspected = _build_inspected_qp(
        handle,
        raw_data,
        chain,
        inverse_data,
        canonicalization_target=canonicalization_target,
    )
    certificate = RepresentationCertificate(
        representation_kind="quadratic_matrix",
        problem_class="miqp" if is_miqp else "qp",
        status="verified",
        source="cvxpy_miqp_inspection" if is_miqp else "cvxpy_qp_inspection",
        block_mappings=inspected.block_mappings,
        internal_mappings=inspected.internal_mappings,
        capabilities=(
            "solve_miqp" if is_miqp else "solve_qp",
            *(() if is_miqp else ("qp_duals",)),
            "block_report",
            "block_experiments",
            "scenario_analysis",
            "perturbation_robustness",
            *(("integrality_relaxation",) if is_miqp else ()),
        ),
        warnings=_cvxpy_qp_inspection_warnings(inspected.metadata),
        limitations=(
            "Objective-canonicalization components are verified internal "
            "components, not user-facing constraint blocks.",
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
        metadata=inspected.metadata,
    )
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
        constraint_groups=handle.constraint_groups,
        constraint_blocks=inspected.constraint_blocks,
        certificate=certificate,
        objective_constant=inspected.objective_constant,
        metadata={**dict(handle.metadata), **inspected.metadata},
        block_observation_provider=_cvxpy_block_observation_provider(handle),
    )


# --- Representation builders ------------------------------------------------
def _build_inspected_qp(
    handle: CvxpyProblemHandle,
    raw_data: Mapping[str, Any],
    chain: Any,
    inverse_data: Sequence[Any],
    *,
    canonicalization_target: str,
) -> _InspectedCvxpyQp:
    n_columns = int(raw_data["n_var"])
    Q = _canonical_matrix(raw_data.get("P"), n_columns=n_columns)
    if Q is None:
        raise UnsupportedCvxpyStructureError(
            "CVXPY solver-ready canonicalization did not produce a quadratic matrix."
        )
    c = np.asarray(raw_data.get("q"), dtype=float).reshape(-1)
    sense, objective_constant = _canonical_objective(handle.problem, inverse_data)
    if sense == "max":
        Q = -Q
        c = -c
    _require_finite(Q, label="CVXPY quadratic objective matrix")
    _require_finite(c, label="CVXPY linear objective coefficients")
    variable_names, variable_columns = _canonical_variable_names(
        handle.variables,
        inverse_data,
        n_columns=n_columns,
    )
    variable_types = _canonical_variable_types(raw_data, n_columns=n_columns)
    A_ub = _canonical_matrix(raw_data.get("F"), n_columns=n_columns)
    b_ub = _canonical_rhs(raw_data.get("G"))
    A_eq = _canonical_matrix(raw_data.get("A"), n_columns=n_columns)
    b_eq = _canonical_rhs(raw_data.get("b"))
    _require_finite(A_ub, label="CVXPY inequality matrix")
    _require_finite(b_ub, label="CVXPY inequality RHS")
    _require_finite(A_eq, label="CVXPY equality matrix")
    _require_finite(b_eq, label="CVXPY equality RHS")

    reduction_inverses = {
        type(reduction).__name__: inverse
        for reduction, inverse in zip(chain.reductions, inverse_data)
    }
    symbolic_inverse = reduction_inverses.get("Qp2SymbolicQp")
    stuffing_inverse = reduction_inverses.get("QpMatrixStuffing")
    if (
        symbolic_inverse is None
        or not hasattr(symbolic_inverse, "cons_id_map")
        or stuffing_inverse is None
        or not hasattr(stuffing_inverse, "constraints")
    ):
        raise UnsupportedCvxpyStructureError(
            "CVXPY QP reduction metadata does not expose complete constraint provenance."
        )
    attr_map = _attribute_constraint_map(reduction_inverses.get("CvxAttr2Constr"))
    final_ids = _original_final_constraint_ids(
        handle.problem,
        symbolic_inverse.cons_id_map,
        attr_map,
    )
    canonical_constraints = _canonical_qp_constraint_rows(stuffing_inverse)
    symbolic_constraint_ids = set(symbolic_inverse.id2cons)
    internal_mappings = _qp_internal_mappings(
        canonical_constraints,
        symbolic_constraint_ids=symbolic_constraint_ids,
    )

    bounds, expected_bound_rows = _variable_bounds(
        handle.variables,
        variable_columns,
        n_columns=n_columns,
    )
    protected_ineq = {
        int(ref.identifier)
        for refs in [
            *(item.refs for item in canonical_constraints if item.constraint_id in set(final_ids)),
            *internal_mappings.values(),
        ]
        for ref in refs
        if ref.kind == "ineq_row"
    }
    bound_ineq_indexes = _match_bound_rows(
        expected_bound_rows,
        A_ub=A_ub,
        b_ub=b_ub,
        protected_indexes=protected_ineq,
    )
    block_mappings = _map_qp_constraints(
        handle,
        canonical_constraints=canonical_constraints,
        final_ids=final_ids,
        symbolic_constraint_ids=symbolic_constraint_ids,
        removed_ineq_indexes=bound_ineq_indexes,
    )
    A_ub, b_ub = _remove_rows(A_ub, b_ub, bound_ineq_indexes)
    block_mappings = _reindex_inequality_mappings(block_mappings, bound_ineq_indexes)
    internal_mappings = _reindex_inequality_mappings(
        internal_mappings,
        bound_ineq_indexes,
    )
    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    bound_blocks, bound_mappings = bound_blocks_and_mappings(variable_names, bounds)
    blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    _require_complete_row_coverage(
        {**block_mappings, **internal_mappings},
        n_inequality_rows=0 if b_ub is None else int(b_ub.size),
        n_equality_rows=0 if b_eq is None else int(b_eq.size),
    )
    return _InspectedCvxpyQp(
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
        inequality_names=[
            f"cvxpy_qp_ineq_{index}"
            for index in range(0 if b_ub is None else int(b_ub.size))
        ],
        equality_names=[
            f"cvxpy_qp_eq_{index}"
            for index in range(0 if b_eq is None else int(b_eq.size))
        ],
        constraint_blocks=blocks,
        block_mappings=block_mappings,
        internal_mappings=internal_mappings,
        objective_constant=objective_constant,
        metadata={
            **_cvxpy_version_metadata(),
            "canonicalization_target": canonicalization_target,
            "conversion_mode": "automatic_qp_inspection",
            "internal_component_count": len(internal_mappings),
        },
    )


def _build_inspected_lp(
    handle: CvxpyProblemHandle,
    raw_data: Mapping[str, Any],
    chain: Any,
    inverse_data: Sequence[Any],
) -> _InspectedCvxpyLp:
    c = np.asarray(raw_data.get("c"), dtype=float).reshape(-1)
    _require_finite(c, label="CVXPY objective coefficients")
    sense, objective_constant = _canonical_objective(handle.problem, inverse_data)
    if sense == "max":
        c = -c
    variable_names, variable_columns = _canonical_variable_names(
        handle.variables,
        inverse_data,
        n_columns=int(c.size),
    )
    variable_types = _canonical_variable_types(raw_data, n_columns=int(c.size))
    A_ub = _canonical_matrix(raw_data.get("G"), n_columns=int(c.size))
    b_ub = _canonical_rhs(raw_data.get("h"))
    A_eq = _canonical_matrix(raw_data.get("A"), n_columns=int(c.size))
    b_eq = _canonical_rhs(raw_data.get("b"))
    _require_finite(A_ub, label="CVXPY inequality matrix")
    _require_finite(b_ub, label="CVXPY inequality RHS")
    _require_finite(A_eq, label="CVXPY equality matrix")
    _require_finite(b_eq, label="CVXPY equality RHS")

    reduction_inverses = {
        type(reduction).__name__: inverse
        for reduction, inverse in zip(chain.reductions, inverse_data)
    }
    dcp_inverse = reduction_inverses.get("Dcp2Cone")
    solver_inverse = inverse_data[-1] if inverse_data else None
    if dcp_inverse is None or not hasattr(dcp_inverse, "cons_id_map"):
        raise UnsupportedCvxpyStructureError(
            "CVXPY reduction metadata does not expose original constraint provenance."
        )
    if not isinstance(solver_inverse, Mapping):
        raise UnsupportedCvxpyStructureError(
            "CVXPY SCIPY solver metadata has an unsupported layout."
        )
    attr_map = _attribute_constraint_map(reduction_inverses.get("CvxAttr2Constr"))
    canonical_constraints = _canonical_constraint_rows(solver_inverse)
    final_ids = _original_final_constraint_ids(
        handle.problem,
        dcp_inverse.cons_id_map,
        attr_map,
    )
    final_row_refs = {
        item.constraint_id: item.refs
        for item in canonical_constraints
        if item.constraint_id in set(final_ids)
    }
    missing_final = [
        name
        for name, final_id in zip(_problem_constraint_names(handle), final_ids)
        if final_id not in final_row_refs
    ]
    if missing_final:
        raise UnsupportedCvxpyStructureError(
            "CVXPY provenance could not locate solver rows for registered "
            f"constraint(s): {', '.join(missing_final)}."
        )

    bounds, expected_bound_rows = _variable_bounds(
        handle.variables,
        variable_columns,
        n_columns=int(c.size),
    )
    bound_ineq_indexes = _match_bound_rows(
        expected_bound_rows,
        A_ub=A_ub,
        b_ub=b_ub,
        protected_indexes={
            int(ref.identifier)
            for refs in final_row_refs.values()
            for ref in refs
            if ref.kind == "ineq_row"
        },
    )
    block_mappings = _map_original_constraints(
        handle,
        canonical_constraints=canonical_constraints,
        final_ids=final_ids,
        removed_ineq_indexes=bound_ineq_indexes,
    )
    A_ub, b_ub = _remove_rows(A_ub, b_ub, bound_ineq_indexes)
    block_mappings = _reindex_inequality_mappings(block_mappings, bound_ineq_indexes)

    blocks = _constraint_blocks(handle.constraints, handle.constraint_groups)
    bound_blocks, bound_mappings = bound_blocks_and_mappings(
        variable_names,
        bounds,
    )
    blocks.extend(bound_blocks)
    block_mappings.update(bound_mappings)
    _require_complete_row_coverage(
        block_mappings,
        n_inequality_rows=0 if b_ub is None else int(b_ub.size),
        n_equality_rows=0 if b_eq is None else int(b_eq.size),
    )
    return _InspectedCvxpyLp(
        sense=sense,
        c=c,
        variable_types=variable_types,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        variable_names=variable_names,
        inequality_names=[
            f"cvxpy_ineq_{index}"
            for index in range(0 if b_ub is None else int(b_ub.size))
        ],
        equality_names=[
            f"cvxpy_eq_{index}"
            for index in range(0 if b_eq is None else int(b_eq.size))
        ],
        constraint_blocks=blocks,
        block_mappings=block_mappings,
        objective_constant=objective_constant,
        metadata={
            **_cvxpy_version_metadata(),
            "canonicalization_target": "SCIPY",
            "conversion_mode": "automatic_lp_inspection",
        },
    )


# --- Version and inspection warnings ----------------------------------------
def _cvxpy_version_metadata() -> dict[str, Any]:
    version = str(_import_cvxpy().__version__)
    return {
        "cvxpy_version": version,
        "exercised_cvxpy_version_family": _EXERCISED_CVXPY_VERSION_FAMILY,
        "cvxpy_version_in_exercised_family": version.startswith("1.7."),
    }


def _cvxpy_inspection_warnings(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    warnings = [
        "CVXPY LP provenance inspection relies on version-sensitive CVXPY "
        "reduction metadata."
    ]
    if not metadata.get("cvxpy_version_in_exercised_family", False):
        warnings.append(
            f"Installed CVXPY version {metadata.get('cvxpy_version')!r} is outside "
            f"the exercised {_EXERCISED_CVXPY_VERSION_FAMILY} family."
        )
    return tuple(warnings)


def _cvxpy_qp_inspection_warnings(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    warnings = [
        "CVXPY QP provenance inspection relies on version-sensitive CVXPY "
        "reduction metadata."
    ]
    if not metadata.get("cvxpy_version_in_exercised_family", False):
        warnings.append(
            f"Installed CVXPY version {metadata.get('cvxpy_version')!r} is outside "
            f"the exercised {_EXERCISED_CVXPY_VERSION_FAMILY} family."
        )
    return tuple(warnings)


# --- Canonical row and constraint mapping -----------------------------------
def _canonical_constraint_rows(solver_inverse: Mapping[str, Any]) -> list[_CanonicalConstraintRows]:
    rows: list[_CanonicalConstraintRows] = []
    eq_cursor = 0
    for constraint in solver_inverse.get("eq_constr", ()):
        size = int(constraint.size)
        rows.append(
            _CanonicalConstraintRows(
                constraint_id=int(constraint.id),
                refs=tuple(
                    RepresentationRef(kind="eq_row", identifier=eq_cursor + offset)
                    for offset in range(size)
                ),
            )
        )
        eq_cursor += size
    ineq_cursor = 0
    for constraint in solver_inverse.get("other_constr", ()):
        size = int(constraint.size)
        rows.append(
            _CanonicalConstraintRows(
                constraint_id=int(constraint.id),
                refs=tuple(
                    RepresentationRef(kind="ineq_row", identifier=ineq_cursor + offset)
                    for offset in range(size)
                ),
            )
        )
        ineq_cursor += size
    return rows


def _canonical_qp_constraint_rows(stuffing_inverse: Any) -> list[_CanonicalConstraintRows]:
    rows: list[_CanonicalConstraintRows] = []
    eq_cursor = 0
    ineq_cursor = 0
    for constraint in stuffing_inverse.constraints or ():
        class_name = type(constraint).__name__.lower()
        size = int(constraint.size)
        if "zero" in class_name or "equality" in class_name:
            refs = tuple(
                RepresentationRef(kind="eq_row", identifier=eq_cursor + offset)
                for offset in range(size)
            )
            eq_cursor += size
        elif "nonneg" in class_name or "inequality" in class_name:
            refs = tuple(
                RepresentationRef(kind="ineq_row", identifier=ineq_cursor + offset)
                for offset in range(size)
            )
            ineq_cursor += size
        else:
            raise UnsupportedCvxpyStructureError(
                "CVXPY QP canonicalization produced a non-linear constraint cone."
            )
        rows.append(
            _CanonicalConstraintRows(
                constraint_id=int(constraint.id),
                refs=refs,
            )
        )
    return rows


def _qp_internal_mappings(
    canonical_constraints: Sequence[_CanonicalConstraintRows],
    *,
    symbolic_constraint_ids: set[int],
) -> dict[str, tuple[RepresentationRef, ...]]:
    mappings = {}
    for position, item in enumerate(canonical_constraints):
        if item.constraint_id in symbolic_constraint_ids:
            continue
        component_id = f"internal:cvxpy_objective_component_{position}"
        mappings[component_id] = tuple(
            RepresentationRef(
                kind=ref.kind,
                identifier=ref.identifier,
                metadata={
                    "role": "objective_canonicalization",
                    "label": component_id,
                    "canonical_constraint_id": item.constraint_id,
                },
            )
            for ref in item.refs
        )
    return mappings


def _map_qp_constraints(
    handle: CvxpyProblemHandle,
    *,
    canonical_constraints: Sequence[_CanonicalConstraintRows],
    final_ids: Sequence[int],
    symbolic_constraint_ids: set[int],
    removed_ineq_indexes: set[int],
) -> dict[str, tuple[RepresentationRef, ...]]:
    names = _problem_constraint_names(handle)
    names_by_final_id = dict(zip(final_ids, names))
    collected: dict[str, list[RepresentationRef]] = {name: [] for name in names}
    for kind in ("eq_row", "ineq_row"):
        pending: list[RepresentationRef] = []
        for item in canonical_constraints:
            if not item.refs or item.refs[0].kind != kind:
                continue
            if item.constraint_id not in symbolic_constraint_ids:
                continue
            refs = [
                ref
                for ref in item.refs
                if not (
                    ref.kind == "ineq_row"
                    and int(ref.identifier) in removed_ineq_indexes
                )
            ]
            if not refs:
                continue
            pending.extend(refs)
            name = names_by_final_id.get(item.constraint_id)
            if name is not None:
                collected[name].extend(pending)
                pending = []
        if pending:
            raise UnsupportedCvxpyStructureError(
                "CVXPY QP canonicalization produced retained rows that could not "
                "be mapped to a registered constraint or verified objective component."
            )
    mappings = {}
    for name, refs in collected.items():
        if not refs:
            raise UnsupportedCvxpyStructureError(
                f"Registered CVXPY constraint {name!r} produced no retained QP rows."
            )
        mappings[f"constraint:{name}"] = tuple(
            RepresentationRef(
                kind=ref.kind,
                identifier=ref.identifier,
                metadata={"source_constraint": name, "role": "cvxpy_generated_row"},
            )
            for ref in refs
        )
    return mappings


def _attribute_constraint_map(inverse: Any) -> Mapping[int, int]:
    if not inverse:
        return {}
    if not isinstance(inverse, tuple) or len(inverse) != 3:
        raise UnsupportedCvxpyStructureError(
            "CVXPY attribute-reduction metadata has an unsupported layout."
        )
    return inverse[2]


def _original_final_constraint_ids(
    problem: Any,
    dcp_map: Mapping[int, int],
    attr_map: Mapping[int, int],
) -> list[int]:
    final_ids = []
    for constraint in problem.constraints:
        if constraint.id not in dcp_map:
            raise UnsupportedCvxpyStructureError(
                "CVXPY reduction metadata is missing an original constraint id."
            )
        dcp_id = int(dcp_map[constraint.id])
        final_ids.append(int(attr_map.get(dcp_id, dcp_id)))
    if len(set(final_ids)) != len(final_ids):
        raise UnsupportedCvxpyStructureError(
            "CVXPY reduction metadata maps multiple original constraints to "
            "the same canonical constraint."
        )
    return final_ids


def _map_original_constraints(
    handle: CvxpyProblemHandle,
    *,
    canonical_constraints: Sequence[_CanonicalConstraintRows],
    final_ids: Sequence[int],
    removed_ineq_indexes: set[int],
) -> dict[str, tuple[RepresentationRef, ...]]:
    names = _problem_constraint_names(handle)
    names_by_final_id = dict(zip(final_ids, names))
    collected: dict[str, list[RepresentationRef]] = {name: [] for name in names}
    for kind in ("eq_row", "ineq_row"):
        sequence = [
            item
            for item in canonical_constraints
            if item.refs and item.refs[0].kind == kind
        ]
        cursor = 0
        for position, item in enumerate(sequence):
            name = names_by_final_id.get(item.constraint_id)
            if name is None:
                continue
            refs = [
                ref
                for candidate in sequence[cursor : position + 1]
                for ref in candidate.refs
                if not (
                    ref.kind == "ineq_row"
                    and int(ref.identifier) in removed_ineq_indexes
                )
            ]
            collected[name].extend(refs)
            cursor = position + 1
        trailing = [
            ref
            for item in sequence[cursor:]
            for ref in item.refs
            if not (
                ref.kind == "ineq_row"
                and int(ref.identifier) in removed_ineq_indexes
            )
        ]
        if trailing:
            raise UnsupportedCvxpyStructureError(
                "CVXPY canonicalization produced retained rows that could not be "
                "mapped to an original registered constraint."
            )
    mappings = {}
    for name, refs in collected.items():
        if not refs:
            raise UnsupportedCvxpyStructureError(
                f"Registered CVXPY constraint {name!r} produced no retained LP rows."
            )
        mappings[f"constraint:{name}"] = tuple(
            RepresentationRef(
                kind=ref.kind,
                identifier=ref.identifier,
                metadata={"source_constraint": name, "role": "cvxpy_generated_row"},
            )
            for ref in refs
        )
    return mappings


def _match_bound_rows(
    expected: Sequence[tuple[str, int, str, np.ndarray, float]],
    *,
    A_ub: _Matrix | None,
    b_ub: np.ndarray | None,
    protected_indexes: set[int],
) -> set[int]:
    if not expected:
        return set()
    if A_ub is None or b_ub is None:
        raise UnsupportedCvxpyStructureError(
            "CVXPY variable attributes did not produce expected inequality rows."
        )
    matched: set[int] = set()
    for variable_name, variable_index, bound_type, coefficients, rhs in expected:
        candidates = [
            index
            for index in range(A_ub.shape[0])
            if index not in protected_indexes
            and index not in matched
            and _matrix_row_matches(_matrix_row(A_ub, index), coefficients)
            and np.isclose(b_ub[index], rhs)
        ]
        if len(candidates) != 1:
            raise UnsupportedCvxpyStructureError(
                f"Could not unambiguously match the {bound_type} attribute bound "
                f"for variable {variable_name!r} element {variable_index}."
            )
        matched.add(candidates[0])
    return matched


def _variable_bounds(
    variables: Mapping[str, Any],
    columns: Mapping[str, tuple[int, ...]],
    *,
    n_columns: int,
) -> tuple[
    list[tuple[float | None, float | None]],
    list[tuple[str, int, str, np.ndarray, float]],
]:
    bounds: list[tuple[float | None, float | None]] = [
        (None, None) for _ in range(n_columns)
    ]
    expected = []
    for name, variable in variables.items():
        attributes = dict(getattr(variable, "attributes", {}) or {})
        lower_values, upper_values = _attribute_bounds(name, variable, attributes)
        for local_index, column in enumerate(columns[name]):
            lower = lower_values[local_index]
            upper = upper_values[local_index]
            bounds[column] = (lower, upper)
            if lower is not None:
                coefficients = np.zeros(n_columns)
                coefficients[column] = -1.0
                expected.append((name, local_index, "lower", coefficients, -lower))
            if upper is not None:
                coefficients = np.zeros(n_columns)
                coefficients[column] = 1.0
                expected.append((name, local_index, "upper", coefficients, upper))
    return bounds, expected


def _attribute_bounds(
    name: str,
    variable: Any,
    attributes: Mapping[str, Any],
) -> tuple[list[float | None], list[float | None]]:
    size = int(variable.size)
    lower: list[float | None] = [None] * size
    upper: list[float | None] = [None] * size
    if attributes.get("nonneg") or attributes.get("pos"):
        lower = [0.0] * size
    if attributes.get("nonpos") or attributes.get("neg"):
        upper = [0.0] * size
    raw_bounds = attributes.get("bounds")
    if raw_bounds is not None:
        lower = _finite_bound_values(raw_bounds[0], size=size)
        upper = _finite_bound_values(raw_bounds[1], size=size)
    for index, (lower_value, upper_value) in enumerate(zip(lower, upper)):
        if (
            lower_value is not None
            and upper_value is not None
            and lower_value > upper_value
        ):
            raise UnsupportedCvxpyStructureError(
                f"Variable {name!r} element {index} has inconsistent bounds."
            )
    return lower, upper


def _finite_bound_values(values: Any, *, size: int) -> list[float | None]:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 1:
        array = np.repeat(array, size)
    if array.size != size:
        raise UnsupportedCvxpyStructureError(
            "CVXPY variable bounds have an unsupported shape."
        )
    return [float(value) if np.isfinite(value) else None for value in array]


def _canonical_variable_names(
    variables: Mapping[str, Any],
    inverse_data: Sequence[Any],
    *,
    n_columns: int,
) -> tuple[list[str], dict[str, tuple[int, ...]]]:
    candidate = next(
        (
            item
            for item in reversed(tuple(inverse_data))
            if getattr(item, "x_length", None) == n_columns and hasattr(item, "id_map")
        ),
        None,
    )
    if candidate is None:
        raise UnsupportedCvxpyStructureError(
            "CVXPY reduction metadata does not expose canonical variable columns."
        )
    names = [f"cvxpy_aux_{index}" for index in range(n_columns)]
    claimed: set[int] = set()
    columns: dict[str, tuple[int, ...]] = {}
    for registered_name, variable in variables.items():
        if variable.id not in candidate.id_map:
            raise UnsupportedCvxpyStructureError(
                f"Could not recover canonical columns for variable {registered_name!r}."
            )
        offset, size = candidate.id_map[variable.id]
        if int(size) != int(variable.size):
            raise UnsupportedCvxpyStructureError(
                f"Canonical column count for variable {registered_name!r} is "
                f"{size}, expected {variable.size}."
            )
        variable_columns = tuple(int(offset) + index for index in range(int(size)))
        if any(column < 0 or column >= n_columns or column in claimed for column in variable_columns):
            raise UnsupportedCvxpyStructureError(
                f"Canonical columns for variable {registered_name!r} overlap or "
                "are out of range."
            )
        columns[str(registered_name)] = variable_columns
        claimed.update(variable_columns)
        for column, column_name in zip(
            variable_columns,
            _flattened_variable_names(str(registered_name), tuple(variable.shape)),
        ):
            names[column] = column_name
    return names, columns


def _reindex_inequality_mappings(
    mappings: Mapping[str, Sequence[RepresentationRef]],
    removed: set[int],
) -> dict[str, tuple[RepresentationRef, ...]]:
    result = {}
    for block_id, refs in mappings.items():
        updated = []
        for ref in refs:
            if ref.kind != "ineq_row":
                updated.append(ref)
                continue
            old_index = int(ref.identifier)
            updated.append(
                RepresentationRef(
                    kind=ref.kind,
                    identifier=old_index - sum(index < old_index for index in removed),
                    metadata=ref.metadata,
                )
            )
        result[block_id] = tuple(updated)
    return result


def _remove_rows(
    matrix: _Matrix | None,
    rhs: np.ndarray | None,
    removed: set[int],
) -> tuple[_Matrix | None, np.ndarray | None]:
    if not removed:
        return matrix, rhs
    if matrix is None or rhs is None:
        raise UnsupportedCvxpyStructureError("Expected CVXPY inequality rows are missing.")
    remaining_matrix = _remove_matrix_rows(matrix, sorted(removed))
    remaining_rhs = np.delete(rhs, sorted(removed))
    if remaining_rhs.size == 0:
        return None, None
    return remaining_matrix, remaining_rhs


def _require_complete_row_coverage(
    mappings: Mapping[str, Sequence[RepresentationRef]],
    *,
    n_inequality_rows: int,
    n_equality_rows: int,
) -> None:
    owners: dict[tuple[str, int], str] = {}
    for block_id, refs in mappings.items():
        for ref in refs:
            if ref.kind not in {"ineq_row", "eq_row"}:
                continue
            key = (ref.kind, int(ref.identifier))
            if key in owners:
                raise UnsupportedCvxpyStructureError(
                    f"CVXPY row {key} maps to both {owners[key]!r} and {block_id!r}."
                )
            owners[key] = block_id
    expected = {
        *(("ineq_row", index) for index in range(n_inequality_rows)),
        *(("eq_row", index) for index in range(n_equality_rows)),
    }
    missing = sorted(expected - set(owners))
    if missing:
        raise UnsupportedCvxpyStructureError(
            "CVXPY provenance did not map every retained LP row exactly once."
        )


# --- Registration and structure validation ----------------------------------
def _validate_problem_registration(handle: CvxpyProblemHandle) -> None:
    _validate_registered_objects(
        handle.problem.variables(),
        handle.variables,
        label="variable",
    )
    _validate_registered_objects(
        handle.problem.constraints,
        handle.constraints,
        label="constraint",
    )


def _validate_registered_objects(
    problem_objects: Sequence[Any],
    registered: Mapping[str, Any],
    *,
    label: str,
) -> None:
    problem_ids = {id(value) for value in problem_objects}
    registered_ids = {id(value) for value in registered.values()}
    missing = [
        _cvxpy_object_name(value, fallback=f"{label}{index}")
        for index, value in enumerate(problem_objects)
        if id(value) not in registered_ids
    ]
    if missing:
        raise UnsupportedCvxpyStructureError(
            f"Automatic CVXPY LP inspection requires every problem {label} to "
            f"be registered; missing: {', '.join(missing)}."
        )
    extra = sorted(
        str(name) for name, value in registered.items() if id(value) not in problem_ids
    )
    if extra:
        raise UnsupportedCvxpyStructureError(
            f"Registered CVXPY {label} name(s) are not part of the problem: "
            f"{', '.join(extra)}."
        )
    if len(registered_ids) != len(registered):
        raise UnsupportedCvxpyStructureError(
            f"Each CVXPY problem {label} must be registered exactly once."
        )


def _validate_parameters_assigned(problem: Any) -> None:
    missing = [
        _cvxpy_object_name(parameter, fallback=f"param{index}")
        for index, parameter in enumerate(problem.parameters())
        if parameter.value is None
    ]
    if missing:
        raise UnsupportedCvxpyStructureError(
            "Automatic CVXPY LP inspection requires assigned parameter values; "
            f"missing: {', '.join(missing)}."
        )


def _validate_affine_scalar_objective(problem: Any) -> None:
    objective = getattr(problem, "objective", None)
    if objective is None or not objective.expr.is_affine():
        raise UnsupportedCvxpyStructureError(
            "Automatic CVXPY LP inspection requires a scalar affine objective."
        )
    if tuple(objective.expr.shape) not in {(), (1,)}:
        raise UnsupportedCvxpyStructureError(
            "Automatic CVXPY LP inspection requires a scalar affine objective."
        )


def _validate_variable_shapes_and_attributes(
    variables: Mapping[str, Any],
    *,
    allow_integrality: bool,
) -> None:
    unsupported_attributes = (
        "PSD",
        "NSD",
        "symmetric",
        "diag",
        "hermitian",
        "sparsity",
        "complex",
        "imag",
    )
    if not allow_integrality:
        unsupported_attributes = ("boolean", "integer", *unsupported_attributes)
    for name, variable in variables.items():
        if len(tuple(variable.shape)) > 1:
            raise UnsupportedCvxpyStructureError(
                f"Registered variable {name!r} must be scalar or one-dimensional."
            )
        attributes = dict(variable.attributes or {})
        active = [
            attribute for attribute in unsupported_attributes if attributes.get(attribute)
        ]
        if active:
            raise UnsupportedCvxpyStructureError(
                f"Registered variable {name!r} uses unsupported attribute(s): "
                f"{', '.join(active)}."
            )


def _validate_scipy_lp_data(
    data: Mapping[str, Any],
    *,
    allow_integrality: bool = False,
) -> None:
    if (
        not allow_integrality
        and (tuple(data.get("bool_vars_idx") or ()) or tuple(data.get("int_vars_idx") or ()))
    ):
        raise UnsupportedCvxpyStructureError(
            "Automatic CVXPY LP inspection supports continuous variables only."
        )
    dims = data.get("dims")
    if dims is None:
        raise UnsupportedCvxpyStructureError(
            "CVXPY SCIPY-target data does not expose cone dimensions."
        )
    unsupported = [
        name
        for name in ("exp", "soc", "psd", "p3d")
        if getattr(dims, name, None) not in (None, 0, (), [], {})
    ]
    if unsupported:
        raise UnsupportedCvxpyStructureError(
            "Automatic CVXPY linear inspection supports pure linear output only; "
            f"unsupported cone dimensions: {', '.join(unsupported)}."
        )
    n_columns = int(np.asarray(data.get("c"), dtype=float).size)
    A_ub = _canonical_matrix(data.get("G"), n_columns=n_columns)
    A_eq = _canonical_matrix(data.get("A"), n_columns=n_columns)
    if (0 if A_ub is None else A_ub.shape[0]) != int(getattr(dims, "nonneg", 0)):
        raise UnsupportedCvxpyStructureError(
            "CVXPY inequality rows do not match nonnegative cone dimensions."
        )
    if (0 if A_eq is None else A_eq.shape[0]) != int(getattr(dims, "zero", 0)):
        raise UnsupportedCvxpyStructureError(
            "CVXPY equality rows do not match zero-cone dimensions."
        )


def _canonical_variable_types(
    data: Mapping[str, Any],
    *,
    n_columns: int,
) -> list[str]:
    result = ["continuous"] * n_columns
    for index in data.get("int_vars_idx") or ():
        result[int(index)] = "integer"
    for index in data.get("bool_vars_idx") or ():
        result[int(index)] = "binary"
    return result


def _validate_osqp_qp_data(
    data: Mapping[str, Any],
    *,
    allow_integrality: bool = False,
) -> None:
    if (
        not allow_integrality
        and (tuple(data.get("bool_vars_idx") or ()) or tuple(data.get("int_vars_idx") or ()))
    ):
        raise UnsupportedCvxpyStructureError(
            "Automatic CVXPY QP inspection supports continuous variables only."
        )
    required = ("P", "q", "A", "b", "F", "G", "n_var", "n_eq", "n_ineq")
    missing = [name for name in required if name not in data]
    if missing:
        raise UnsupportedCvxpyStructureError(
            "CVXPY QP solver-ready data is missing required field(s): "
            f"{', '.join(missing)}."
        )
    n_variables = int(data["n_var"])
    P = _canonical_matrix(data["P"], n_columns=n_variables)
    q = np.asarray(data["q"], dtype=float).reshape(-1)
    A = _canonical_matrix(data["A"], n_columns=n_variables)
    b = _canonical_rhs(data["b"])
    F = _canonical_matrix(data["F"], n_columns=n_variables)
    G = _canonical_rhs(data["G"])
    if P is None or P.shape != (n_variables, n_variables):
        raise UnsupportedCvxpyStructureError(
            "CVXPY QP solver-ready quadratic matrix has an unsupported shape."
        )
    quadratic_values = P.data if sparse.issparse(P) else np.asarray(P).reshape(-1)
    if not np.any(np.abs(quadratic_values) > 1e-12):
        raise UnsupportedCvxpyStructureError(
            "CVXPY QP solver-ready data has no nonzero quadratic objective; use "
            "linear_representation() for this model."
        )
    if q.size != n_variables:
        raise UnsupportedCvxpyStructureError(
            "CVXPY QP solver-ready linear objective has an unsupported shape."
        )
    if (0 if A is None else A.shape[0]) != int(data["n_eq"]) or (
        0 if b is None else b.size
    ) != int(data["n_eq"]):
        raise UnsupportedCvxpyStructureError(
            "CVXPY QP solver-ready equality data has inconsistent dimensions."
        )
    if (0 if F is None else F.shape[0]) != int(data["n_ineq"]) or (
        0 if G is None else G.size
    ) != int(data["n_ineq"]):
        raise UnsupportedCvxpyStructureError(
            "CVXPY QP solver-ready inequality data has inconsistent dimensions."
        )
    for label, value in (
        ("quadratic objective matrix", P),
        ("linear objective coefficients", q),
        ("equality matrix", A),
        ("equality RHS", b),
        ("inequality matrix", F),
        ("inequality RHS", G),
    ):
        _require_finite(value, label=f"CVXPY {label}")


# --- Objective, variable names, and blocks ----------------------------------
def _canonical_objective(problem: Any, inverse_data: Sequence[Any]) -> tuple[str, float]:
    class_name = type(problem.objective).__name__.lower()
    if "max" in class_name:
        sense, sign = "max", -1.0
    elif "min" in class_name:
        sense, sign = "min", 1.0
    else:
        raise UnsupportedCvxpyStructureError(
            f"Unsupported CVXPY objective type {type(problem.objective).__name__!r}."
        )
    solver_inverse = next(
        (
            item
            for item in reversed(tuple(inverse_data))
            if isinstance(item, Mapping) and "offset" in item
        ),
        None,
    )
    if solver_inverse is None:
        raise UnsupportedCvxpyStructureError(
            "CVXPY reduction metadata does not expose the objective constant."
        )
    offset = np.asarray(solver_inverse["offset"], dtype=float)
    if offset.size != 1 or not np.all(np.isfinite(offset)):
        raise UnsupportedCvxpyStructureError(
            "CVXPY produced an unsupported objective constant."
        )
    return sense, float(sign * offset.reshape(-1)[0])


def _flattened_variable_names(name: str, shape: tuple[int, ...]) -> list[str]:
    if shape in {(), (1,)}:
        return [name]
    return [f"{name}[{index}]" for index in range(shape[0])]


def _constraint_blocks(
    constraints: Mapping[str, Any],
    groups: Mapping[str, Sequence[str]],
) -> list[ConstraintBlock]:
    return [
        constraint_block(name, constraint, kind="cvxpy_constraint", groups=groups)
        for name, constraint in constraints.items()
    ]


def _problem_constraint_names(handle: CvxpyProblemHandle) -> list[str]:
    names_by_id = {id(constraint): name for name, constraint in handle.constraints.items()}
    return [str(names_by_id[id(constraint)]) for constraint in handle.problem.constraints]


# --- Native solve and block observation -------------------------------------
def _basic_solver_error(
    exc: Exception,
    *,
    problem: Any,
    requested_solver: Any,
    metadata: Mapping[str, Any],
) -> SolveResult:
    solver_used = _solver_used(problem, requested_solver)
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
        solver_name=_solver_name(solver_used),
        solve_time=_solve_time(problem),
        raw_result=problem,
        message=str(exc),
        metadata={
            **dict(metadata),
            "representation_kind": "basic_representation",
            "cvxpy_status": "solver_error",
            "solver": solver_used,
        },
    )


def _constraint_observations(
    constraints: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    activity, rhs, slack = {}, {}, {}
    for name, constraint in constraints.items():
        args = tuple(getattr(constraint, "args", ()))
        if len(args) != 2:
            continue
        left = _numeric_scalar(getattr(args[0], "value", None))
        right = _numeric_scalar(getattr(args[1], "value", None))
        if left is None or right is None:
            continue
        activity[name] = left
        rhs[name] = right
        slack[name] = (
            abs(left - right)
            if type(constraint).__name__.lower() in {"equality", "zero"}
            else right - left
        )
    return activity, rhs, slack


def _cvxpy_block_observation_provider(handle: CvxpyProblemHandle):
    variables = dict(handle.variables)
    constraints = dict(handle.constraints)

    def observe(result: SolveResult):
        previous_values = {
            name: None
            if variable.value is None
            else np.array(variable.value, dtype=float, copy=True)
            for name, variable in variables.items()
        }
        try:
            for name, variable in variables.items():
                flattened_names = _flattened_variable_names(
                    str(name),
                    tuple(variable.shape),
                )
                if any(item not in result.variable_values for item in flattened_names):
                    return {}, {}, {}
                values = np.asarray(
                    [result.variable_values[item] for item in flattened_names],
                    dtype=float,
                )
                value = (
                    float(values[0])
                    if tuple(variable.shape) == ()
                    else values.reshape(variable.shape)
                )
                variable.save_value(value)
            return _constraint_observations(constraints)
        finally:
            for name, variable in variables.items():
                variable.save_value(previous_values[name])

    return observe


def _constraint_duals(constraints: Mapping[str, Any]) -> dict[str, float]:
    return _flatten_named_values(
        constraints,
        value_attr="dual_value",
        skip_missing=True,
    )


# --- Low-level value and matrix utilities -----------------------------------
def _numeric_scalar(value: Any) -> float | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.size != 1:
        return None
    return float(array.reshape(-1)[0])


def _canonical_matrix(value: Any, *, n_columns: int) -> _Matrix | None:
    if value is None:
        return None
    if sparse.issparse(value):
        matrix: _Matrix = sparse.csr_matrix(value, dtype=float)
    else:
        matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != n_columns:
        raise UnsupportedCvxpyStructureError(
            "CVXPY SCIPY-target conversion produced an invalid matrix shape."
        )
    if matrix.shape[0] == 0:
        return None
    return matrix


def _canonical_rhs(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float).reshape(-1)
    return None if array.size == 0 else array


def _require_finite(value: _Matrix | np.ndarray | None, *, label: str) -> None:
    values = value.data if sparse.issparse(value) else value
    if values is not None and not np.all(np.isfinite(values)):
        raise UnsupportedCvxpyStructureError(f"{label} must contain only finite values.")


def _fallback_mapping(prefix: str, values: Sequence[Any]) -> dict[str, Any]:
    return {f"{prefix}{index}": value for index, value in enumerate(values)}


def _cvxpy_object_name(value: Any, *, fallback: str) -> str:
    name = getattr(value, "name", None)
    if callable(name):
        resolved = name()
        if resolved:
            return str(resolved)
    return str(name) if name else fallback
