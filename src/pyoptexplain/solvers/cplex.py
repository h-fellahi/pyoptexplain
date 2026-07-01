"""Optional CPLEX backend for linear and quadratic matrix representations."""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.solvers._common import _activity, _bound_duals, _named_values
from pyoptexplain.core.solvers import (
    BackendDependencyError,
    SolveParameters,
    SolverBackend,
    SolverCapabilities,
    SupportInfo,
    _ClassicalSensitivityData,
    is_successful_status,
)


class CPLEXBackend(SolverBackend):
    """Solve LPs, MILPs, QPs, and MIQPs through the optional CPLEX API."""

    name = "cplex"
    capabilities = SolverCapabilities(
        supports_lp=True,
        supports_qp=True,
        supports_mip=True,
        supports_miqp=True,
        supports_slacks=True,
        supports_lp_duals=True,
        supports_qp_duals=True,
        supports_lp_reduced_costs=True,
        supports_lp_basis_status=True,
        supports_lp_rhs_ranges=True,
        supports_lp_objective_ranges=True,
        supports_warm_start=False,
        supports_reusable_sessions=False,
    )

    def ensure_available(self) -> None:
        _import_cplex()

    def supports(self, representation: object) -> SupportInfo:
        reasons: list[str] = []
        if not isinstance(
            representation,
            (LinearMatrixRepresentation, QuadraticMatrixRepresentation),
        ):
            reasons.append(
                "CPLEXBackend requires LinearMatrixRepresentation or "
                "QuadraticMatrixRepresentation."
            )
        else:
            reason = representation.certificate.capability_denial_reason(
                _solve_capability(representation)
            )
            if reason is not None:
                reasons.append(reason)
        return SupportInfo(supported=not reasons, reasons=reasons)

    def solve(self, representation: object, options: SolveParameters | None = None) -> SolveResult:
        self.ensure_supported(representation)
        cplex = _import_cplex()
        solve_options = options or SolveParameters()
        model = _build_model(cplex, representation, solve_options)
        start = perf_counter()
        try:
            model.solve()
            if (
                _normalized_status(model.solution.get_status_string())
                == "infeasible_or_unbounded"
            ):
                model.parameters.preprocessing.presolve.set(0)
                model.solve()
        except Exception as exc:
            raise RuntimeError(f"CPLEX optimization failed: {exc}") from exc
        return _result_from_model(
            cplex,
            model,
            representation,
            solve_options,
            solve_time=perf_counter() - start,
        )

    def _extract_classical_sensitivity(
        self,
        representation: object,
        result: SolveResult,
    ) -> _ClassicalSensitivityData:
        if not isinstance(representation, LinearMatrixRepresentation) or representation.is_mip:
            return _ClassicalSensitivityData(
                unavailable_reason="CPLEX classical sensitivity is available for LP only."
            )
        model = result.raw_result
        if model is None or not _has_solution(model):
            return _ClassicalSensitivityData(
                unavailable_reason="The solve result does not retain a solved CPLEX model."
            )
        reduced_costs = _safe_array(model.solution.get_reduced_costs)
        try:
            variable_status, row_status = model.solution.basis.get_basis()
            objective_ranges = model.solution.sensitivity.objective()
            rhs_ranges = model.solution.sensitivity.rhs()
        except Exception:
            return _ClassicalSensitivityData(
                reduced_costs=reduced_costs,
                basis_unavailable_reason=(
                    "CPLEX sensitivity requires a simplex basis; the LP was not "
                    "solved with a basis-producing method."
                ),
            )
        codes = _cplex_variable_basis_codes(model)
        basic = model.solution.basis.status.basic
        return _ClassicalSensitivityData(
            reduced_costs=reduced_costs,
            variable_basis_codes=np.asarray(
                [codes.get(status, -1) for status in variable_status], dtype=int
            ),
            row_basis_codes=np.asarray(
                [0 if status == basic else -1 for status in row_status], dtype=int
            ),
            rhs_range_lower=np.asarray([lower for lower, _ in rhs_ranges], dtype=float),
            rhs_range_upper=np.asarray([upper for _, upper in rhs_ranges], dtype=float),
            objective_range_lower=np.asarray(
                [lower for lower, _ in objective_ranges], dtype=float
            ),
            objective_range_upper=np.asarray(
                [upper for _, upper in objective_ranges], dtype=float
            ),
        )

    def _solve_for_classical_sensitivity_basis(
        self,
        representation: object,
        options: SolveParameters,
    ) -> SolveResult:
        base = options or SolveParameters()
        # lpmethod 2 = dual simplex, guaranteeing a basis and ranging information.
        extra = {**dict(base.extra_options), "lpmethod": 2}
        return self.solve(representation, replace(base, extra_options=extra))


def _cplex_variable_basis_codes(model: Any) -> dict[int, int]:
    status = model.solution.basis.status
    return {
        status.basic: 0,
        status.at_lower_bound: -1,
        status.at_upper_bound: -2,
        status.free_nonbasic: -3,
    }


def _import_cplex():
    try:
        import cplex
    except ImportError as exc:
        raise BackendDependencyError(
            "CPLEXBackend requires the optional IBM CPLEX Python API. Install "
            "pyoptexplain[cplex] or install a compatible 'cplex' package."
        ) from exc
    return cplex


def _build_model(cplex: Any, representation: object, options: SolveParameters) -> Any:
    model = cplex.Cplex()
    model.set_log_stream(None)
    model.set_error_stream(None)
    model.set_warning_stream(None)
    model.set_results_stream(None)
    model.objective.set_sense(
        model.objective.sense.minimize
        if representation.sense == "min"
        else model.objective.sense.maximize
    )
    model.objective.set_offset(float(representation.objective_constant))
    variable_arguments = dict(
        obj=[float(value) for value in representation.c],
        lb=[
            -cplex.infinity if lower is None else float(lower)
            for lower, _ in representation.bounds
        ],
        ub=[
            cplex.infinity if upper is None else float(upper)
            for _, upper in representation.bounds
        ],
        names=[str(name) for name in representation.variable_names],
    )
    if representation.is_mip:
        variable_arguments["types"] = "".join(
            {"continuous": "C", "integer": "I", "binary": "B"}[value]
            for value in representation.variable_types
        )
    model.variables.add(**variable_arguments)
    if isinstance(representation, QuadraticMatrixRepresentation):
        matrix = sparse.csr_matrix(representation.Q)
        model.objective.set_quadratic(
            [
                cplex.SparsePair(
                    ind=matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]].tolist(),
                    val=matrix.data[matrix.indptr[row] : matrix.indptr[row + 1]].tolist(),
                )
                for row in range(representation.n_variables)
            ]
        )
    _add_linear_rows(cplex, model, representation)
    _apply_parameters(model, options)
    return model


def _add_linear_rows(cplex: Any, model: Any, representation: object) -> None:
    expressions = []
    senses = []
    rhs = []
    names = []
    for matrix, values, row_names, sense in (
        (representation.A_ub, representation.b_ub, representation.inequality_names, "L"),
        (representation.A_eq, representation.b_eq, representation.equality_names, "E"),
    ):
        if matrix is None or values is None:
            continue
        normalized = sparse.csr_matrix(matrix)
        for row, name in enumerate(row_names):
            start, end = normalized.indptr[row : row + 2]
            expressions.append(
                cplex.SparsePair(
                    ind=normalized.indices[start:end].tolist(),
                    val=normalized.data[start:end].tolist(),
                )
            )
            senses.append(sense)
            # A deactivated inequality block frees its rows with a ``+inf`` RHS;
            # CPLEX expects its own infinity sentinel. No-op for finite values.
            value = float(values[row])
            rhs.append(cplex.infinity if value == np.inf else value)
            names.append(str(name))
    if expressions:
        model.linear_constraints.add(
            lin_expr=expressions,
            senses="".join(senses),
            rhs=rhs,
            names=names,
        )


def _apply_parameters(model: Any, options: SolveParameters) -> None:
    if options.time_limit is not None:
        model.parameters.timelimit.set(float(options.time_limit))
    if options.presolve is not None:
        model.parameters.preprocessing.presolve.set(int(options.presolve))
    if options.feasibility_tolerance is not None:
        model.parameters.simplex.tolerances.feasibility.set(
            float(options.feasibility_tolerance)
        )
    if options.optimality_tolerance is not None:
        model.parameters.simplex.tolerances.optimality.set(
            float(options.optimality_tolerance)
        )
    if options.relative_mip_gap is not None:
        model.parameters.mip.tolerances.mipgap.set(float(options.relative_mip_gap))
    if options.absolute_mip_gap is not None:
        model.parameters.mip.tolerances.absmipgap.set(float(options.absolute_mip_gap))
    if options.node_limit is not None:
        model.parameters.mip.limits.nodes.set(int(options.node_limit))
    for name, value in options.extra_options.items():
        parameter = model.parameters
        for part in str(name).replace("/", ".").split("."):
            parameter = getattr(parameter, part)
        parameter.set(value)


def _result_from_model(
    cplex: Any,
    model: Any,
    representation: object,
    options: SolveParameters,
    *,
    solve_time: float,
) -> SolveResult:
    raw_status = int(model.solution.get_status())
    raw_status_name = str(model.solution.get_status_string(raw_status))
    status = _normalized_status(raw_status_name)
    has_solution = _has_solution(model)
    x = np.asarray(model.solution.get_values(), dtype=float) if has_solution else None
    objective_value = float(model.solution.get_objective_value()) if has_solution else None
    inequality_activity = _activity(representation.A_ub, x)
    equality_activity = _activity(representation.A_eq, x)
    inequality_slack = (
        representation.b_ub - inequality_activity
        if representation.b_ub is not None and inequality_activity is not None
        else None
    )
    is_mip = representation.is_mip
    row_duals = None if is_mip or not has_solution else _safe_array(model.solution.get_dual_values)
    reduced_costs = (
        None if is_mip or not has_solution else _safe_array(model.solution.get_reduced_costs)
    )
    n_ineq = representation.n_inequality_constraints
    lower_duals, upper_duals = _bound_duals(
        representation,
        x,
        reduced_costs,
        tolerance=options.feasibility_tolerance or 1e-7,
    )
    return SolveResult(
        status=status,
        success=is_successful_status(status),
        objective_value=objective_value,
        primal_solution=x,
        variable_values=_named_values(representation.variable_names, x),
        constraint_activity={
            **_named_values(representation.inequality_names, inequality_activity),
            **_named_values(representation.equality_names, equality_activity),
        },
        constraint_rhs={
            **_named_values(representation.inequality_names, representation.b_ub),
            **_named_values(representation.equality_names, representation.b_eq),
        },
        constraint_slack=_named_values(representation.inequality_names, inequality_slack),
        constraint_duals={
            **_named_values(
                representation.inequality_names,
                None if row_duals is None else row_duals[:n_ineq],
            ),
            **_named_values(
                representation.equality_names,
                None if row_duals is None else row_duals[n_ineq:],
            ),
        },
        lower_bound_duals=lower_duals,
        upper_bound_duals=upper_duals,
        solver_name=CPLEXBackend.name,
        solve_time=solve_time,
        best_bound=_safe_float(model.solution.MIP.get_best_objective) if is_mip else None,
        mip_gap=_safe_float(model.solution.MIP.get_mip_relative_gap) if is_mip and has_solution else None,
        node_count=_safe_int(model.solution.progress.get_num_nodes_processed) if is_mip else None,
        raw_result=model,
        message=f"CPLEX status: {raw_status_name}",
        metadata={
            "backend": CPLEXBackend.name,
            "representation_kind": representation.representation_kind,
            "variable_names": list(representation.variable_names),
            "inequality_names": list(representation.inequality_names),
            "equality_names": list(representation.equality_names),
            "raw_status": raw_status,
            "raw_status_name": raw_status_name,
            "cplex_version": str(model.get_version()),
            "mip_duals_available": False if is_mip else None,
        },
    )


def _solve_capability(representation: object) -> str:
    if isinstance(representation, QuadraticMatrixRepresentation):
        return "solve_miqp" if representation.is_mip else "solve_qp"
    return "solve_mip" if representation.is_mip else "solve_lp"


def _normalized_status(status: str) -> str:
    normalized = status.lower()
    if "optimal" in normalized:
        return "optimal"
    if (
        "infeasible or unbounded" in normalized
        or "unbounded or infeasible" in normalized
    ):
        return "infeasible_or_unbounded"
    if "infeasible" in normalized:
        return "infeasible"
    if "unbounded" in normalized:
        return "unbounded"
    if "time limit" in normalized:
        return "time_limit"
    if "node limit" in normalized:
        return "node_limit"
    if "gap limit" in normalized:
        return "gap_limit"
    if "solution limit" in normalized:
        return "solution_limit"
    if "memory limit" in normalized:
        return "memory_limit"
    if "user abort" in normalized or "interrupted" in normalized:
        return "interrupted"
    if "abort" in normalized or "error" in normalized:
        return "solver_error"
    return "unknown"


def _has_solution(model: Any) -> bool:
    try:
        return bool(model.solution.is_primal_feasible())
    except Exception:
        return False


def _safe_array(callable_: Any) -> np.ndarray | None:
    try:
        return np.asarray(callable_(), dtype=float)
    except Exception:
        return None


def _safe_float(callable_: Any) -> float | None:
    try:
        value = float(callable_())
        return value if np.isfinite(value) else None
    except Exception:
        return None


def _safe_int(callable_: Any) -> int | None:
    value = _safe_float(callable_)
    return None if value is None else int(value)
