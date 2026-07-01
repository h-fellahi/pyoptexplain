"""Optional Gurobi backend for linear and quadratic matrix representations."""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.solvers._common import _activity, _bound_duals, _named_values
from pyoptexplain.core.solvers import (
    _ClassicalSensitivityData,
    BackendDependencyError,
    SolveParameters,
    SolverBackend,
    SolverCapabilities,
    SupportInfo,
    is_successful_status,
)


class GurobiBackend(SolverBackend):
    """Solve LPs, QPs, MILPs, and MIQPs with the optional ``gurobipy`` package."""

    name = "gurobi"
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
        supports_reusable_sessions=True,
    )

    def __init__(self, environment: Any | None = None) -> None:
        self.environment = environment

    def ensure_available(self) -> None:
        _import_gurobi()

    def supports(self, representation: object) -> SupportInfo:
        reasons: list[str] = []
        if not isinstance(
            representation,
            (
                LinearMatrixRepresentation,
                QuadraticMatrixRepresentation,
            ),
        ):
            reasons.append(
                "GurobiBackend requires LinearMatrixRepresentation or "
                "QuadraticMatrixRepresentation."
            )
        else:
            capability = (
                "solve_miqp"
                if isinstance(representation, QuadraticMatrixRepresentation)
                and representation.is_mip
                else (
                    "solve_mip"
                    if isinstance(representation, LinearMatrixRepresentation)
                    and representation.is_mip
                    else (
                        "solve_qp"
                        if isinstance(representation, QuadraticMatrixRepresentation)
                        else "solve_lp"
                    )
                )
            )
            reason = representation.certificate.capability_denial_reason(capability)
            if reason is not None:
                reasons.append(reason)
        return SupportInfo(supported=not reasons, reasons=reasons)

    def solve(self, representation: object, options: SolveParameters | None = None) -> SolveResult:
        self.ensure_supported(representation)
        gp = _import_gurobi()
        solve_options = options or SolveParameters()
        start = perf_counter()
        model, variables = _build_model(
            gp,
            representation,
            solve_options,
            environment=self.environment,
        )
        try:
            return _solve_built_model(
                gp,
                model,
                variables,
                representation,
                solve_options,
                raw_result=model,
                start_time=start,
            )
        except Exception:
            _dispose_model(model)
            raise

    def _create_reusable_session(self, representation: object, options: SolveParameters | None = None):
        self.ensure_supported(representation)
        return _GurobiLinearSession(
            representation,
            options or SolveParameters(),
            environment=self.environment,
        )

    def _extract_classical_sensitivity(
        self,
        representation: object,
        result: SolveResult,
    ) -> _ClassicalSensitivityData:
        gp = _import_gurobi()
        model = result.raw_result
        if model is None:
            return _ClassicalSensitivityData(
                unavailable_reason="The solve result does not retain a Gurobi model."
            )
        try:
            variables = list(model.getVars())
            constraints = list(model.getConstrs())
        except (gp.GurobiError, AttributeError, TypeError, ValueError):
            return _ClassicalSensitivityData(
                unavailable_reason="The retained Gurobi model is no longer available."
            )
        reduced_costs = _safe_vector_attr(model, variables, "RC", gp)
        variable_basis = _safe_vector_attr(model, variables, "VBasis", gp)
        row_basis = _safe_vector_attr(model, constraints, "CBasis", gp)
        rhs_lower = _safe_vector_attr(model, constraints, "SARHSLow", gp)
        rhs_upper = _safe_vector_attr(model, constraints, "SARHSUp", gp)
        objective_lower = _safe_vector_attr(model, variables, "SAObjLow", gp)
        objective_upper = _safe_vector_attr(model, variables, "SAObjUp", gp)
        basis_reason = None
        if variable_basis is None or row_basis is None:
            basis_reason = (
                "The configured Gurobi solve did not produce the simplex basis and "
                "sensitivity attributes required for this table. Pass resolve_basis=True "
                "to explicitly run a separate basis-producing solve."
            )
        return _ClassicalSensitivityData(
            reduced_costs=reduced_costs,
            variable_basis_codes=_integer_array(variable_basis),
            row_basis_codes=_integer_array(row_basis),
            rhs_range_lower=rhs_lower,
            rhs_range_upper=rhs_upper,
            objective_range_lower=objective_lower,
            objective_range_upper=objective_upper,
            basis_unavailable_reason=basis_reason,
        )

    def _solve_for_classical_sensitivity_basis(
        self,
        representation: object,
        options: SolveParameters,
    ) -> SolveResult:
        return GurobiBackend(environment=self.environment).solve(
            representation,
            _basis_solve_parameters(options),
        )


class _GurobiLinearSession:
    """One mutable Gurobi model reused within a matrix analysis batch."""

    def __init__(self, representation: object, options: SolveParameters, *, environment: Any | None) -> None:
        self.gp = _import_gurobi()
        self.options = options
        self.original = representation
        self.model, self.variables = _build_model(
            self.gp,
            representation,
            options,
            environment=environment,
        )
        self.current = representation
        self.solve_count = 0
        self.closed = False

    def incompatibility_reason(self, representation: object) -> str | None:
        if type(representation) is not type(self.original):
            return "representation_kind_changed"
        if representation.n_variables != self.original.n_variables:
            return "variable_count_changed"
        if representation.n_inequality_constraints != self.original.n_inequality_constraints:
            return "inequality_row_count_changed"
        if representation.n_equality_constraints != self.original.n_equality_constraints:
            return "equality_row_count_changed"
        if representation.sense != self.original.sense:
            return "objective_sense_changed"
        return None

    def solve(self, representation: object) -> SolveResult:
        reason = self.incompatibility_reason(representation)
        if reason is not None:
            raise ValueError(f"Representation is not reusable-session compatible: {reason}.")
        start = perf_counter()
        self._apply_representation(representation)
        result = _solve_built_model(
            self.gp,
            self.model,
            self.variables,
            representation,
            self.options,
            raw_result=None,
            start_time=start,
        )
        result.metadata.update(
            {
                "execution_mode": "reusable_session",
                "session_reused": True,
                "session_solver_state_reuse": (
                    "solver_managed_unverified"
                    if self.solve_count > 0
                    else "not_applicable_first_solve"
                ),
                "session_fallback_reason": None,
                "session_model_id": id(self.model),
                "session_solve_index": self.solve_count,
                "raw_result_omitted": "live reusable-session model",
            }
        )
        self.current = representation
        self.solve_count += 1
        return result

    def close(self) -> None:
        if not self.closed:
            _dispose_model(self.model)
            self.closed = True

    def _apply_representation(self, representation: object) -> None:
        self.model.resetParams()
        _apply_parameters(self.model, self.options)
        self.model.setObjective(
            _objective_expression(self.gp, representation, self.variables),
            self.gp.GRB.MAXIMIZE
            if representation.sense == "max"
            else self.gp.GRB.MINIMIZE,
        )
        self.model.setAttr(
            "LB",
            self.variables,
            [_gurobi_bound(self.gp, lower, lower=True) for lower, _ in representation.bounds],
        )
        self.model.setAttr(
            "UB",
            self.variables,
            [_gurobi_bound(self.gp, upper, lower=False) for _, upper in representation.bounds],
        )
        if hasattr(representation, "variable_types"):
            self.model.setAttr(
                "VType",
                self.variables,
                [_gurobi_variable_type(self.gp, value) for value in representation.variable_types],
            )
        constraints = list(self.model.getConstrs())
        inequality_rhs = _inequality_rhs(self.gp, representation.b_ub)
        rhs = [
            *([] if inequality_rhs is None else inequality_rhs.tolist()),
            *([] if representation.b_eq is None else representation.b_eq.tolist()),
        ]
        self.model.setAttr("RHS", constraints, rhs)
        _update_model_matrix(
            self.model,
            constraints,
            self.variables,
            self.current,
            representation,
        )
        self.model.update()


def _solve_built_model(
    gp: Any,
    model: Any,
    variables: Sequence[Any],
    representation: object,
    options: SolveParameters,
    *,
    raw_result: Any,
    start_time: float | None = None,
) -> SolveResult:
    start = perf_counter() if start_time is None else start_time
    status_attempts = [_optimize_attempt(model, gp)]
    if status_attempts[-1]["status"] == "infeasible_or_unbounded":
        _prepare_definitive_status_retry(
            model,
            options,
            elapsed=perf_counter() - start,
        )
        status_attempts.append(_optimize_attempt(model, gp))
    solve_time = perf_counter() - start
    final_status = status_attempts[-1]["status"]
    has_solution = _has_solution(model)

    x = _safe_vector_attr(model, variables, "X", gp) if has_solution else None
    objective_value = _safe_float_attr(model, "ObjVal", gp) if has_solution else None
    inequality_activity = _activity(representation.A_ub, x)
    equality_activity = _activity(representation.A_eq, x)
    inequality_slacks = (
        representation.b_ub - inequality_activity
        if representation.b_ub is not None and inequality_activity is not None
        else None
    )

    constraints = list(model.getConstrs())
    n_ineq = representation.n_inequality_constraints
    inequality_constraints = constraints[:n_ineq]
    equality_constraints = constraints[n_ineq:]
    is_mip = bool(getattr(representation, "is_mip", False))
    inequality_duals = (
        None if is_mip else _safe_vector_attr(model, inequality_constraints, "Pi", gp)
    )
    equality_duals = (
        None if is_mip else _safe_vector_attr(model, equality_constraints, "Pi", gp)
    )
    reduced_costs = None if is_mip else _safe_vector_attr(model, variables, "RC", gp)
    lower_bound_duals, upper_bound_duals = _bound_duals(
        representation,
        x,
        reduced_costs,
        tolerance=options.feasibility_tolerance or 1e-7,
    )

    return SolveResult(
        status=final_status,
        success=is_successful_status(final_status),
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
        constraint_slack=_named_values(
            representation.inequality_names,
            inequality_slacks,
        ),
        constraint_duals={
            **_named_values(representation.inequality_names, inequality_duals),
            **_named_values(representation.equality_names, equality_duals),
        },
        lower_bound_duals=lower_bound_duals,
        upper_bound_duals=upper_bound_duals,
        solver_name=GurobiBackend.name,
        solve_time=solve_time,
        best_bound=_safe_float_attr(model, "ObjBound", gp) if is_mip else None,
        mip_gap=_safe_float_attr(model, "MIPGap", gp) if is_mip and has_solution else None,
        node_count=(
            int(value)
            if is_mip and (value := _safe_float_attr(model, "NodeCount", gp)) is not None
            else None
        ),
        raw_result=raw_result,
        message=f"Gurobi status: {status_attempts[-1]['raw_status_name']}",
        metadata={
            "backend": GurobiBackend.name,
            "representation_kind": representation.representation_kind,
            "variable_names": list(representation.variable_names),
            "inequality_names": list(representation.inequality_names),
            "equality_names": list(representation.equality_names),
            "gurobi_version": _gurobi_version(gp),
            "raw_status": status_attempts[0]["raw_status"],
            "raw_status_name": status_attempts[0]["raw_status_name"],
            "final_raw_status": status_attempts[-1]["raw_status"],
            "final_raw_status_name": status_attempts[-1]["raw_status_name"],
            "retried_inf_or_unbd": len(status_attempts) > 1,
            "status_attempts": status_attempts,
            "mip_duals_available": False if is_mip else None,
        },
    )


def _update_model_matrix(
    model: Any,
    constraints: Sequence[Any],
    variables: Sequence[Any],
    current: object,
    target: object,
) -> None:
    if _representation_matrix_unchanged(current, target):
        # The constraint matrix is unchanged, which is the common case: right-hand
        # side, objective-coefficient, and bound scenarios touch no coefficient.
        # Skipping the per-solve coefficient diff is what lets a reusable session
        # avoid rebuilding the whole matrix as Python dicts on every solve.
        return
    current_entries = _matrix_entries(current)
    target_entries = _matrix_entries(target)
    changed = [
        (row, column, target_entries.get((row, column), 0.0))
        for row, column in current_entries.keys() | target_entries.keys()
        if current_entries.get((row, column), 0.0)
        != target_entries.get((row, column), 0.0)
    ]
    if not changed:
        return
    for row, column, value in changed:
        model.chgCoeff(constraints[row], variables[column], value)


def _representation_matrix_unchanged(current: object, target: object) -> bool:
    """True when two representations hold the same constraint coefficients.

    The check compares the sparse arrays of each constraint block, which is O(nnz)
    array work rather than the O(nnz) Python-dict construction the coefficient diff
    needs. A false result is conservative: the caller falls back to the exact diff,
    so correctness never depends on this fast path.
    """
    for attribute in ("A_ub", "A_eq"):
        a = getattr(current, attribute)
        b = getattr(target, attribute)
        if a is None and b is None:
            continue
        if (a is None) != (b is None):
            return False
        a_csr = sparse.csr_matrix(a)
        b_csr = sparse.csr_matrix(b)
        if a_csr.shape != b_csr.shape:
            return False
        a_csr = a_csr.copy(); a_csr.sort_indices(); a_csr.sum_duplicates()
        b_csr = b_csr.copy(); b_csr.sort_indices(); b_csr.sum_duplicates()
        if not (
            a_csr.nnz == b_csr.nnz
            and np.array_equal(a_csr.indptr, b_csr.indptr)
            and np.array_equal(a_csr.indices, b_csr.indices)
            and np.array_equal(a_csr.data, b_csr.data)
        ):
            return False
    return True


def _matrix_entries(representation: object) -> dict[tuple[int, int], float]:
    entries: dict[tuple[int, int], float] = {}
    row_offset = 0
    for matrix in (representation.A_ub, representation.A_eq):
        if matrix is None:
            continue
        if sparse.issparse(matrix):
            normalized = matrix.tocsr(copy=True)
            normalized.sum_duplicates()
            coo = normalized.tocoo()
            entries.update(
                {
                    (row_offset + int(row), int(column)): float(value)
                    for row, column, value in zip(coo.row, coo.col, coo.data)
                    if value != 0.0
                }
            )
        else:
            rows, columns = np.nonzero(matrix)
            entries.update(
                {
                    (row_offset + int(row), int(column)): float(matrix[row, column])
                    for row, column in zip(rows, columns)
                }
            )
        row_offset += matrix.shape[0]
    return entries


def _gurobi_bound(gp: Any, value: float | None, *, lower: bool) -> float:
    if value is not None:
        return float(value)
    return -gp.GRB.INFINITY if lower else gp.GRB.INFINITY


def _inequality_rhs(gp: Any, b_ub: Any) -> Any:
    """Translate a deactivated inequality (``+inf`` RHS) to Gurobi's infinity.

    A scenario that deactivates a ``<=`` block frees its rows by setting the
    right-hand side to ``+inf``; Gurobi expects its own ``GRB.INFINITY`` sentinel
    rather than a floating-point infinity. The translation is a no-op for the
    finite right-hand sides every other path produces.
    """
    if b_ub is None:
        return None
    return np.where(b_ub == np.inf, gp.GRB.INFINITY, b_ub)


def _import_gurobi():
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise BackendDependencyError(
            "GurobiBackend requires the optional 'gurobipy' dependency. "
            "Install it with 'pip install pyoptexplain[gurobi]' or install "
            "'gurobipy' in your environment."
        ) from exc
    return gp


def _build_model(
    gp: Any,
    representation: object,
    options: SolveParameters,
    *,
    environment: Any | None,
) -> tuple[Any, list[Any]]:
    model = None
    try:
        model = gp.Model(env=environment) if environment is not None else gp.Model()
        _apply_parameters(model, options)
        lower = np.asarray(
            [
                -gp.GRB.INFINITY if bound[0] is None else bound[0]
                for bound in representation.bounds
            ],
            dtype=float,
        )
        upper = np.asarray(
            [
                gp.GRB.INFINITY if bound[1] is None else bound[1]
                for bound in representation.bounds
            ],
            dtype=float,
        )
        variable_types = [
            _gurobi_variable_type(gp, value) for value in representation.variable_types
        ]
        mvar = model.addMVar(
            representation.n_variables,
            lb=lower,
            ub=upper,
            vtype=variable_types,
            name="x",
        )
        variables = list(mvar.tolist())
        objective = _objective_expression(gp, representation, variables)
        objective_sense = (
            gp.GRB.MAXIMIZE if representation.sense == "max" else gp.GRB.MINIMIZE
        )
        model.setObjective(objective, objective_sense)
        if representation.A_ub is not None:
            model.addMConstr(
                representation.A_ub,
                mvar,
                gp.GRB.LESS_EQUAL,
                _inequality_rhs(gp, representation.b_ub),
                name="ineq",
            )
        if representation.A_eq is not None:
            model.addMConstr(
                representation.A_eq,
                mvar,
                gp.GRB.EQUAL,
                representation.b_eq,
                name="eq",
            )
        model.update()
        return model, variables
    except gp.GurobiError as exc:
        _dispose_model(model)
        problem_label = (
            "MIQP"
            if isinstance(representation, QuadraticMatrixRepresentation)
            and representation.is_mip
            else (
                "MILP"
                if isinstance(representation, LinearMatrixRepresentation)
                and representation.is_mip
                else (
                    "QP"
                    if isinstance(representation, QuadraticMatrixRepresentation)
                    else "LP"
                )
            )
        )
        raise RuntimeError(
            f"Gurobi backend failed to construct the {problem_label}: {exc}"
        ) from exc


def _objective_expression(
    gp: Any,
    representation: object,
    variables: Sequence[Any],
) -> Any:
    expression = gp.LinExpr(
        representation.c.tolist(),
        list(variables),
    )
    expression += float(representation.objective_constant)
    if isinstance(representation, QuadraticMatrixRepresentation):
        matrix = sparse.coo_matrix(representation.Q)
        expression += gp.quicksum(
            0.5 * float(value) * variables[int(row)] * variables[int(column)]
            for row, column, value in zip(matrix.row, matrix.col, matrix.data)
            if value != 0.0
        )
    return expression


def _gurobi_variable_type(gp: Any, variable_type: str) -> str:
    return {
        "continuous": gp.GRB.CONTINUOUS,
        "integer": gp.GRB.INTEGER,
        "binary": gp.GRB.BINARY,
    }[variable_type]


def _apply_parameters(model: Any, options: SolveParameters) -> None:
    parameters: dict[str, Any] = {"OutputFlag": 0}
    parameters.update(dict(options.extra_options))
    if options.time_limit is not None:
        parameters["TimeLimit"] = options.time_limit
    if options.presolve is not None:
        parameters["Presolve"] = int(options.presolve)
    if options.feasibility_tolerance is not None:
        parameters["FeasibilityTol"] = options.feasibility_tolerance
    if options.optimality_tolerance is not None:
        parameters["OptimalityTol"] = options.optimality_tolerance
    if options.relative_mip_gap is not None:
        parameters["MIPGap"] = options.relative_mip_gap
    if options.absolute_mip_gap is not None:
        parameters["MIPGapAbs"] = options.absolute_mip_gap
    if options.node_limit is not None:
        parameters["NodeLimit"] = options.node_limit
    for name, value in parameters.items():
        model.setParam(str(name), value)


def _optimize_attempt(model: Any, gp: Any) -> dict[str, Any]:
    try:
        model.optimize()
    except gp.GurobiError as exc:
        raise RuntimeError(f"Gurobi optimization failed: {exc}") from exc
    raw_status = int(model.Status)
    return {
        "raw_status": raw_status,
        "raw_status_name": _raw_status_name(raw_status, gp),
        "status": _normalized_status(raw_status, gp),
        "runtime": _safe_float_attr(model, "Runtime", gp),
    }


def _prepare_definitive_status_retry(
    model: Any,
    options: SolveParameters,
    *,
    elapsed: float,
) -> None:
    model.setParam("DualReductions", 0)
    time_limit = _effective_time_limit(options)
    if time_limit is not None:
        model.setParam("TimeLimit", max(0.0, time_limit - elapsed))


def _effective_time_limit(options: SolveParameters) -> float | None:
    if options.time_limit is not None:
        return float(options.time_limit)
    for name, value in options.extra_options.items():
        if str(name).lower() == "timelimit":
            return float(value)
    return None


def _normalized_status(raw_status: int, gp: Any) -> str:
    statuses = {
        gp.GRB.OPTIMAL: "optimal",
        gp.GRB.INFEASIBLE: "infeasible",
        gp.GRB.INF_OR_UNBD: "infeasible_or_unbounded",
        gp.GRB.UNBOUNDED: "unbounded",
        gp.GRB.CUTOFF: "cutoff",
        gp.GRB.ITERATION_LIMIT: "iteration_limit",
        gp.GRB.NODE_LIMIT: "node_limit",
        gp.GRB.TIME_LIMIT: "time_limit",
        gp.GRB.SOLUTION_LIMIT: "solution_limit",
        gp.GRB.INTERRUPTED: "interrupted",
        gp.GRB.NUMERIC: "solver_error",
        gp.GRB.SUBOPTIMAL: "suboptimal",
        gp.GRB.INPROGRESS: "in_progress",
        gp.GRB.USER_OBJ_LIMIT: "objective_limit",
    }
    for attribute, status in (
        ("WORK_LIMIT", "work_limit"),
        ("MEM_LIMIT", "memory_limit"),
        ("LOCALLY_OPTIMAL", "locally_optimal"),
        ("LOCALLY_INFEASIBLE", "locally_infeasible"),
    ):
        value = getattr(gp.GRB, attribute, None)
        if value is not None:
            statuses[value] = status
    return statuses.get(raw_status, "unknown")


def _raw_status_name(raw_status: int, gp: Any) -> str:
    for name in (
        "LOADED",
        "OPTIMAL",
        "INFEASIBLE",
        "INF_OR_UNBD",
        "UNBOUNDED",
        "CUTOFF",
        "ITERATION_LIMIT",
        "NODE_LIMIT",
        "TIME_LIMIT",
        "SOLUTION_LIMIT",
        "INTERRUPTED",
        "NUMERIC",
        "SUBOPTIMAL",
        "INPROGRESS",
        "USER_OBJ_LIMIT",
        "WORK_LIMIT",
        "MEM_LIMIT",
        "LOCALLY_OPTIMAL",
        "LOCALLY_INFEASIBLE",
    ):
        if getattr(gp.GRB, name, None) == raw_status:
            return name
    return f"STATUS_{raw_status}"


def _has_solution(model: Any) -> bool:
    try:
        return int(model.SolCount) > 0
    except (AttributeError, TypeError, ValueError):
        return False


def _safe_float_attr(model: Any, name: str, gp: Any) -> float | None:
    try:
        return float(model.getAttr(name))
    except (gp.GurobiError, AttributeError, TypeError, ValueError):
        return None


def _safe_vector_attr(
    model: Any,
    objects: Sequence[Any],
    name: str,
    gp: Any,
) -> np.ndarray | None:
    if not objects:
        return np.asarray([], dtype=float)
    try:
        return np.asarray(model.getAttr(name, list(objects)), dtype=float)
    except (gp.GurobiError, AttributeError, TypeError, ValueError):
        return None


def _integer_array(values: np.ndarray | None) -> np.ndarray | None:
    return None if values is None else values.astype(int)


def _basis_solve_parameters(options: SolveParameters) -> SolveParameters:
    extra_options = {
        str(name): value
        for name, value in options.extra_options.items()
        if str(name).lower() not in {"method", "crossover"}
    }
    extra_options["Method"] = 1
    return SolveParameters(
        time_limit=options.time_limit,
        presolve=options.presolve,
        feasibility_tolerance=options.feasibility_tolerance,
        optimality_tolerance=options.optimality_tolerance,
        relative_mip_gap=options.relative_mip_gap,
        absolute_mip_gap=options.absolute_mip_gap,
        node_limit=options.node_limit,
        extra_options=extra_options,
    )


def _gurobi_version(gp: Any) -> str:
    try:
        return ".".join(str(part) for part in gp.gurobi.version())
    except (AttributeError, TypeError):
        return "unknown"


def _dispose_model(model: Any | None) -> None:
    if model is None:
        return
    try:
        model.dispose()
    except Exception:
        pass
