"""Optional native HiGHS backend for LP and MILP matrix representations."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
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


class HiGHSBackend(SolverBackend):
    """Solve LPs and MILPs through the optional native ``highspy`` package."""

    name = "highs"
    capabilities = SolverCapabilities(
        supports_lp=True,
        supports_mip=True,
        supports_qp=False,
        supports_slacks=True,
        supports_lp_duals=True,
        supports_lp_reduced_costs=True,
        supports_lp_basis_status=True,
        supports_lp_rhs_ranges=True,
        supports_lp_objective_ranges=True,
        supports_warm_start=False,
        supports_reusable_sessions=True,
    )

    def ensure_available(self) -> None:
        _import_highspy()

    def supports(self, representation: object) -> SupportInfo:
        reasons: list[str] = []
        if not isinstance(
            representation,
            LinearMatrixRepresentation,
        ):
            reasons.append(
                "HiGHSBackend requires LinearMatrixRepresentation."
            )
        else:
            capability = (
                "solve_mip" if representation.is_mip else "solve_lp"
            )
            reason = representation.certificate.capability_denial_reason(capability)
            if reason is not None:
                reasons.append(reason)
        return SupportInfo(supported=not reasons, reasons=reasons)

    def solve(self, representation: object, options: SolveParameters | None = None) -> SolveResult:
        self.ensure_supported(representation)
        highspy = _import_highspy()
        solve_options = options or SolveParameters()
        start = perf_counter()
        model = _build_model(highspy, representation, solve_options)
        return _solve_built_model(
            highspy,
            model,
            representation,
            solve_options,
            raw_result=model,
            start_time=start,
        )

    def _create_reusable_session(self, representation: object, options: SolveParameters | None = None):
        self.ensure_supported(representation)
        return _HiGHSLinearSession(representation, options or SolveParameters())

    def _extract_classical_sensitivity(
        self,
        representation: object,
        result: SolveResult,
    ) -> _ClassicalSensitivityData:
        highspy = _import_highspy()
        model = result.raw_result
        if model is None:
            return _ClassicalSensitivityData(
                unavailable_reason="The solve result does not retain a HiGHS model."
            )
        try:
            solution = model.getSolution()
            basis = model.getBasis()
        except (AttributeError, TypeError, ValueError):
            return _ClassicalSensitivityData(
                unavailable_reason="The retained HiGHS model is no longer available."
            )
        reduced_costs = (
            np.asarray(solution.col_dual, dtype=float)
            if bool(solution.dual_valid)
            else None
        )
        if not bool(basis.valid):
            return _ClassicalSensitivityData(
                reduced_costs=reduced_costs,
                basis_unavailable_reason=_highs_basis_unavailable_reason(),
            )
        variable_basis = np.asarray(
            [_highs_variable_basis_code(highspy, status) for status in basis.col_status],
            dtype=int,
        )
        row_basis = np.asarray(
            [0 if status == highspy.HighsBasisStatus.kBasic else -1 for status in basis.row_status],
            dtype=int,
        )
        try:
            status, ranging = model.getRanging()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return _ClassicalSensitivityData(
                reduced_costs=reduced_costs,
                variable_basis_codes=variable_basis,
                row_basis_codes=row_basis,
                basis_unavailable_reason=_highs_basis_unavailable_reason(),
            )
        if status != highspy.HighsStatus.kOk or not bool(ranging.valid):
            return _ClassicalSensitivityData(
                reduced_costs=reduced_costs,
                variable_basis_codes=variable_basis,
                row_basis_codes=row_basis,
                basis_unavailable_reason=_highs_basis_unavailable_reason(),
            )
        n_variables = len(variable_basis)
        return _ClassicalSensitivityData(
            reduced_costs=reduced_costs,
            variable_basis_codes=variable_basis,
            row_basis_codes=row_basis,
            rhs_range_lower=np.asarray(ranging.row_bound_dn.value_, dtype=float),
            rhs_range_upper=np.asarray(ranging.row_bound_up.value_, dtype=float),
            objective_range_lower=np.asarray(
                ranging.col_cost_dn.value_[:n_variables],
                dtype=float,
            ),
            objective_range_upper=np.asarray(
                ranging.col_cost_up.value_[:n_variables],
                dtype=float,
            ),
        )

    def _solve_for_classical_sensitivity_basis(
        self,
        representation: object,
        options: SolveParameters,
    ) -> SolveResult:
        return HiGHSBackend().solve(
            representation,
            _basis_solve_parameters(options),
        )


class _HiGHSLinearSession:
    """One mutable native HiGHS model reused within an LP or MILP batch."""

    def __init__(self, representation: object, options: SolveParameters) -> None:
        self.highspy = _import_highspy()
        self.options = options
        self.original = representation
        self.model = _build_model(self.highspy, representation, options)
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
            self.highspy,
            self.model,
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
            self.model.clear()
            self.closed = True

    def _apply_representation(self, representation: object) -> None:
        _require_ok(self.highspy, self.model.resetOptions(), "reset HiGHS options")
        _apply_options(self.highspy, self.model, self.options)
        column_indexes = np.arange(representation.n_variables, dtype=np.int32)
        lower, upper = _column_bounds(self.highspy, representation)
        _require_ok(
            self.highspy,
            self.model.changeColsCost(
                representation.n_variables,
                column_indexes,
                representation.c,
            ),
            "update HiGHS objective coefficients",
        )
        _require_ok(
            self.highspy,
            self.model.changeObjectiveOffset(representation.objective_constant),
            "update HiGHS objective constant",
        )
        _require_ok(
            self.highspy,
            self.model.changeColsBounds(
                representation.n_variables,
                column_indexes,
                lower,
                upper,
            ),
            "update HiGHS variable bounds",
        )
        _change_integrality(self.highspy, self.model, representation)
        row_lower, row_upper = _row_bounds(self.highspy, representation)
        row_indexes = np.arange(row_lower.size, dtype=np.int32)
        _require_ok(
            self.highspy,
            self.model.changeRowsBounds(
                row_lower.size,
                row_indexes,
                row_lower,
                row_upper,
            ),
            "update HiGHS row bounds",
        )
        _update_model_matrix(
            self.highspy,
            self.model,
            self.current,
            representation,
        )


def _import_highspy():
    try:
        import highspy
    except ImportError as exc:
        raise BackendDependencyError(
            "Native HiGHS is required for the default LP/MILP matrix backend "
            "but highspy is not installed. Reinstall pyoptexplain or pass an "
            "explicit backend."
        ) from exc
    return highspy


def _build_model(highspy: Any, representation: object, options: SolveParameters) -> Any:
    model = highspy.Highs()
    _apply_options(highspy, model, options)
    lower, upper = _column_bounds(highspy, representation)
    empty_starts = np.zeros(representation.n_variables + 1, dtype=np.int32)
    _require_ok(
        highspy,
        model.addCols(
            representation.n_variables,
            representation.c,
            lower,
            upper,
            0,
            empty_starts,
            np.asarray([], dtype=np.int32),
            np.asarray([], dtype=float),
        ),
        "construct HiGHS columns",
    )
    matrix = _combined_csr(representation)
    row_lower, row_upper = _row_bounds(highspy, representation)
    _require_ok(
        highspy,
        model.addRows(
            matrix.shape[0],
            row_lower,
            row_upper,
            matrix.nnz,
            matrix.indptr.astype(np.int32, copy=False),
            matrix.indices.astype(np.int32, copy=False),
            matrix.data,
        ),
        "construct HiGHS rows",
    )
    _change_integrality(highspy, model, representation)
    objective_sense = (
        highspy.ObjSense.kMaximize
        if representation.sense == "max"
        else highspy.ObjSense.kMinimize
    )
    _require_ok(
        highspy,
        model.changeObjectiveSense(objective_sense),
        "set HiGHS objective sense",
    )
    _require_ok(
        highspy,
        model.changeObjectiveOffset(representation.objective_constant),
        "set HiGHS objective constant",
    )
    for index, name in enumerate(representation.variable_names):
        _require_ok(highspy, model.passColName(index, str(name)), "set HiGHS column name")
    for index, name in enumerate(
        [*representation.inequality_names, *representation.equality_names]
    ):
        _require_ok(highspy, model.passRowName(index, str(name)), "set HiGHS row name")
    return model


def _solve_built_model(
    highspy: Any,
    model: Any,
    representation: object,
    options: SolveParameters,
    *,
    raw_result: Any,
    start_time: float | None = None,
) -> SolveResult:
    start = perf_counter() if start_time is None else start_time
    _require_ok(highspy, model.run(), "solve with HiGHS")
    solve_time = perf_counter() - start
    raw_status = model.getModelStatus()
    status = _normalized_status(highspy, raw_status)
    solution = model.getSolution()
    has_values = bool(solution.value_valid)
    is_mip = representation.is_mip
    has_duals = bool(solution.dual_valid) and not is_mip
    x = np.asarray(solution.col_value, dtype=float) if has_values else None
    row_duals = np.asarray(solution.row_dual, dtype=float) if has_duals else None
    column_duals = np.asarray(solution.col_dual, dtype=float) if has_duals else None
    n_ineq = representation.n_inequality_constraints
    inequality_duals = None if row_duals is None else row_duals[:n_ineq]
    equality_duals = None if row_duals is None else row_duals[n_ineq:]
    inequality_activity = _activity(representation.A_ub, x)
    equality_activity = _activity(representation.A_eq, x)
    inequality_slacks = (
        representation.b_ub - inequality_activity
        if representation.b_ub is not None and inequality_activity is not None
        else None
    )
    lower_bound_duals, upper_bound_duals = _bound_duals(
        representation,
        x,
        column_duals,
        tolerance=options.feasibility_tolerance or 1e-7,
    )
    info = model.getInfo()
    objective_value = float(model.getObjectiveValue()) if has_values else None
    message = model.modelStatusToString(raw_status)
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
        solver_name=HiGHSBackend.name,
        solve_time=solve_time,
        best_bound=float(info.mip_dual_bound) if is_mip and has_values else None,
        mip_gap=float(info.mip_gap) if is_mip and has_values else None,
        node_count=int(info.mip_node_count) if is_mip else None,
        raw_result=raw_result,
        message=message,
        metadata={
            "backend": HiGHSBackend.name,
            "representation_kind": representation.representation_kind,
            "variable_names": list(representation.variable_names),
            "inequality_names": list(representation.inequality_names),
            "equality_names": list(representation.equality_names),
            "highs_version": model.version(),
            "raw_status": str(raw_status),
            "raw_status_name": message,
            "basis_valid": bool(model.getBasis().valid),
            "simplex_iteration_count": int(info.simplex_iteration_count),
            "ipm_iteration_count": int(info.ipm_iteration_count),
            "mip_duals_available": False if is_mip else None,
        },
    )


def _apply_options(highspy: Any, model: Any, options: SolveParameters) -> None:
    configured: dict[str, Any] = {"output_flag": False}
    configured.update({str(name): value for name, value in options.extra_options.items()})
    if options.time_limit is not None:
        configured["time_limit"] = options.time_limit
    if options.presolve is not None:
        configured["presolve"] = "on" if options.presolve else "off"
    if options.feasibility_tolerance is not None:
        configured["primal_feasibility_tolerance"] = options.feasibility_tolerance
        configured["dual_feasibility_tolerance"] = options.feasibility_tolerance
    if options.optimality_tolerance is not None:
        configured["ipm_optimality_tolerance"] = options.optimality_tolerance
    if options.relative_mip_gap is not None:
        configured["mip_rel_gap"] = options.relative_mip_gap
    if options.absolute_mip_gap is not None:
        configured["mip_abs_gap"] = options.absolute_mip_gap
    if options.node_limit is not None:
        configured["mip_max_nodes"] = options.node_limit
    for name, value in configured.items():
        _require_ok(
            highspy,
            model.setOptionValue(name, value),
            f"set HiGHS option {name!r}",
        )


def _highs_variable_basis_code(highspy: Any, status: Any) -> int:
    return {
        highspy.HighsBasisStatus.kBasic: 0,
        highspy.HighsBasisStatus.kLower: -1,
        highspy.HighsBasisStatus.kUpper: -2,
        highspy.HighsBasisStatus.kZero: -3,
        highspy.HighsBasisStatus.kNonbasic: -3,
    }[status]


def _change_integrality(highspy: Any, model: Any, representation: object) -> None:
    indexes = np.arange(representation.n_variables, dtype=np.int32)
    integrality = np.asarray(
        [
            highspy.HighsVarType.kContinuous
            if variable_type == "continuous"
            else highspy.HighsVarType.kInteger
            for variable_type in representation.variable_types
        ],
        dtype=object,
    )
    _require_ok(
        highspy,
        model.changeColsIntegrality(
            representation.n_variables,
            indexes,
            integrality,
        ),
        "set HiGHS variable integrality",
    )


def _highs_basis_unavailable_reason() -> str:
    return (
        "The configured HiGHS solve did not produce the simplex basis and "
        "ranging data required for this table. Pass resolve_basis=True to "
        "explicitly run a separate basis-producing solve."
    )


def _basis_solve_parameters(options: SolveParameters) -> SolveParameters:
    extra_options = {
        str(name): value
        for name, value in options.extra_options.items()
        if str(name).lower() not in {"solver", "run_crossover"}
    }
    extra_options["solver"] = "simplex"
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


def _column_bounds(highspy: Any, representation: object) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(
        [
            -highspy.kHighsInf if bound[0] is None else bound[0]
            for bound in representation.bounds
        ],
        dtype=float,
    )
    upper = np.asarray(
        [
            highspy.kHighsInf if bound[1] is None else bound[1]
            for bound in representation.bounds
        ],
        dtype=float,
    )
    return lower, upper


def _row_bounds(highspy: Any, representation: object) -> tuple[np.ndarray, np.ndarray]:
    inequality_count = representation.n_inequality_constraints
    equality_rhs = (
        np.asarray([], dtype=float)
        if representation.b_eq is None
        else representation.b_eq
    )
    row_lower = np.concatenate(
        [
            np.full(inequality_count, -highspy.kHighsInf, dtype=float),
            equality_rhs,
        ]
    )
    row_upper = np.concatenate(
        [
            np.asarray([], dtype=float)
            if representation.b_ub is None
            else representation.b_ub,
            equality_rhs,
        ]
    )
    return row_lower, row_upper


def _combined_csr(representation: object) -> sparse.csr_matrix:
    matrices = [
        matrix
        for matrix in (representation.A_ub, representation.A_eq)
        if matrix is not None
    ]
    if not matrices:
        return sparse.csr_matrix((0, representation.n_variables), dtype=float)
    return sparse.vstack(
        [sparse.csr_matrix(matrix) for matrix in matrices],
        format="csr",
    )


def _update_model_matrix(highspy: Any, model: Any, current: object, target: object) -> None:
    current_matrix = _combined_csr(current)
    target_matrix = _combined_csr(target)
    if _csr_structurally_equal(current_matrix, target_matrix):
        # The constraint matrix is unchanged, which is the common case: right-hand
        # side, objective-coefficient, and bound scenarios touch no matrix
        # coefficient. Skipping the per-solve coefficient diff is what lets a
        # reusable session avoid rebuilding the whole matrix on every solve.
        return
    current_entries = _matrix_entries(current)
    target_entries = _matrix_entries(target)
    for row, column in current_entries.keys() | target_entries.keys():
        current_value = current_entries.get((row, column), 0.0)
        target_value = target_entries.get((row, column), 0.0)
        if current_value != target_value:
            _require_ok(
                highspy,
                model.changeCoeff(row, column, target_value),
                "update HiGHS matrix coefficient",
            )


def _csr_structurally_equal(a: sparse.csr_matrix, b: sparse.csr_matrix) -> bool:
    """True when two combined constraint matrices hold identical coefficients.

    The check canonicalizes both matrices and compares their sparse arrays, which
    is O(nnz) array work rather than the O(nnz) Python-dict construction the
    coefficient diff needs. A false result is conservative: the caller falls back
    to the exact coefficient diff, so correctness never depends on this fast path.
    """
    if a.shape != b.shape:
        return False
    a = a.copy()
    a.sort_indices()
    a.sum_duplicates()
    b = b.copy()
    b.sort_indices()
    b.sum_duplicates()
    return (
        a.nnz == b.nnz
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.data, b.data)
    )


def _matrix_entries(representation: object) -> dict[tuple[int, int], float]:
    matrix = _combined_csr(representation)
    matrix.sum_duplicates()
    coo = matrix.tocoo()
    return {
        (int(row), int(column)): float(value)
        for row, column, value in zip(coo.row, coo.col, coo.data)
        if value != 0.0
    }


def _normalized_status(highspy: Any, raw_status: Any) -> str:
    return {
        highspy.HighsModelStatus.kOptimal: "optimal",
        highspy.HighsModelStatus.kInfeasible: "infeasible",
        highspy.HighsModelStatus.kUnboundedOrInfeasible: "infeasible_or_unbounded",
        highspy.HighsModelStatus.kUnbounded: "unbounded",
        highspy.HighsModelStatus.kObjectiveBound: "objective_limit",
        highspy.HighsModelStatus.kObjectiveTarget: "objective_limit",
        highspy.HighsModelStatus.kTimeLimit: "time_limit",
        highspy.HighsModelStatus.kIterationLimit: "iteration_limit",
        highspy.HighsModelStatus.kSolutionLimit: "solution_limit",
        highspy.HighsModelStatus.kInterrupt: "interrupted",
        highspy.HighsModelStatus.kHighsInterrupt: "interrupted",
        highspy.HighsModelStatus.kMemoryLimit: "memory_limit",
        highspy.HighsModelStatus.kModelEmpty: "optimal",
        highspy.HighsModelStatus.kLoadError: "solver_error",
        highspy.HighsModelStatus.kModelError: "solver_error",
        highspy.HighsModelStatus.kPresolveError: "solver_error",
        highspy.HighsModelStatus.kSolveError: "solver_error",
        highspy.HighsModelStatus.kPostsolveError: "solver_error",
    }.get(raw_status, "unknown")


def _require_ok(highspy: Any, status: Any, action: str) -> None:
    if status == highspy.HighsStatus.kError:
        raise RuntimeError(f"Failed to {action}.")
