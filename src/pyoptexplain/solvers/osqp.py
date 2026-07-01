"""OSQP backend for continuous convex quadratic matrix representations."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.solvers._common import _activity, _named_values
from pyoptexplain.core.solvers import (
    BackendDependencyError,
    SolveParameters,
    SolverBackend,
    SolverCapabilities,
    SupportInfo,
    is_successful_status,
)


class OSQPBackend(SolverBackend):
    """Solve convex-min or concave-max QPs through OSQP."""

    name = "osqp"
    capabilities = SolverCapabilities(
        supports_lp=False,
        supports_qp=True,
        supports_slacks=True,
        supports_qp_duals=True,
        supports_warm_start=True,
        supports_reusable_sessions=True,
    )

    def ensure_available(self) -> None:
        _import_osqp()

    def supports(self, representation: object) -> SupportInfo:
        reasons = []
        if not isinstance(representation, QuadraticMatrixRepresentation):
            reasons.append("OSQPBackend requires QuadraticMatrixRepresentation.")
        elif representation.is_mip:
            reasons.append("OSQPBackend does not support MIQP representations.")
        else:
            denial = representation.certificate.capability_denial_reason("solve_qp")
            if denial is not None:
                reasons.append(denial)
        return SupportInfo(supported=not reasons, reasons=reasons)

    def solve(
        self,
        representation: QuadraticMatrixRepresentation,
        options: SolveParameters | None = None,
    ) -> SolveResult:
        self.ensure_supported(representation)
        osqp = _import_osqp()
        data = _osqp_data(representation)
        model = osqp.OSQP()
        start = perf_counter()
        model.setup(**_solver_data(data), **_osqp_settings(options or SolveParameters()))
        raw = model.solve(raise_error=False)
        solve_time = perf_counter() - start
        return _result_from_raw(
            representation,
            raw,
            data,
            raw_result=raw,
            solve_time=solve_time,
        )

    def _create_reusable_session(
        self,
        representation: QuadraticMatrixRepresentation,
        options: SolveParameters | None = None,
    ):
        self.ensure_supported(representation)
        return _OSQPSession(representation, options or SolveParameters())


class _OSQPSession:
    def __init__(
        self,
        representation: QuadraticMatrixRepresentation,
        options: SolveParameters,
    ) -> None:
        osqp = _import_osqp()
        self.original = representation
        self.current = representation
        self.options = options
        self.data = _osqp_data(representation)
        self.model = osqp.OSQP()
        self.model.setup(**_solver_data(self.data), **_osqp_settings(options))
        self.solve_count = 0
        self.closed = False

    def incompatibility_reason(
        self,
        representation: QuadraticMatrixRepresentation,
        candidate: dict[str, Any] | None = None,
    ) -> str | None:
        if not isinstance(representation, QuadraticMatrixRepresentation):
            return "representation_kind_changed"
        if representation.n_variables != self.original.n_variables:
            return "variable_count_changed"
        if representation.n_inequality_constraints != self.original.n_inequality_constraints:
            return "inequality_row_count_changed"
        if representation.n_equality_constraints != self.original.n_equality_constraints:
            return "equality_row_count_changed"
        if representation.sense != self.original.sense:
            return "objective_sense_changed"
        if candidate is None:
            candidate = _osqp_data(representation)
        if not _same_pattern(self.data["P"], candidate["P"]):
            return "quadratic_sparsity_changed"
        if not _same_pattern(self.data["A"], candidate["A"]):
            return "constraint_sparsity_changed"
        return None

    def _changed_components(self, candidate: dict[str, Any]) -> dict[str, Any]:
        # Push only the components a scenario actually changed. Pushing ``Px``/``Ax``
        # forces an OSQP KKT refactorization, so for RHS/bound/objective scenarios
        # (which leave the matrices untouched) only ``q``/``l``/``u`` are updated and
        # the warm-started factorization is reused. The P/A patterns are
        # session-invariant (compatibility-checked), so comparing ``.data`` suffices.
        updates: dict[str, Any] = {}
        if not np.array_equal(candidate["q"], self.data["q"]):
            updates["q"] = candidate["q"]
        if not np.array_equal(candidate["l"], self.data["l"]):
            updates["l"] = candidate["l"]
        if not np.array_equal(candidate["u"], self.data["u"]):
            updates["u"] = candidate["u"]
        if not np.array_equal(candidate["P"].data, self.data["P"].data):
            updates["Px"] = candidate["P"].data
        if not np.array_equal(candidate["A"].data, self.data["A"].data):
            updates["Ax"] = candidate["A"].data
        return updates

    def solve(self, representation: QuadraticMatrixRepresentation) -> SolveResult:
        candidate = _osqp_data(representation)
        reason = self.incompatibility_reason(representation, candidate)
        if reason is not None:
            raise ValueError(f"Representation is not reusable-session compatible: {reason}.")
        start = perf_counter()
        updates = self._changed_components(candidate)
        if updates:
            self.model.update(**updates)
        raw = self.model.solve(raise_error=False)
        result = _result_from_raw(
            representation,
            raw,
            candidate,
            raw_result=None,
            solve_time=perf_counter() - start,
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
        self.data = candidate
        self.solve_count += 1
        return result

    def close(self) -> None:
        self.closed = True


def _import_osqp():
    try:
        import osqp
    except ImportError as exc:
        raise BackendDependencyError(
            "OSQP is required for the default continuous QP matrix backend but "
            "osqp is not installed. Reinstall pyoptexplain or pass an explicit "
            "backend."
        ) from exc
    return osqp


def _osqp_data(representation: QuadraticMatrixRepresentation) -> dict[str, Any]:
    sign = -1.0 if representation.sense == "max" else 1.0
    P = sparse.triu(
        sparse.csc_matrix(sign * representation.Q, dtype=float),
        format="csc",
    )
    rows = []
    lower = []
    upper = []
    row_kinds: list[tuple[str, int]] = []
    if representation.A_ub is not None:
        rows.append(sparse.csc_matrix(representation.A_ub))
        lower.extend([-np.inf] * representation.n_inequality_constraints)
        upper.extend(representation.b_ub.tolist())
        row_kinds.extend(
            ("ineq", index)
            for index in range(representation.n_inequality_constraints)
        )
    if representation.A_eq is not None:
        rows.append(sparse.csc_matrix(representation.A_eq))
        lower.extend(representation.b_eq.tolist())
        upper.extend(representation.b_eq.tolist())
        row_kinds.extend(
            ("eq", index) for index in range(representation.n_equality_constraints)
        )
    # Box bounds become identity rows. Build them as one sparse block instead of
    # one tiny matrix per bound (that per-bound construction + vstack dominated the
    # per-solve data cost). Lower-bound rows are grouped before upper-bound rows;
    # ``_row_kinds`` stays position-aligned with ``A`` so dual mapping is unchanged.
    bound_columns: list[int] = []
    for index, (bound_lower, _) in enumerate(representation.bounds):
        if bound_lower is not None:
            bound_columns.append(index)
            lower.append(bound_lower)
            upper.append(np.inf)
            row_kinds.append(("lower", index))
    for index, (_, bound_upper) in enumerate(representation.bounds):
        if bound_upper is not None:
            bound_columns.append(index)
            lower.append(-np.inf)
            upper.append(bound_upper)
            row_kinds.append(("upper", index))
    if bound_columns:
        count = len(bound_columns)
        rows.append(
            sparse.csc_matrix(
                (np.ones(count), (np.arange(count), np.asarray(bound_columns, dtype=int))),
                shape=(count, representation.n_variables),
            )
        )
    A = (
        sparse.vstack(rows, format="csc")
        if rows
        else sparse.csc_matrix((0, representation.n_variables), dtype=float)
    )
    A.sort_indices()
    P.sort_indices()
    return {
        "P": P,
        "q": sign * representation.c,
        "A": A,
        "l": np.asarray(lower, dtype=float),
        "u": np.asarray(upper, dtype=float),
        "_objective_sign": sign,
        "_row_kinds": row_kinds,
    }


def _osqp_settings(options: SolveParameters) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "verbose": False,
        "eps_abs": 1e-7,
        "eps_rel": 1e-7,
        "polishing": False,
    }
    settings.update({str(name): value for name, value in options.extra_options.items()})
    if options.time_limit is not None:
        settings["time_limit"] = options.time_limit
    if options.feasibility_tolerance is not None:
        settings["eps_abs"] = options.feasibility_tolerance
    if options.optimality_tolerance is not None:
        settings["eps_rel"] = options.optimality_tolerance
    return settings


def _solver_data(data: dict[str, Any]) -> dict[str, Any]:
    return {name: data[name] for name in ("P", "q", "A", "l", "u")}


def _result_from_raw(
    representation: QuadraticMatrixRepresentation,
    raw: Any,
    data: dict[str, Any],
    *,
    raw_result: Any,
    solve_time: float,
) -> SolveResult:
    status = _normalized_status(str(raw.info.status))
    success = is_successful_status(status)
    x = np.asarray(raw.x, dtype=float) if raw.x is not None and success else None
    y = np.asarray(raw.y, dtype=float) if raw.y is not None and success else None
    sign = float(data["_objective_sign"])
    objective_value = (
        float(sign * raw.info.obj_val + representation.objective_constant)
        if success and np.isfinite(raw.info.obj_val)
        else None
    )
    inequality_activity = _activity(representation.A_ub, x)
    equality_activity = _activity(representation.A_eq, x)
    inequality_slack = (
        representation.b_ub - inequality_activity
        if representation.b_ub is not None and inequality_activity is not None
        else None
    )
    constraint_duals: dict[str, float] = {}
    lower_duals: dict[str, float] = {}
    upper_duals: dict[str, float] = {}
    if y is not None:
        for position, (kind, index) in enumerate(data["_row_kinds"]):
            dual = float(-sign * y[position])
            if kind == "ineq":
                constraint_duals[representation.inequality_names[index]] = dual
            elif kind == "eq":
                constraint_duals[representation.equality_names[index]] = dual
            elif kind == "lower":
                lower_duals[representation.variable_names[index]] = dual
            else:
                upper_duals[representation.variable_names[index]] = dual
    return SolveResult(
        status=status,
        success=success,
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
            inequality_slack,
        ),
        constraint_duals=constraint_duals,
        lower_bound_duals=lower_duals,
        upper_bound_duals=upper_duals,
        solver_name=OSQPBackend.name,
        solve_time=solve_time,
        raw_result=raw_result,
        message=str(raw.info.status),
        metadata={
            "backend": OSQPBackend.name,
            "representation_kind": representation.representation_kind,
            "variable_names": list(representation.variable_names),
            "inequality_names": list(representation.inequality_names),
            "equality_names": list(representation.equality_names),
            "raw_status": str(raw.info.status),
            "raw_status_val": int(raw.info.status_val),
            "iterations": int(raw.info.iter),
            "solver_run_time": float(raw.info.run_time),
        },
    )


def _normalized_status(status: str) -> str:
    normalized = status.lower()
    if normalized == "solved":
        return "optimal"
    if normalized == "solved inaccurate":
        return "optimal_inaccurate"
    if "primal infeasible" in normalized:
        return "infeasible"
    if "dual infeasible" in normalized:
        return "unbounded"
    if "maximum iterations" in normalized:
        return "iteration_limit"
    if "time limit" in normalized:
        return "time_limit"
    if "non convex" in normalized:
        return "solver_error"
    if "interrupted" in normalized:
        return "interrupted"
    return "unknown"


def _same_pattern(left: sparse.csc_matrix, right: sparse.csc_matrix) -> bool:
    return (
        left.shape == right.shape
        and np.array_equal(left.indptr, right.indptr)
        and np.array_equal(left.indices, right.indices)
    )
