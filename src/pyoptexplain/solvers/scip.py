"""Optional SCIP backend for linear and quadratic matrix representations."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse

from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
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


class SCIPBackend(SolverBackend):
    """Solve LPs, MILPs, QPs, and MIQPs through optional PySCIPOpt."""

    name = "scip"
    capabilities = SolverCapabilities(
        supports_lp=True,
        supports_qp=True,
        supports_mip=True,
        supports_miqp=True,
        supports_slacks=True,
        supports_warm_start=False,
        supports_reusable_sessions=False,
    )

    def ensure_available(self) -> None:
        _import_pyscipopt()

    def supports(self, representation: object) -> SupportInfo:
        reasons: list[str] = []
        if not isinstance(
            representation,
            (LinearMatrixRepresentation, QuadraticMatrixRepresentation),
        ):
            reasons.append(
                "SCIPBackend requires LinearMatrixRepresentation or "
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
        pyscipopt = _import_pyscipopt()
        solve_options = options or SolveParameters()
        model, variables = _build_model(pyscipopt, representation, solve_options)
        start = perf_counter()
        try:
            model.optimize()
        except Exception as exc:
            raise RuntimeError(f"SCIP optimization failed: {exc}") from exc
        solve_time = perf_counter() - start
        return _result_from_model(
            pyscipopt,
            model,
            variables,
            representation,
            solve_time=solve_time,
        )


def _import_pyscipopt():
    try:
        import pyscipopt
    except ImportError as exc:
        raise BackendDependencyError(
            "SCIP/PySCIPOpt is required for the default open-source MIQP matrix "
            "backend. Install pyoptexplain[scip] or pass GurobiBackend() or "
            "CPLEXBackend() explicitly."
        ) from exc
    return pyscipopt


def _build_model(
    pyscipopt: Any,
    representation: object,
    options: SolveParameters,
) -> tuple[Any, list[Any]]:
    model = pyscipopt.Model()
    model.hideOutput()
    _apply_parameters(model, options)
    variables = [
        model.addVar(
            name=str(name),
            vtype={"continuous": "C", "integer": "I", "binary": "B"}[variable_type],
            lb=_scip_bound(model, lower, lower=True),
            ub=_scip_bound(model, upper, lower=False),
        )
        for name, variable_type, (lower, upper) in zip(
            representation.variable_names,
            representation.variable_types,
            representation.bounds,
        )
    ]
    _add_linear_rows(
        pyscipopt,
        model,
        variables,
        representation.A_ub,
        representation.b_ub,
        representation.inequality_names,
        equality=False,
    )
    _add_linear_rows(
        pyscipopt,
        model,
        variables,
        representation.A_eq,
        representation.b_eq,
        representation.equality_names,
        equality=True,
    )
    objective = _linear_expression(pyscipopt, representation.c, variables)
    if isinstance(representation, QuadraticMatrixRepresentation):
        objective += _quadratic_expression(
            pyscipopt,
            representation.Q,
            variables,
        )
        objective_variable = model.addVar(
            name="_pyoptexplain_quadratic_objective",
            vtype="C",
            lb=-model.infinity(),
            ub=model.infinity(),
        )
        if representation.sense == "min":
            model.addCons(objective_variable >= objective)
        else:
            model.addCons(objective_variable <= objective)
        objective = objective_variable
    objective += float(representation.objective_constant)
    model.setObjective(
        objective,
        sense="minimize" if representation.sense == "min" else "maximize",
    )
    return model, variables


def _add_linear_rows(
    pyscipopt: Any,
    model: Any,
    variables: list[Any],
    matrix: Any | None,
    rhs: np.ndarray | None,
    names: list[str],
    *,
    equality: bool,
) -> None:
    if matrix is None or rhs is None:
        return
    normalized = sparse.csr_matrix(matrix)
    for row, name in enumerate(names):
        start, end = normalized.indptr[row : row + 2]
        expression = pyscipopt.quicksum(
            float(value) * variables[int(column)]
            for column, value in zip(
                normalized.indices[start:end],
                normalized.data[start:end],
            )
        )
        if equality:
            constraint = expression == float(rhs[row])
        else:
            # A deactivated inequality block frees its rows with a ``+inf`` RHS;
            # SCIP expects its own infinity sentinel. No-op for finite values.
            bound = float(rhs[row])
            constraint = expression <= (model.infinity() if bound == np.inf else bound)
        model.addCons(constraint, name=str(name))


def _linear_expression(pyscipopt: Any, coefficients: Any, variables: list[Any]) -> Any:
    return pyscipopt.quicksum(
        float(value) * variable
        for value, variable in zip(coefficients, variables)
        if value != 0.0
    )


def _quadratic_expression(pyscipopt: Any, matrix: Any, variables: list[Any]) -> Any:
    coo = sparse.coo_matrix(matrix)
    return pyscipopt.quicksum(
        0.5 * float(value) * variables[int(row)] * variables[int(column)]
        for row, column, value in zip(coo.row, coo.col, coo.data)
        if value != 0.0
    )


def _apply_parameters(model: Any, options: SolveParameters) -> None:
    if options.time_limit is not None:
        model.setRealParam("limits/time", float(options.time_limit))
    if options.presolve is not None:
        model.setIntParam("presolving/maxrounds", -1 if options.presolve else 0)
    if options.feasibility_tolerance is not None:
        model.setRealParam("numerics/feastol", float(options.feasibility_tolerance))
    if options.optimality_tolerance is not None:
        model.setRealParam("numerics/dualfeastol", float(options.optimality_tolerance))
    if options.relative_mip_gap is not None:
        model.setRealParam("limits/gap", float(options.relative_mip_gap))
    if options.absolute_mip_gap is not None:
        model.setRealParam("limits/absgap", float(options.absolute_mip_gap))
    if options.node_limit is not None:
        model.setLongintParam("limits/nodes", int(options.node_limit))
    for name, value in options.extra_options.items():
        model.setParam(str(name), value)


def _result_from_model(
    pyscipopt: Any,
    model: Any,
    variables: list[Any],
    representation: object,
    *,
    solve_time: float,
) -> SolveResult:
    raw_status = str(model.getStatus())
    status = _normalized_status(raw_status)
    solution = model.getBestSol()
    has_solution = solution is not None and status not in {
        "infeasible",
        "unbounded",
        "infeasible_or_unbounded",
        "solver_error",
    }
    x = (
        np.asarray([model.getSolVal(solution, variable) for variable in variables], dtype=float)
        if has_solution
        else None
    )
    objective_value = float(model.getObjVal()) if has_solution else None
    inequality_activity = _activity(representation.A_ub, x)
    equality_activity = _activity(representation.A_eq, x)
    inequality_slack = (
        representation.b_ub - inequality_activity
        if representation.b_ub is not None and inequality_activity is not None
        else None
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
        constraint_duals={},
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name=SCIPBackend.name,
        solve_time=_safe_float(model.getSolvingTime, fallback=solve_time),
        best_bound=_safe_float(model.getDualbound) if representation.is_mip else None,
        mip_gap=_safe_float(model.getGap) if representation.is_mip and has_solution else None,
        node_count=_safe_int(model.getNNodes) if representation.is_mip else None,
        raw_result=model,
        message=f"SCIP status: {raw_status}",
        metadata={
            "backend": SCIPBackend.name,
            "representation_kind": representation.representation_kind,
            "variable_names": list(representation.variable_names),
            "inequality_names": list(representation.inequality_names),
            "equality_names": list(representation.equality_names),
            "raw_status": raw_status,
            "scip_version": _scip_version(pyscipopt),
            "quadratic_objective_encoding": (
                "epigraph_or_hypograph_constraint"
                if isinstance(representation, QuadraticMatrixRepresentation)
                else None
            ),
            "mip_duals_available": False if representation.is_mip else None,
        },
    )


def _solve_capability(representation: object) -> str:
    if isinstance(representation, QuadraticMatrixRepresentation):
        return "solve_miqp" if representation.is_mip else "solve_qp"
    return "solve_mip" if representation.is_mip else "solve_lp"


def _normalized_status(status: str) -> str:
    normalized = status.lower().replace(" ", "")
    return {
        "optimal": "optimal",
        "infeasible": "infeasible",
        "unbounded": "unbounded",
        "inforunbd": "infeasible_or_unbounded",
        "timelimit": "time_limit",
        "nodelimit": "node_limit",
        "gaplimit": "gap_limit",
        "memlimit": "memory_limit",
        "userinterrupt": "interrupted",
        "sollimit": "solution_limit",
        "bestsollimit": "solution_limit",
        "stallnodelimit": "node_limit",
    }.get(normalized, "unknown")


def _scip_bound(model: Any, value: float | None, *, lower: bool) -> float:
    if value is not None:
        return float(value)
    return -model.infinity() if lower else model.infinity()


def _safe_float(callable_: Any, *, fallback: float | None = None) -> float | None:
    try:
        value = float(callable_())
        return value if np.isfinite(value) else fallback
    except Exception:
        return fallback


def _safe_int(callable_: Any) -> int | None:
    value = _safe_float(callable_)
    return None if value is None else int(value)


def _scip_version(pyscipopt: Any) -> str:
    return str(getattr(pyscipopt, "__version__", "unknown"))
