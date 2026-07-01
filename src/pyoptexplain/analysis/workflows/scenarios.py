"""Scenario execution and comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pyoptexplain.analysis.workflows.batch import (
    execution_provenance,
    mark_native_reuse,
    solve_matrix_batch,
)
from pyoptexplain.analysis.experiments import (
    ChangeRHS,
    RelaxConstraint,
    RelaxIntegrality,
    RemoveConstraint,
)
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.changes import (
    ChangeObjectiveCoefficient,
    ChangeVariableBounds,
    ScaleQuadraticDiagonal,
    ScaleQuadraticObjective,
    ScenarioCase,
    SetObjectiveCoefficient,
    SetParameter,
    SetVariableBounds,
)
from pyoptexplain.representations.cplex_scenario import CplexScenarioRepresentation
from pyoptexplain.representations.cvxpy_scenario import CvxpyScenarioRepresentation
from pyoptexplain.representations.gurobi_scenario import GurobiScenarioRepresentation
from pyoptexplain.representations.matrix_scenario import (
    LinearMatrixScenarioRepresentation,
    QuadraticMatrixScenarioRepresentation,
)
from pyoptexplain.representations.pyomo_scenario import PyomoScenarioRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.core.solvers import SolveParameters, SolverBackend

SCENARIO_COLUMNS = [
    "scenario",
    "representation_kind",
    "certificate_status",
    "certificate_source",
    "transformation_count",
    "scenario_changes",
    "status",
    "success",
    "objective_value",
    "objective_change",
    "best_bound",
    "mip_gap",
    "node_count",
    "solver_name",
    "solve_time",
    "message",
    "execution_mode",
    "session_reused",
    "session_solver_state_reuse",
    "session_fallback_reason",
    "native_reuse_scope",
    "cvxpy_is_dpp",
    "cvxpy_dpp_reuse_status",
    "cvxpy_compilation_time",
    "warm_start_requested",
    "solver_state_reuse",
    "pyomo_solver_interface",
    "pyomo_persistent_solver_eligible",
    "pyomo_native_solver_model_update",
]


@dataclass(frozen=True)
class ScenarioExecution:
    """One solved scenario with the representation used for reporting."""

    name: str
    case: ScenarioCase
    representation: Any
    result: SolveResult
    parameter_values: Mapping[str, Any] | None = None


def run_scenarios(
    representation: Any,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None = None,
    backend: SolverBackend | None = None,
    reuse_sessions: bool = True,
) -> pd.DataFrame:
    """Run named typed scenarios and return one comparison row per case.

    Matrix scenarios derive certified representations and use the shared batch
    executor. CVXPY scenarios mutate registered parameters on the same
    ``Problem`` object and restore their baseline values afterward. Native
    Gurobi scenarios similarly restore registered model attributes.
    """
    executions = execute_scenarios(
        representation,
        scenarios,
        options=options,
        backend=backend,
        reuse_sessions=reuse_sessions,
    )
    baseline_objective = (
        _finite_successful_objective(executions[0].result) if executions else None
    )
    return _scenario_frame(
        [
            _scenario_result_row(
                scenario_name=execution.name,
                case=execution.case,
                representation=execution.representation,
                result=execution.result,
                baseline_objective=baseline_objective,
                parameter_values=execution.parameter_values,
            )
            for execution in executions
        ]
    )


def execute_scenarios(
    representation: Any,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None = None,
    backend: SolverBackend | None = None,
    reuse_sessions: bool = True,
) -> list[ScenarioExecution]:
    """Execute named scenarios and retain normalized solve records."""
    if isinstance(
        representation,
        (
            LinearMatrixScenarioRepresentation,
            QuadraticMatrixScenarioRepresentation,
        ),
    ):
        return _execute_linear_scenarios(
            representation,
            scenarios,
            options=options,
            backend=backend,
            reuse_sessions=reuse_sessions,
        )
    if isinstance(representation, CvxpyScenarioRepresentation):
        return _execute_cvxpy_scenarios(
            representation,
            scenarios,
            options=options,
        )
    if isinstance(representation, GurobiScenarioRepresentation):
        return _execute_gurobi_scenarios(
            representation,
            scenarios,
            options=options,
        )
    if isinstance(representation, PyomoScenarioRepresentation):
        return _execute_pyomo_scenarios(
            representation,
            scenarios,
            options=options,
        )
    if isinstance(representation, CplexScenarioRepresentation):
        return _execute_cplex_scenarios(
            representation,
            scenarios,
            options=options,
        )
    raise ValueError(
        f"{type(representation).__name__} does not support scenario analysis."
    )


def _execute_linear_scenarios(
    representation: Any,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None,
    backend: SolverBackend | None,
    reuse_sessions: bool,
) -> list[ScenarioExecution]:
    _require_scenario_capability(representation, label="Matrix")
    prepared = _prepare_linear_scenarios(representation, scenarios)
    results = solve_matrix_batch(
        representation,
        [scenario_representation for _, _, scenario_representation in prepared],
        backend=backend,
        options=options,
        reuse_sessions=reuse_sessions,
    )
    return [
        ScenarioExecution(
            name=scenario_name,
            case=case,
            representation=scenario_representation,
            result=result,
        )
        for (scenario_name, case, scenario_representation), result in zip(
            prepared, results
        )
    ]


def _prepare_linear_scenarios(
    representation: Any,
    scenarios: Mapping[str, ScenarioCase],
) -> list[tuple[str, ScenarioCase, Any]]:
    lean = hasattr(representation, "can_lean")
    promote = getattr(type(representation), "from_matrix", None)
    prepared = []
    for scenario_name, case in _validate_scenario_cases(scenarios):
        if lean and representation.can_lean(case.changes):
            # Structured scenario rep: clone and update only the changed arrays,
            # skipping the per-case certificate rebuild and re-validation.
            scenario_representation = representation.lean_derive(case.changes)
        else:
            scenario_representation = representation
            for change in case.changes:
                scenario_representation = _apply_matrix_change(
                    scenario_representation, change, scenario_name
                )
            if promote is not None and type(scenario_representation) is not type(representation):
                # The generic derivation downgrades to the base matrix type;
                # re-promote so the reusable session sees a single representation
                # type (genuine structural changes still trip the row-count check)
                # and the reported kind stays consistent across lean/fallback cases.
                scenario_representation = promote(scenario_representation)
        prepared.append((scenario_name, case, scenario_representation))
    return prepared


def _apply_matrix_change(representation: Any, change: Any, scenario_name: str) -> Any:
    if isinstance(change, (ChangeRHS, RelaxConstraint, RemoveConstraint, RelaxIntegrality)):
        return change.apply(representation)
    if isinstance(change, SetObjectiveCoefficient):
        return representation.with_objective_coefficient(
            change.variable_name, value=change.value
        )
    if isinstance(change, ChangeObjectiveCoefficient):
        return representation.with_objective_coefficient(
            change.variable_name, delta=change.delta
        )
    if isinstance(change, SetVariableBounds):
        return representation.with_variable_bounds(
            change.variable_name, lower=change.lower, upper=change.upper
        )
    if isinstance(change, ChangeVariableBounds):
        return representation.with_changed_variable_bounds(
            change.variable_name,
            lower_delta=change.lower_delta,
            upper_delta=change.upper_delta,
        )
    if isinstance(change, ScaleQuadraticObjective):
        return _require_quadratic(representation, change, scenario_name).with_scaled_quadratic_objective(
            change.factor
        )
    if isinstance(change, ScaleQuadraticDiagonal):
        return _require_quadratic(representation, change, scenario_name).with_scaled_quadratic_diagonal(
            change.factor
        )
    raise ValueError(
        f"Matrix scenario {scenario_name!r} does not support change type "
        f"{type(change).__name__!r}; expected ChangeRHS, RelaxConstraint, "
        "RemoveConstraint, RelaxIntegrality, SetObjectiveCoefficient, "
        "ChangeObjectiveCoefficient, SetVariableBounds, ChangeVariableBounds, "
        "ScaleQuadraticObjective, or ScaleQuadraticDiagonal."
    )


def _require_quadratic(representation: Any, change: Any, scenario_name: str) -> Any:
    if not isinstance(representation, QuadraticMatrixRepresentation):
        raise ValueError(
            f"Matrix scenario {scenario_name!r} change {type(change).__name__!r} "
            "requires a quadratic representation."
        )
    return representation


def _execute_cvxpy_scenarios(
    representation: CvxpyScenarioRepresentation,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None,
) -> list[ScenarioExecution]:
    _require_scenario_capability(representation, label="CVXPY")
    baseline_values = representation._snapshot_parameters()
    prepared = _prepare_cvxpy_scenarios(
        representation,
        scenarios,
        baseline_values,
    )
    executions = []
    try:
        for scenario_name, case, parameter_values, removed_names in prepared:
            representation._restore_parameters(baseline_values)
            if removed_names:
                # Rebuild fallback: drop each removed block by rebuilding the
                # problem without it, then solve. Shared variables/parameters mean
                # the case's parameter assignments still apply to the new problem.
                target = representation
                for name in removed_names:
                    target = target.with_removed_block(name)
                result = target.solve(
                    parameter_values=parameter_values, options=options
                )
            else:
                target = representation
                result = mark_native_reuse(
                    representation.solve(
                        parameter_values=parameter_values,
                        options=options,
                    ),
                    scope="cvxpy_problem_object",
                )
            executions.append(
                ScenarioExecution(
                    name=scenario_name,
                    case=case,
                    representation=target,
                    parameter_values=target._current_parameters(),
                    result=result,
                )
            )
    finally:
        representation._restore_parameters(baseline_values)
    return executions


def _prepare_cvxpy_scenarios(
    representation: CvxpyScenarioRepresentation,
    scenarios: Mapping[str, ScenarioCase],
    baseline_values: Mapping[str, Any],
) -> list[tuple[str, ScenarioCase, dict[str, Any], list[str]]]:
    known = set(representation.parameters)
    known_constraints = set(representation.constraints)
    prepared = []
    for scenario_name, case in _validate_scenario_cases(scenarios):
        assignments: dict[str, Any] = {}
        removed: list[str] = []
        for change in case.changes:
            if isinstance(change, SetParameter):
                name = str(change.name)
                if name in assignments:
                    raise ValueError(
                        f"CVXPY scenario {scenario_name!r} assigns parameter "
                        f"{name!r} more than once."
                    )
                assignments[name] = change.value
            elif isinstance(change, RemoveConstraint):
                name = str(change.constraint_name)
                if name not in known_constraints:
                    raise KeyError(f"Unknown CVXPY constraint name: {name}")
                if name in removed:
                    raise ValueError(
                        f"CVXPY scenario {scenario_name!r} removes constraint "
                        f"{name!r} more than once."
                    )
                removed.append(name)
            else:
                raise ValueError(
                    f"CVXPY scenario {scenario_name!r} does not support change "
                    f"type {type(change).__name__!r}; expected SetParameter or "
                    "RemoveConstraint."
                )
        unknown = sorted(set(assignments) - known)
        if unknown:
            raise KeyError(f"Unknown CVXPY parameter name(s): {', '.join(unknown)}")
        missing = sorted(
            name
            for name, baseline in baseline_values.items()
            if baseline is None and name not in assignments
        )
        if missing:
            raise ValueError(
                f"Scenario {scenario_name!r} must provide parameter value(s) "
                f"with no baseline: {', '.join(missing)}."
            )
        prepared.append((scenario_name, case, assignments, removed))

    try:
        for _, _, assignments, _ in prepared:
            representation._restore_parameters(baseline_values)
            representation._assign_parameters(assignments)
    finally:
        representation._restore_parameters(baseline_values)
    return prepared


def _execute_gurobi_scenarios(
    representation: GurobiScenarioRepresentation,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None,
) -> list[ScenarioExecution]:
    return _execute_native_scenarios(
        representation, scenarios, options=options, label="Gurobi"
    )


def _execute_native_scenarios(
    representation: Any,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None,
    label: str,
    reuse_scope: str | None = None,
) -> list[ScenarioExecution]:
    """Run native (Gurobi/CPLEX) scenarios over one reused live model.

    Each case mutates the live model in place and is reversed from the baseline
    snapshot. A case whose ``RemoveConstraint`` cannot be freed in place (an
    equality, SOS, general or (for CPLEX) quadratic block) is routed through the
    rebuild fallback: the live model is reset to baseline, a fresh scenario
    representation is built on a copied, ablated model, the case's other changes
    are applied there, and the discarded copy keeps the live baseline intact.
    """
    _require_scenario_capability(representation, label=label)
    normalized = _validate_scenario_cases(scenarios)
    baseline = representation._snapshot_state()
    for _, case in normalized:
        representation._validate_changes(case.changes, baseline)

    executions = []
    try:
        for scenario_name, case in normalized:
            rebuild_names = representation._rebuild_constraint_names(case.changes)
            if rebuild_names:
                target, result = _solve_native_rebuild_case(
                    representation,
                    case,
                    rebuild_names,
                    baseline,
                    options=options,
                )
            else:
                representation._apply_changes(case.changes, baseline)
                target = representation
                result = mark_native_reuse(
                    representation.solve(options=options), scope=reuse_scope
                )
            executions.append(
                ScenarioExecution(
                    name=scenario_name,
                    case=case,
                    representation=target,
                    result=result,
                )
            )
    finally:
        representation._restore_state(baseline)
    return executions


def _solve_native_rebuild_case(
    representation: Any,
    case: ScenarioCase,
    rebuild_names: Sequence[str],
    baseline: Mapping[str, Any],
    *,
    options: SolveParameters | None,
) -> tuple[Any, SolveResult]:
    # Reset the live model so the ablation callback copies a clean baseline, then
    # drop each rebuild-bound block structurally and apply the case's remaining
    # (in-place) changes to the discarded copy. The live model stays at baseline.
    representation._restore_state(baseline)
    removed = set(rebuild_names)
    ablated = representation
    for name in rebuild_names:
        ablated = ablated.with_removed_block(name)
    # Drop every change targeting a rebuilt block (the RemoveConstraint itself and
    # any redundant edit to the same block): the block is gone from the ablated
    # rep, so removal subsumes it. Other changes apply in place on the ablated rep.
    remaining = [
        change
        for change in case.changes
        if str(getattr(change, "constraint_name", "")) not in removed
    ]
    ablated_baseline = ablated._snapshot_state()
    ablated._validate_changes(remaining, ablated_baseline)
    ablated._apply_changes(remaining, ablated_baseline)
    return ablated, ablated.solve(options=options)


def _execute_pyomo_scenarios(
    representation: PyomoScenarioRepresentation,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None,
) -> list[ScenarioExecution]:
    _require_scenario_capability(representation, label="Pyomo")
    normalized = _validate_scenario_cases(scenarios)
    baseline = representation._snapshot_state()
    for _, case in normalized:
        representation._validate_changes(case.changes, baseline)

    executions = []
    try:
        for scenario_name, case in normalized:
            representation._apply_changes(case.changes, baseline)
            result = mark_native_reuse(
                representation.solve(options=options),
                scope="pyomo_model_object",
            )
            executions.append(
                ScenarioExecution(
                    name=scenario_name,
                    case=case,
                    representation=representation,
                    parameter_values=representation._current_parameters(),
                    result=result,
                )
            )
    finally:
        representation._restore_state(baseline)
    return executions


def _execute_cplex_scenarios(
    representation: CplexScenarioRepresentation,
    scenarios: Mapping[str, ScenarioCase],
    *,
    options: SolveParameters | None,
) -> list[ScenarioExecution]:
    return _execute_native_scenarios(
        representation,
        scenarios,
        options=options,
        label="CPLEX",
        reuse_scope="cplex_model_object",
    )


def _require_scenario_capability(representation: Any, *, label: str) -> None:
    denial = representation.certificate.capability_denial_reason("scenario_analysis")
    if denial is not None:
        raise ValueError(f"{label} scenario analysis is unavailable: {denial}")


def _validate_scenario_cases(
    scenarios: Mapping[str, ScenarioCase],
) -> list[tuple[str, ScenarioCase]]:
    if not isinstance(scenarios, Mapping):
        raise TypeError("scenarios must be a mapping of names to ScenarioCase objects.")
    normalized = []
    for name, case in scenarios.items():
        if not isinstance(case, ScenarioCase):
            raise TypeError(
                f"Scenario {name!r} must be a ScenarioCase; got "
                f"{type(case).__name__}."
            )
        normalized.append((str(name), case))
    return normalized


def _scenario_result_row(
    *,
    scenario_name: str,
    case: ScenarioCase,
    representation: Any,
    result: SolveResult,
    baseline_objective: float | None,
    parameter_values: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    certificate = representation.certificate
    metadata = dict(certificate.metadata)
    row = {
        "scenario": scenario_name,
        "representation_kind": representation.representation_kind,
        "certificate_status": certificate.status,
        "certificate_source": certificate.source,
        "transformation_count": len(metadata.get("transformation_history", ())),
        "scenario_changes": case.descriptions(),
        "status": result.status,
        "success": result.success,
        "objective_value": result.objective_value,
        "objective_change": _objective_change(
            _finite_successful_objective(result),
            baseline_objective,
        ),
        "best_bound": result.best_bound,
        "mip_gap": result.mip_gap,
        "node_count": result.node_count,
        "solver_name": result.solver_name,
        "solve_time": result.solve_time,
        "message": result.message,
        **execution_provenance(result),
        **_scenario_execution_diagnostics(result),
    }
    row.update(_prefixed_values("parameter", parameter_values or {}))
    row.update(_prefixed_values("variable", result.variable_values))
    row.update(_prefixed_values("dual", result.constraint_duals))
    return row


def _scenario_frame(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=SCENARIO_COLUMNS)
    return pd.DataFrame(rows)


def _finite_successful_objective(result: SolveResult) -> float | None:
    value = result.objective_value
    if not result.success or value is None or not np.isfinite(value):
        return None
    return float(value)


def _objective_change(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    return value - baseline


def _prefixed_values(prefix: str, values: Mapping[str, float]) -> dict[str, float]:
    return {f"{prefix}:{name}": value for name, value in values.items()}


def _scenario_execution_diagnostics(result: SolveResult) -> dict[str, Any]:
    metadata = result.metadata
    return {
        "native_reuse_scope": metadata.get("native_reuse_scope"),
        "cvxpy_is_dpp": metadata.get("cvxpy_is_dpp"),
        "cvxpy_dpp_reuse_status": metadata.get("cvxpy_dpp_reuse_status"),
        "cvxpy_compilation_time": metadata.get("cvxpy_compilation_time"),
        "warm_start_requested": metadata.get("warm_start_requested"),
        "solver_state_reuse": metadata.get("solver_state_reuse"),
        "pyomo_solver_interface": metadata.get("pyomo_solver_interface"),
        "pyomo_persistent_solver_eligible": metadata.get(
            "pyomo_persistent_solver_eligible"
        ),
        "pyomo_native_solver_model_update": metadata.get(
            "pyomo_native_solver_model_update"
        ),
    }
