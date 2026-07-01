"""Global matrix perturbation robustness and local LP stability diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from pyoptexplain.analysis.workflows.batch import execution_provenance, solve_matrix_batch
from pyoptexplain.analysis.diagnostics import (
    constraint_table,
    dual_detail_table,
    dual_table,
    quadratic_objective_table,
    summary_table,
    variable_table,
)
from pyoptexplain.core.results import SolveResult, UnsupportedFeature
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import (
    QuadraticMatrixRepresentation,
    _InvalidQuadraticPerturbationError,
)
from pyoptexplain.core.solvers import SolveParameters, SolverBackend

PERTURBATION_TARGETS = (
    "quadratic_objective",
    "objective",
    "inequality_rhs",
    "equality_rhs",
    "inequality_lhs",
    "equality_lhs",
)
DEFAULT_PERTURBATION_TARGETS = tuple(
    target for target in PERTURBATION_TARGETS if target != "quadratic_objective"
)
DEFAULT_RELATIVE_DELTAS = (-0.10, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.10)
DEFAULT_ZERO_PROBE_DELTAS = (
    -10.0,
    -5.0,
    -1.0,
    -0.1,
    -0.01,
    -0.001,
    0.001,
    0.01,
    0.1,
    1.0,
    5.0,
    10.0,
)


@dataclass(frozen=True)
class PerturbationPlan:
    """Configuration for empirical, representation-wide perturbation solves.

    Relative and absolute magnitudes are applied independently to each target
    family. A direction replaces the default family-wide direction, allowing a
    caller to perturb selected coefficients. ``zero_probe_deltas`` provide
    meaningful absolute probes when a target family is entirely zero.
    """

    relative_deltas: Sequence[float] = DEFAULT_RELATIVE_DELTAS
    absolute_deltas: Sequence[float] = ()
    zero_probe_deltas: Sequence[float] = DEFAULT_ZERO_PROBE_DELTAS
    targets: Sequence[str] = DEFAULT_PERTURBATION_TARGETS
    directions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "relative_deltas",
            _validated_deltas(self.relative_deltas, label="relative_deltas"),
        )
        object.__setattr__(
            self,
            "absolute_deltas",
            _validated_deltas(self.absolute_deltas, label="absolute_deltas"),
        )
        object.__setattr__(
            self,
            "zero_probe_deltas",
            _validated_deltas(self.zero_probe_deltas, label="zero_probe_deltas"),
        )
        targets = tuple(str(target) for target in self.targets)
        unknown = sorted(set(targets) - set(PERTURBATION_TARGETS))
        if unknown:
            raise ValueError(
                f"Unknown perturbation target(s): {', '.join(unknown)}."
            )
        if len(set(targets)) != len(targets):
            raise ValueError("Perturbation targets must be unique.")
        object.__setattr__(self, "targets", targets)
        directions = {str(name): value for name, value in self.directions.items()}
        unknown_directions = sorted(set(directions) - set(PERTURBATION_TARGETS))
        if unknown_directions:
            raise ValueError(
                "Unknown perturbation direction target(s): "
                f"{', '.join(unknown_directions)}."
            )
        object.__setattr__(self, "directions", directions)


@dataclass(frozen=True)
class LocalStabilityThresholds:
    """Numerical thresholds used to classify local LP warning signals.

    These thresholds affect diagnostic labels only. They do not alter solver
    tolerances, sensitivity ranges, or the optimized solution.
    """

    active_tolerance: float = 1e-7
    near_zero_reduced_cost_tolerance: float = 1e-7
    narrow_range_relative_threshold: float = 1e-4

    def __post_init__(self) -> None:
        for name in (
            "active_tolerance",
            "near_zero_reduced_cost_tolerance",
            "narrow_range_relative_threshold",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite nonnegative value.")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class _PerturbationCaseResult:
    case: str
    target: str
    mode: str
    magnitude: float
    direction_source: str
    representation: Any
    result: SolveResult


@dataclass
class PerturbationRobustnessResult:
    """Solved perturbation cases with summary, solutions, and detailed reports.

    The result is empirical: every non-skipped case was actually solved.
    ``summary()`` compares objective, primal, dual, binding, and execution
    behavior with the base solve; ``solutions()`` exposes the primal vectors;
    ``case_report()`` returns the standard report tables for one case.
    """

    base_representation: Any
    base_result: SolveResult
    cases: list[_PerturbationCaseResult]
    skipped: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> pd.DataFrame:
        """Compare every solved or skipped case with the base solve."""
        base_bindings = _binding_set(self.base_representation, self.base_result)
        rows = [
            _robustness_summary_row(
                case="base",
                target="base",
                mode="base",
                magnitude=0.0,
                direction_source="none",
                representation=self.base_representation,
                result=self.base_result,
                base_result=self.base_result,
                base_bindings=base_bindings,
            )
        ]
        rows.extend(
            _robustness_summary_row(
                case=case.case,
                target=case.target,
                mode=case.mode,
                magnitude=case.magnitude,
                direction_source=case.direction_source,
                representation=case.representation,
                result=case.result,
                base_result=self.base_result,
                base_bindings=base_bindings,
            )
            for case in self.cases
        )
        rows.extend(self.skipped)
        return pd.DataFrame(rows)

    def solutions(self) -> pd.DataFrame:
        """Return one row per solved case with its complete primal solution."""
        rows = [
            _solution_row(
                case="base",
                target="base",
                mode="base",
                magnitude=0.0,
                result=self.base_result,
            )
        ]
        rows.extend(
            _solution_row(
                case=case.case,
                target=case.target,
                mode=case.mode,
                magnitude=case.magnitude,
                result=case.result,
            )
            for case in self.cases
        )
        return pd.DataFrame(rows)

    def case_report(self, case_name: str) -> dict[str, pd.DataFrame]:
        """Return the standard detailed report tables for one named case."""
        representation, result = self._case(case_name)
        constraints = constraint_table(representation, result)
        report = {
            "summary": summary_table(representation, result),
            "variables": variable_table(representation, result),
            "constraints": constraints,
            "binding_constraints": constraints[
                constraints["binding"]
            ].reset_index(drop=True),
            "duals": dual_table(representation, result),
            "dual_details": dual_detail_table(representation, result),
        }
        if isinstance(representation, QuadraticMatrixRepresentation):
            report["quadratic_objective"] = quadratic_objective_table(representation)
        return report

    def _case(self, case_name: str) -> tuple[Any, SolveResult]:
        if case_name == "base":
            return self.base_representation, self.base_result
        for case in self.cases:
            if case.case == case_name:
                return case.representation, case.result
        raise KeyError(f"Unknown perturbation case {case_name!r}.")


def run_perturbation_robustness(
    representation: Any,
    base_result: SolveResult,
    *,
    plan: PerturbationPlan,
    options: SolveParameters | None,
    backend: SolverBackend | None,
    reuse_sessions: bool,
) -> PerturbationRobustnessResult | UnsupportedFeature:
    if not isinstance(
        representation,
        (LinearMatrixRepresentation, QuadraticMatrixRepresentation),
    ):
        return UnsupportedFeature(
            feature="perturbation_robustness",
            reason=(
                "Perturbation robustness requires LinearMatrixRepresentation or "
                "QuadraticMatrixRepresentation."
            ),
        )
    solve_capability = (
        ("solve_miqp" if representation.is_mip else "solve_qp")
        if isinstance(representation, QuadraticMatrixRepresentation)
        else ("solve_mip" if representation.is_mip else "solve_lp")
    )
    denial = representation.certificate.capability_denial_reason(solve_capability)
    if denial is not None:
        return UnsupportedFeature(
            feature="perturbation_robustness",
            backend=_backend_name(backend),
            reason=denial,
        )
    prepared, skipped = _prepare_perturbation_cases(representation, plan)
    solved = solve_matrix_batch(
        representation,
        [case_representation for *_, case_representation in prepared],
        backend=backend,
        options=options,
        reuse_sessions=reuse_sessions,
    )
    cases = [
        _PerturbationCaseResult(
            case=name,
            target=target,
            mode=mode,
            magnitude=delta,
            direction_source=direction_source,
            representation=case_representation,
            result=result,
        )
        for (
            name,
            target,
            mode,
            delta,
            direction_source,
            case_representation,
        ), result in zip(prepared, solved)
    ]
    return PerturbationRobustnessResult(
        base_representation=representation,
        base_result=base_result,
        cases=cases,
        skipped=skipped,
    )


def local_stability_table(
    representation: Any,
    result: SolveResult,
    backend: SolverBackend | None,
    *,
    reduced_costs: pd.DataFrame | UnsupportedFeature,
    basis_status: pd.DataFrame | UnsupportedFeature,
    rhs_ranges: pd.DataFrame | UnsupportedFeature,
    objective_ranges: pd.DataFrame | UnsupportedFeature,
    thresholds: LocalStabilityThresholds,
) -> pd.DataFrame | UnsupportedFeature:
    if not isinstance(representation, LinearMatrixRepresentation):
        return UnsupportedFeature(
            feature="local_stability_diagnostics",
            reason="Local stability diagnostics require LinearMatrixRepresentation.",
        )
    if representation.is_mip:
        return UnsupportedFeature(
            feature="local_stability_diagnostics",
            reason=(
                "Local LP stability is unavailable for a MILP optimum. Use "
                "analyzer.lp_relaxation() for explicitly derived LP-relaxation diagnostics."
            ),
        )
    if result.status != "optimal":
        return UnsupportedFeature(
            feature="local_stability_diagnostics",
            backend=_backend_name(backend),
            reason=f"Local stability diagnostics require an optimal solve; got {result.status!r}.",
        )
    rows = []
    rows.extend(
        _reduced_cost_stability_rows(
            representation,
            reduced_costs,
            thresholds=thresholds,
        )
    )
    rows.extend(
        _basis_stability_rows(
            representation,
            result,
            reduced_costs,
            basis_status,
            thresholds=thresholds,
        )
    )
    rows.extend(
        _range_stability_rows(
            representation,
            rhs_ranges,
            diagnostic="narrow_rhs_range",
            subject_type="constraint_row",
            name_column="detail_name",
            current_column="current_rhs",
            thresholds=thresholds,
        )
    )
    rows.extend(
        _range_stability_rows(
            representation,
            objective_ranges,
            diagnostic="narrow_objective_range",
            subject_type="variable",
            name_column="name",
            current_column="current_coefficient",
            thresholds=thresholds,
        )
    )
    return pd.DataFrame(rows)


def _prepare_perturbation_cases(representation: Any, plan: PerturbationPlan):
    prepared = []
    skipped = []
    for target in plan.targets:
        value = _target_value(representation, target)
        if value is None:
            skipped.append(_skipped_row(representation, target, "Parameter family is absent."))
            continue
        direction = plan.directions.get(target)
        all_zero = _all_zero(value)
        relative_deltas = () if all_zero and plan.zero_probe_deltas else plan.relative_deltas
        for delta in relative_deltas:
            _append_prepared_or_skipped(
                prepared,
                skipped,
                representation,
                target=target,
                mode="relative",
                delta=delta,
                direction=direction,
            )
        absolute_deltas = tuple(plan.absolute_deltas)
        if all_zero:
            absolute_deltas += tuple(plan.zero_probe_deltas)
        for delta in dict.fromkeys(absolute_deltas):
            try:
                _append_prepared_or_skipped(
                    prepared,
                    skipped,
                    representation,
                    target=target,
                    mode="absolute",
                    delta=delta,
                    direction=direction,
                )
            except ValueError as exc:
                if all_zero and direction is None and target.endswith("_lhs"):
                    skipped.append(_skipped_row(representation, target, str(exc)))
                    break
                raise
    return prepared, skipped


def _append_prepared_or_skipped(
    prepared: list[Any],
    skipped: list[dict[str, Any]],
    representation: Any,
    *,
    target: str,
    mode: str,
    delta: float,
    direction: Any | None,
) -> None:
    try:
        prepared.append(
            _prepared_case(
                representation,
                target=target,
                mode=mode,
                delta=delta,
                direction=direction,
            )
        )
    except _InvalidQuadraticPerturbationError as exc:
        skipped.append(
            _skipped_probe_row(
                representation,
                target=target,
                mode=mode,
                delta=delta,
                direction_source="default" if direction is None else "custom",
                message=str(exc),
            )
        )


def _prepared_case(representation: Any, *, target: str, mode: str, delta: float, direction: Any | None):
    case = f"{target}:{mode}:{_delta_label(delta, mode)}"
    derived = representation.with_perturbed_parameter_family(
        target,
        delta=delta,
        mode=mode,
        direction=direction,
    )
    return (
        case,
        target,
        mode,
        float(delta),
        "default" if direction is None else "custom",
        derived,
    )


def _robustness_summary_row(
    *,
    case: str,
    target: str,
    mode: str,
    magnitude: float,
    direction_source: str,
    representation: Any,
    result: SolveResult,
    base_result: SolveResult,
    base_bindings: set[str],
) -> dict[str, Any]:
    bindings = _binding_set(representation, result)
    status_changed = result.status != base_result.status
    binding_similarity = _jaccard_similarity(base_bindings, bindings)
    discrete_changes = _discrete_changes(
        representation,
        result,
        base_result,
    )
    is_mip = bool(getattr(representation, "is_mip", False))
    return {
        "case": case,
        "target": target,
        "mode": mode,
        "magnitude": magnitude,
        "direction_source": direction_source,
        "status": result.status,
        "success": result.success,
        "objective_value": result.objective_value,
        "objective_change": _difference(result.objective_value, base_result.objective_value),
        "objective_change_relative": _relative_difference(
            result.objective_value,
            base_result.objective_value,
        ),
        "max_variable_change": _max_mapping_difference(
            result.variable_values,
            base_result.variable_values,
            relative=False,
        ),
        "max_variable_change_relative": _max_mapping_difference(
            result.variable_values,
            base_result.variable_values,
            relative=True,
        ),
        "max_dual_change": None if is_mip else _max_mapping_difference(
            _all_duals(result),
            _all_duals(base_result),
            relative=False,
        ),
        "max_dual_change_relative": None if is_mip else _max_mapping_difference(
            _all_duals(result),
            _all_duals(base_result),
            relative=True,
        ),
        "best_bound": result.best_bound,
        "mip_gap": result.mip_gap,
        "node_count": result.node_count,
        **discrete_changes,
        "binding_similarity": binding_similarity,
        "max_primal_violation": _max_primal_violation(representation, result),
        "regime_changed": (
            status_changed
            or binding_similarity < 1.0
            or bool(discrete_changes["discrete_assignment_changed"])
        ),
        "certificate_status": representation.certificate.status,
        "certificate_source": representation.certificate.source,
        "solver_name": result.solver_name,
        "solve_time": result.solve_time,
        "message": result.message,
        **execution_provenance(result),
    }


def _solution_row(*, case: str, target: str, mode: str, magnitude: float, result: SolveResult) -> dict[str, Any]:
    return {
        "case": case,
        "target": target,
        "mode": mode,
        "magnitude": magnitude,
        "status": result.status,
        "success": result.success,
        "objective_value": result.objective_value,
        **execution_provenance(result),
        **{f"variable:{name}": value for name, value in result.variable_values.items()},
    }


def _discrete_changes(
    representation: Any,
    result: SolveResult,
    base_result: SolveResult,
) -> dict[str, Any]:
    variable_types = getattr(representation, "variable_types", ())
    names = [
        name
        for name, variable_type in zip(representation.variable_names, variable_types)
        if variable_type != "continuous"
    ]
    changes = [
        abs(result.variable_values[name] - base_result.variable_values[name])
        for name in names
        if name in result.variable_values and name in base_result.variable_values
    ]
    return {
        "discrete_assignment_changed": any(change > 1e-7 for change in changes),
        "changed_discrete_variable_count": sum(change > 1e-7 for change in changes),
        "max_discrete_variable_change": max(changes) if changes else None,
    }


def _binding_set(representation: Any, result: SolveResult) -> set[str]:
    constraints = constraint_table(representation, result)
    return set(constraints.loc[constraints["binding"], "name"].astype(str))


def _max_primal_violation(representation: Any, result: SolveResult) -> float | None:
    if result.primal_solution is None:
        return None
    x = np.asarray(result.primal_solution, dtype=float)
    violations = [0.0]
    if representation.A_ub is not None:
        violations.append(
            float(np.max(np.maximum(np.asarray(representation.A_ub @ x).reshape(-1) - representation.b_ub, 0.0)))
        )
    if representation.A_eq is not None:
        violations.append(
            float(np.max(np.abs(np.asarray(representation.A_eq @ x).reshape(-1) - representation.b_eq)))
        )
    for index, (lower, upper) in enumerate(representation.bounds):
        if lower is not None:
            violations.append(max(float(lower - x[index]), 0.0))
        if upper is not None:
            violations.append(max(float(x[index] - upper), 0.0))
    return max(violations)


def _reduced_cost_stability_rows(representation: LinearMatrixRepresentation, reduced_costs: pd.DataFrame | UnsupportedFeature, *, thresholds: LocalStabilityThresholds):
    if isinstance(reduced_costs, UnsupportedFeature):
        return [_unavailable_stability_row(representation, "near_zero_nonbasic_reduced_cost", reduced_costs.reason)]
    findings = []
    for row in reduced_costs.to_dict(orient="records"):
        if row["basis_status"] in {"nonbasic_lower", "nonbasic_upper"} and abs(row["reduced_cost"]) <= thresholds.near_zero_reduced_cost_tolerance:
            findings.append(
                _stability_row(
                    representation,
                    diagnostic="near_zero_nonbasic_reduced_cost",
                    status="warning",
                    subject_type="variable",
                    subject_name=row["name"],
                    metric="absolute_reduced_cost",
                    value=abs(row["reduced_cost"]),
                    threshold=thresholds.near_zero_reduced_cost_tolerance,
                    message="A nonbasic variable has a near-zero reduced cost, indicating a possible alternate optimum or fragile optimal basis.",
                    evidence_source=row["sensitivity_solve_source"],
                )
            )
    return findings or [_pass_stability_row(
        representation,
        "near_zero_nonbasic_reduced_cost",
        "No nonbasic variable has a near-zero reduced cost.",
        evidence_source=_table_evidence_source(reduced_costs),
    )]


def _basis_stability_rows(representation: LinearMatrixRepresentation, result: SolveResult, reduced_costs: pd.DataFrame | UnsupportedFeature, basis_status: pd.DataFrame | UnsupportedFeature, *, thresholds: LocalStabilityThresholds):
    rows = []
    if isinstance(reduced_costs, UnsupportedFeature) or reduced_costs["basis_status"].isna().all():
        rows.append(_unavailable_stability_row(representation, "basic_variable_at_bound", "Variable basis status is unavailable for the configured solve."))
    else:
        findings = []
        for row in reduced_costs.to_dict(orient="records"):
            if row["value"] is None:
                continue
            at_lower = row["lower_bound"] is not None and abs(row["value"] - row["lower_bound"]) <= thresholds.active_tolerance
            at_upper = row["upper_bound"] is not None and abs(row["value"] - row["upper_bound"]) <= thresholds.active_tolerance
            if row["basis_status"] == "basic" and (at_lower or at_upper):
                findings.append(
                    _stability_row(
                        representation,
                        diagnostic="basic_variable_at_bound",
                        status="warning",
                        subject_type="variable",
                        subject_name=row["name"],
                        metric="distance_to_active_bound",
                        value=0.0,
                        threshold=thresholds.active_tolerance,
                        message="A basic variable is at an active bound, which is a basis-degeneracy indicator.",
                        evidence_source=row["sensitivity_solve_source"],
                    )
                )
        rows.extend(findings or [_pass_stability_row(
            representation,
            "basic_variable_at_bound",
            "No basic variable is at an active bound.",
            evidence_source=_table_evidence_source(reduced_costs),
        )])
    if isinstance(basis_status, UnsupportedFeature):
        rows.append(_unavailable_stability_row(representation, "basic_zero_inequality_slack", basis_status.reason))
    else:
        findings = []
        for row in basis_status.to_dict(orient="records"):
            if row["ref_kind"] != "ineq_row" or row["basis_status"] != "basic":
                continue
            row_name = representation.inequality_names[int(row["ref_identifier"])]
            slack = result.constraint_slack.get(row_name)
            if slack is not None and abs(slack) <= thresholds.active_tolerance:
                findings.append(
                    _stability_row(
                        representation,
                        diagnostic="basic_zero_inequality_slack",
                        status="warning",
                        subject_type="constraint_row",
                        subject_name=row["detail_name"],
                        block_id=row["block_id"],
                        metric="absolute_slack",
                        value=abs(slack),
                        threshold=thresholds.active_tolerance,
                        message="A basic inequality slack is zero, which is a basis-degeneracy indicator.",
                        evidence_source=row["sensitivity_solve_source"],
                    )
                )
        rows.extend(findings or [_pass_stability_row(
            representation,
            "basic_zero_inequality_slack",
            "No basic inequality slack is zero.",
            evidence_source=_table_evidence_source(basis_status),
        )])
    return rows


def _range_stability_rows(
    representation: LinearMatrixRepresentation,
    ranges: pd.DataFrame | UnsupportedFeature,
    *,
    diagnostic: str,
    subject_type: str,
    name_column: str,
    current_column: str,
    thresholds: LocalStabilityThresholds,
):
    if isinstance(ranges, UnsupportedFeature):
        return [_unavailable_stability_row(representation, diagnostic, ranges.reason)]
    findings = []
    for row in ranges.to_dict(orient="records"):
        width = min(row["allowable_decrease"], row["allowable_increase"])
        relative_width = width / max(1.0, abs(row[current_column]))
        if relative_width <= thresholds.narrow_range_relative_threshold:
            findings.append(
                _stability_row(
                    representation,
                    diagnostic=diagnostic,
                    status="warning",
                    subject_type=subject_type,
                    subject_name=row[name_column],
                    block_id=row.get("block_id"),
                    metric="minimum_relative_allowable_change",
                    value=relative_width,
                    threshold=thresholds.narrow_range_relative_threshold,
                    message="The current optimal basis has a narrow local sensitivity range for this parameter.",
                    evidence_source=row["sensitivity_solve_source"],
                )
            )
    return findings or [_pass_stability_row(
        representation,
        diagnostic,
        "No narrow local sensitivity range was detected.",
        evidence_source=_table_evidence_source(ranges),
    )]


def _stability_row(
    representation: LinearMatrixRepresentation,
    *,
    diagnostic: str,
    status: str,
    subject_type: str,
    subject_name: str | None,
    metric: str | None,
    value: float | None,
    threshold: float | None,
    message: str,
    evidence_source: str,
    block_id: str | None = None,
):
    return {
        "category": "local_stability",
        "diagnostic": diagnostic,
        "status": status,
        "subject_type": subject_type,
        "subject_name": subject_name,
        "block_id": block_id,
        "metric": metric,
        "value": value,
        "threshold": threshold,
        "message": message,
        "evidence_source": evidence_source,
        "certificate_status": representation.certificate.status,
        "certificate_source": representation.certificate.source,
    }


def _pass_stability_row(representation: LinearMatrixRepresentation, diagnostic: str, message: str, *, evidence_source: str):
    return _stability_row(
        representation,
        diagnostic=diagnostic,
        status="pass",
        subject_type="representation",
        subject_name=None,
        metric=None,
        value=None,
        threshold=None,
        message=message,
        evidence_source=evidence_source,
    )


def _unavailable_stability_row(representation: LinearMatrixRepresentation, diagnostic: str, message: str):
    return _stability_row(
        representation,
        diagnostic=diagnostic,
        status="unavailable",
        subject_type="representation",
        subject_name=None,
        metric=None,
        value=None,
        threshold=None,
        message=message,
        evidence_source="unavailable",
    )


def _skipped_row(representation: Any, target: str, message: str):
    return {
        "case": f"{target}:skipped",
        "target": target,
        "mode": "skipped",
        "magnitude": np.nan,
        "direction_source": "default",
        "status": "skipped",
        "success": False,
        "objective_value": np.nan,
        "objective_change": np.nan,
        "objective_change_relative": np.nan,
        "max_variable_change": np.nan,
        "max_variable_change_relative": np.nan,
        "max_dual_change": np.nan,
        "max_dual_change_relative": np.nan,
        "binding_similarity": np.nan,
        "max_primal_violation": np.nan,
        "regime_changed": False,
        "certificate_status": representation.certificate.status,
        "certificate_source": representation.certificate.source,
        "solver_name": None,
        "solve_time": np.nan,
        "message": message,
    }


def _skipped_probe_row(
    representation: Any,
    *,
    target: str,
    mode: str,
    delta: float,
    direction_source: str,
    message: str,
):
    row = _skipped_row(representation, target, message)
    row.update(
        {
            "case": f"{target}:{mode}:{_delta_label(delta, mode)}:skipped",
            "mode": mode,
            "magnitude": float(delta),
            "direction_source": direction_source,
        }
    )
    return row


def _target_value(representation: Any, target: str):
    return getattr(
        representation,
        {
            "quadratic_objective": "Q",
            "objective": "c",
            "inequality_rhs": "b_ub",
            "equality_rhs": "b_eq",
            "inequality_lhs": "A_ub",
            "equality_lhs": "A_eq",
        }[target],
        None,
    )


def _all_zero(value: Any) -> bool:
    values = value.data if sparse.issparse(value) else np.asarray(value)
    return values.size == 0 or bool(np.all(values == 0.0))


def _validated_deltas(values: Sequence[float], *, label: str) -> tuple[float, ...]:
    normalized = tuple(float(value) for value in values)
    if any(not np.isfinite(value) for value in normalized):
        raise ValueError(f"{label} must contain only finite values.")
    if any(value == 0.0 for value in normalized):
        raise ValueError(f"{label} must not contain zero; the base case is included automatically.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{label} must not contain duplicate values.")
    return normalized


def _delta_label(delta: float, mode: str) -> str:
    return f"{delta * 100:g}%" if mode == "relative" else f"{delta:g}"


def _difference(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    return float(value - baseline)


def _relative_difference(value: float | None, baseline: float | None) -> float | None:
    difference = _difference(value, baseline)
    if difference is None:
        return None
    return difference / max(1.0, abs(float(baseline)))


def _max_mapping_difference(values: Mapping[str, float], baseline: Mapping[str, float], *, relative: bool) -> float | None:
    names = set(values) & set(baseline)
    if not names:
        return None
    differences = []
    for name in names:
        difference = abs(float(values[name]) - float(baseline[name]))
        if relative:
            difference /= max(1.0, abs(float(baseline[name])))
        differences.append(difference)
    return max(differences)


def _all_duals(result: SolveResult) -> dict[str, float]:
    return {
        **{f"constraint:{name}": value for name, value in result.constraint_duals.items()},
        **{f"lower_bound:{name}": value for name, value in result.lower_bound_duals.items()},
        **{f"upper_bound:{name}": value for name, value in result.upper_bound_duals.items()},
    }


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def _backend_name(backend: object | None) -> str:
    return "unconfigured" if backend is None else getattr(
        backend,
        "name",
        type(backend).__name__,
    )


def _table_evidence_source(table: pd.DataFrame) -> str:
    if "sensitivity_solve_source" not in table or table.empty:
        return "solver_sensitivity"
    return str(table["sensitivity_solve_source"].iloc[0])
