"""High-level analysis facade.

``Analyzer(representation, backend)`` is a factory: it returns a representation-
specific subclass so that a representation only exposes the methods it can
actually run. The hierarchy is::

    Analyzer (abstract: solve + shared reports + serialization)
    |- BasicAnalyzer                 (block ablation only)
    |- MatrixAnalyzer (abstract)     (block experiments + matrix scenarios/grids,
    |   |                             relaxation curves, perturbation robustness)
    |   |- LinearMatrixAnalyzer      (lp_relaxation + classical LP sensitivity)
    |   `- QuadraticMatrixAnalyzer   (qp_relaxation + quadratic objective)
    `- ScenarioAnalyzer              (native-mutation scenarios/grids)

Structure-specific methods live only on the subclass that supports them, so an
unsupported operation is simply absent (``AttributeError``) rather than a
runtime rejection. Matrix backends are accepted only by the matrix analyzers;
passing one to a basic or scenario representation fails at construction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
import math
from typing import Any

from pyoptexplain.analysis.workflows.batch import solve_matrix_batch
from pyoptexplain.analysis.diagnostics import (
    constraint_block_table,
    constraint_group_table,
    constraint_table,
    dual_detail_table,
    dual_table,
    capability_table,
    representation_mapping_table,
    quadratic_objective_table,
    summary_table,
    variable_block_table,
    variable_group_table,
    variable_table,
)
from pyoptexplain.analysis.experiments import (
    BlockExperiment,
    RelaxationCurve,
    ExperimentResult,
    RelaxConstraint,
    RemoveConstraint,
)
from pyoptexplain.analysis.workflows.grid import explore_grid as _explore_grid_workflow
from pyoptexplain.analysis.workflows.robustness import (
    DEFAULT_RELATIVE_DELTAS,
    DEFAULT_ZERO_PROBE_DELTAS,
    LocalStabilityThresholds,
    PerturbationPlan,
    local_stability_table,
    run_perturbation_robustness,
)
from pyoptexplain.analysis.workflows.scenarios import (
    execute_scenarios,
    run_scenarios as run_scenario_analysis,
)
from pyoptexplain.analysis.utils import tables_to_dict, tables_to_markdown
from pyoptexplain.core.results import SolveResult
from pyoptexplain.core.changes import ScenarioCase
from pyoptexplain.core.representations import AnalysisRepresentation
from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.analysis.workflows.sensitivity import (
    basis_status_table,
    objective_range_table,
    reduced_cost_table,
    rhs_range_table,
)
from pyoptexplain.core.solvers import SolveParameters, SolverBackend

_BACKEND_ON_NON_MATRIX = (
    "Explicit solver backends are only supported for matrix representations."
)


class Analyzer(ABC):
    """Orchestrate reports, experiments, scenarios, and diagnostics.

    ``Analyzer`` operates on an explicitly selected analysis representation, not
    on a problem handle. Constructing ``Analyzer(representation, backend)``
    returns the representation-specific subclass; the representation certificate
    determines which structural claims are trusted, while the selected backend
    determines which solver-native information is available.

    Solves are lazy and cached. Report methods reuse the cached base solve;
    experiments and scenarios solve derived representations without replacing it.
    """

    def __new__(cls, representation: Any = None, *args: Any, **kwargs: Any) -> "Analyzer":
        if cls is Analyzer:
            validated = _require_representation(representation)
            return super().__new__(_analyzer_class_for(validated))
        return super().__new__(cls)

    def __init__(self, representation: AnalysisRepresentation, backend: SolverBackend | None = None, options: SolveParameters | None = None, *, reuse_sessions: bool = True) -> None:
        self.representation = _require_representation(representation)
        self.backend = self._resolve_backend(backend)
        self.options = options or SolveParameters()
        self.reuse_sessions = bool(reuse_sessions)
        self._base_result: SolveResult | None = None
        self._basis_sensitivity_result: SolveResult | None = None
        self._basis_sensitivity_error: str | None = None

    @abstractmethod
    def _resolve_backend(self, backend: SolverBackend | None) -> SolverBackend | None:
        """Validate and resolve the backend for this representation kind."""

    # --- Solve lifecycle -----------------------------------------------------

    def solve(self, *, force: bool = False) -> SolveResult:
        """Solve the base representation and cache the normalized result.

        ``force`` re-solves even when a cached base result exists and clears any
        separately cached basis-producing sensitivity solve.
        """
        if force or self._base_result is None:
            self._base_result = self._solve_representation(self.representation)
            if force:
                self._basis_sensitivity_result = None
                self._basis_sensitivity_error = None
        return self._base_result

    @property
    def result(self) -> SolveResult:
        """Return the cached base solve, solving lazily when necessary."""
        return self.solve()

    # --- Reports -------------------------------------------------------------

    def summary(self):
        """Return a one-row overview of structure, provenance, and solve status."""
        return summary_table(self.representation, self.solve())

    def constraints(self, *, tol: float = 1e-7):
        """Return block-facing constraint activity, duals, and binding flags.

        ``tol`` classifies numerical binding only; it does not change the solver
        tolerance or the solution.
        """
        return constraint_table(self.representation, self.solve(), tol=tol)

    def variables(self, *, tol: float = 1e-7):
        """Return primal values, domains, bounds, and bound activity."""
        return variable_table(self.representation, self.solve(), tol=tol)

    def binding_constraints(self, *, tol: float = 1e-7):
        """Return the subset of reported constraint blocks classified as binding."""
        constraints = self.constraints(tol=tol)
        if constraints.empty:
            return constraints
        return constraints[constraints["binding"]].reset_index(drop=True)

    def duals(self):
        """Return unambiguous block-level dual values and their provenance.

        A multi-component inequality block reports a scalar only when it is
        provably sound: the block marginal equals a single component dual for a
        single-row block, and is 0.0 when every component is inactive. Any other
        multi-component block withholds the scalar (NaN), because the marginal
        value of its shared right-hand side depends on row provenance the
        certificate does not record; use :meth:`dual_details` for the components.
        """
        return dual_table(self.representation, self.solve())

    def dual_details(self):
        """Return component-level row and bound duals with representation mappings."""
        return dual_detail_table(self.representation, self.solve())

    def constraint_blocks(self):
        """Return the user-facing blocks used by reports and experiments."""
        return constraint_block_table(self.representation)

    def constraint_groups(self):
        """Return the named constraint groups and their members."""
        return constraint_group_table(self.representation)

    def variable_blocks(self):
        """Return the user-facing variable blocks (one per variable column)."""
        return variable_block_table(self.representation)

    def variable_groups(self):
        """Return the named variable groups and their members."""
        return variable_group_table(self.representation)

    def representation_mappings(self):
        """Return detailed mappings from user blocks to canonical components."""
        return representation_mapping_table(self.representation)

    def capabilities(self):
        """Return effective capabilities from certificate and backend evidence."""
        return capability_table(self.representation, self.backend)

    # --- Report serialization ------------------------------------------------

    def to_dict(self) -> dict[str, list[dict[str, object]]]:
        """Serialize the standard report tables as JSON-friendly records."""
        return tables_to_dict(self._report_tables())

    def report(self) -> dict[str, list[dict[str, object]]]:
        """Return the complete standard report as a mapping of table records."""
        return self.to_dict()

    def to_markdown(self) -> str:
        """Render the complete standard report as Markdown tables."""
        return tables_to_markdown(self._report_tables())

    # --- Internal helpers ----------------------------------------------------

    def _report_tables(self):
        return {
            "summary": self.summary(),
            "variables": self.variables(),
            "constraints": self.constraints(),
            "binding_constraints": self.binding_constraints(),
            "duals": self.duals(),
            "dual_details": self.dual_details(),
            "constraint_blocks": self.constraint_blocks(),
            "representation_mappings": self.representation_mappings(),
            "capabilities": self.capabilities(),
        }

    def _solve_representation(self, representation) -> SolveResult:
        if self.backend is not None:
            return representation.solve(options=self.options, backend=self.backend)
        return representation.solve(options=self.options)


class BasicAnalyzer(Analyzer):
    """Analyzer for a basic, unknown-structure representation.

    Supports observation reports and block ablation (basic representations can
    drop constraint blocks), but no structural LP/QP analysis or scenarios.
    """

    def _resolve_backend(self, backend: SolverBackend | None) -> None:
        if backend is not None:
            raise ValueError(_BACKEND_ON_NON_MATRIX)
        return None

    def run_experiment(self, experiment: BlockExperiment) -> ExperimentResult:
        """Apply one typed experiment and compare its solve with the base solve."""
        return _run_experiment(self, experiment)

    def ablate_constraint(self, constraint_name: str) -> ExperimentResult:
        """Remove one registered constraint block and compare the resulting solve."""
        return self.run_experiment(RemoveConstraint(constraint_name))


class MatrixAnalyzer(Analyzer):
    """Shared analyzer for the LP/MILP and QP/MIQP matrix representations.

    Adds block experiments, matrix-derived scenarios and grids, relaxation
    curves, and perturbation robustness. Class-specific structural analysis lives
    on :class:`LinearMatrixAnalyzer` / :class:`QuadraticMatrixAnalyzer`.
    """

    def _resolve_backend(self, backend: SolverBackend | None) -> SolverBackend:
        if backend is not None:
            return backend
        from pyoptexplain.solvers.defaults import default_backend_for

        return default_backend_for(self.representation)

    # --- Block experiments ---------------------------------------------------

    def run_experiment(self, experiment: BlockExperiment) -> ExperimentResult:
        """Apply one typed experiment and compare its solve with the base solve."""
        return _run_experiment(self, experiment)

    def ablate_constraint(self, constraint_name: str) -> ExperimentResult:
        """Remove one registered constraint block and compare the resulting solve."""
        return self.run_experiment(RemoveConstraint(constraint_name))

    def relaxation_curve(self, constraint_name: str, deltas) -> RelaxationCurve:
        """Solve a sequence of independent relaxations for one constraint block.

        Matrix backends reuse a compatible native solver session when possible.
        """
        delta_list = list(deltas)
        experiments = [
            RelaxConstraint(constraint_name=constraint_name, delta=delta)
            for delta in delta_list
        ]
        representations = [
            experiment.apply(self.representation) for experiment in experiments
        ]
        base_result = self.solve()
        results = solve_matrix_batch(
            self.representation,
            representations,
            backend=self.backend,
            options=self.options,
            reuse_sessions=self.reuse_sessions,
        )
        block_id = _block_id(self.representation, constraint_name)
        return RelaxationCurve(
            constraint_name=constraint_name,
            deltas=delta_list,
            results=[
                ExperimentResult(
                    experiment=experiment,
                    representation=representation,
                    result=result,
                    base_result=base_result,
                    target_block_id=block_id,
                )
                for experiment, representation, result in zip(
                    experiments, representations, results
                )
            ],
        )

    def perturbation_robustness(
        self,
        plan: PerturbationPlan | None = None,
        *,
        relative_deltas=None,
        absolute_deltas=None,
        zero_probe_deltas=None,
        targets=None,
        directions=None,
    ):
        """Solve empirical perturbations of complete matrix parameter families.

        Unlike classical sensitivity, these cases actually modify and re-solve
        the model. Pass either a fully specified :class:`PerturbationPlan` or
        convenience overrides, but not both.
        """
        overrides = (relative_deltas, absolute_deltas, zero_probe_deltas, targets, directions)
        if plan is not None and any(value is not None for value in overrides):
            raise ValueError(
                "Provide either a PerturbationPlan or convenience overrides, not both."
            )
        if plan is None:
            default_targets = (
                "objective",
                "inequality_rhs",
                "equality_rhs",
                "inequality_lhs",
                "equality_lhs",
            )
            if isinstance(self.representation, QuadraticMatrixRepresentation):
                default_targets = ("quadratic_objective", *default_targets)
            plan = PerturbationPlan(
                relative_deltas=DEFAULT_RELATIVE_DELTAS
                if relative_deltas is None
                else relative_deltas,
                absolute_deltas=() if absolute_deltas is None else absolute_deltas,
                zero_probe_deltas=(
                    DEFAULT_ZERO_PROBE_DELTAS
                    if relative_deltas is None and zero_probe_deltas is None
                    else (() if zero_probe_deltas is None else zero_probe_deltas)
                ),
                targets=targets if targets is not None else default_targets,
                directions={} if directions is None else directions,
            )
        return run_perturbation_robustness(
            self.representation,
            self.solve(),
            plan=plan,
            options=self.options,
            backend=self.backend,
            reuse_sessions=self.reuse_sessions,
        )


class MatrixScenarioAnalyzer(MatrixAnalyzer):
    """Analyzer for structured matrix scenario representations.

    Adds the at-scale scenario surface (scenarios and grids over the reusable
    solver session). Scenarios are not exposed on the analytical matrix analyzers:
    repeated solves go through a scenario representation, native or structured.
    """

    def run_scenarios(self, scenarios: Mapping[str, ScenarioCase]):
        """Run named typed scenarios by deriving structured representations."""
        return _run_scenarios(self, scenarios)

    def explore_grid(self, axes, *, max_cases: int | None = 10_000, binding_tolerance: float = 1e-7):
        """Solve a full Cartesian grid of typed scenario axes."""
        return _explore_grid(self, axes, max_cases=max_cases, binding_tolerance=binding_tolerance)


class LinearMatrixAnalyzer(MatrixAnalyzer):
    """Analyzer for LP/MILP matrix representations."""

    def lp_relaxation(self) -> "LinearMatrixAnalyzer":
        """Return an analyzer over the continuous LP relaxation of a MILP."""
        if not self.representation.is_mip:
            raise ValueError("LP relaxation requires a MILP representation.")
        return Analyzer(
            self.representation.with_relaxed_integrality(),
            backend=self.backend,
            options=self.options,
            reuse_sessions=self.reuse_sessions,
        )

    # --- Classical LP sensitivity --------------------------------------------

    def reduced_costs(self):
        """Return solver-native LP reduced costs when available."""
        return self._sensitivity_table("reduced_costs", reduced_cost_table, resolve_basis=False)

    def basis_status(self, *, resolve_basis: bool = False):
        """Return simplex basis status for variables and canonical rows.

        ``resolve_basis=True`` permits a separate basis-producing solve when the
        original solve did not expose a basis.
        """
        return self._sensitivity_table("basis_status", basis_status_table, resolve_basis=resolve_basis)

    def rhs_ranges(self, *, resolve_basis: bool = False):
        """Return one-at-a-time RHS ranges that preserve the current LP basis."""
        return self._sensitivity_table("rhs_ranges", rhs_range_table, resolve_basis=resolve_basis)

    def objective_ranges(self, *, resolve_basis: bool = False):
        """Return one-at-a-time objective-coefficient basis-validity ranges."""
        return self._sensitivity_table(
            "objective_ranges", objective_range_table, resolve_basis=resolve_basis
        )

    def local_stability_diagnostics(self, thresholds: LocalStabilityThresholds | None = None, *, resolve_basis: bool = False):
        """Summarize local LP warning signals from basis and sensitivity data."""
        thresholds = thresholds or LocalStabilityThresholds()
        result, source, failure = self._sensitivity_solve(
            "local_stability_diagnostics", resolve_basis=resolve_basis
        )
        if failure is not None:
            return failure
        reduced = reduced_cost_table(self.representation, result, self.backend, solve_source=source)
        basis = basis_status_table(self.representation, result, self.backend, solve_source=source)
        rhs = rhs_range_table(self.representation, result, self.backend, solve_source=source)
        objective = objective_range_table(self.representation, result, self.backend, solve_source=source)
        return local_stability_table(
            self.representation,
            result,
            self.backend,
            reduced_costs=reduced,
            basis_status=basis,
            rhs_ranges=rhs,
            objective_ranges=objective,
            thresholds=thresholds,
        )

    def _sensitivity_result(self, *, resolve_basis: bool) -> tuple[SolveResult, str]:
        base_result = self.solve()
        if not resolve_basis:
            return base_result, "original_solve"
        capabilities = getattr(self.backend, "capabilities", None)
        if (
            self.backend is None
            or capabilities is None
            or not any(
                getattr(capabilities, name, False)
                for name in (
                    "supports_lp_basis_status",
                    "supports_lp_rhs_ranges",
                    "supports_lp_objective_ranges",
                )
            )
            or base_result.status != "optimal"
        ):
            return base_result, "original_solve"
        if self._basis_sensitivity_result is None and self._basis_sensitivity_error is None:
            try:
                self._basis_sensitivity_result = self.backend._solve_for_classical_sensitivity_basis(
                    self.representation, self.options
                )
            except Exception as exc:
                self._basis_sensitivity_error = str(exc)
        if self._basis_sensitivity_result is None:
            return base_result, "original_solve"
        return self._basis_sensitivity_result, "basis_resolve"

    def _sensitivity_solve(self, feature: str, *, resolve_basis: bool) -> tuple[SolveResult, str, Any]:
        result, source = self._sensitivity_result(resolve_basis=resolve_basis)
        if resolve_basis and self._basis_sensitivity_error is not None:
            return result, source, _sensitivity_solve_failure(
                feature, self.backend, self._basis_sensitivity_error
            )
        return result, source, None

    def _sensitivity_table(self, feature: str, table_fn, *, resolve_basis: bool):
        result, source, failure = self._sensitivity_solve(feature, resolve_basis=resolve_basis)
        if failure is not None:
            return failure
        return table_fn(self.representation, result, self.backend, solve_source=source)


class QuadraticMatrixAnalyzer(MatrixAnalyzer):
    """Analyzer for QP/MIQP matrix representations."""

    def qp_relaxation(self) -> "QuadraticMatrixAnalyzer":
        """Return an analyzer over the continuous QP relaxation of an MIQP."""
        if not self.representation.is_mip:
            raise ValueError("QP relaxation requires an MIQP representation.")
        return Analyzer(
            self.representation.with_relaxed_integrality(),
            backend=self.backend,
            options=self.options,
            reuse_sessions=self.reuse_sessions,
        )

    def quadratic_objective(self):
        """Return the effective quadratic objective coefficients."""
        return quadratic_objective_table(self.representation)

    # Classical LP sensitivity (reduced_costs, basis_status, rhs_ranges,
    # objective_ranges) is deliberately absent here, not stubbed: it is
    # categorically undefined for a quadratic objective, so the analyzer gates it
    # by absence (see test_method_presence_matches_the_capability_matrix). This
    # differs from LinearMatrixAnalyzer, which exposes those methods and returns
    # an UnsupportedFeature sentinel only when a given backend or solve cannot
    # produce the data for an otherwise-applicable LP.

    def _report_tables(self):
        tables = super()._report_tables()
        tables["quadratic_objective"] = self.quadratic_objective()
        return tables


class ScenarioAnalyzer(Analyzer):
    """Analyzer for native scenario representations (cvxpy/gurobi/pyomo/etc.).

    Scenarios and grids mutate the live native model and restore it; the matrix
    block-experiment and structural-analysis methods do not apply.
    """

    def _resolve_backend(self, backend: SolverBackend | None) -> None:
        if backend is not None:
            raise ValueError(_BACKEND_ON_NON_MATRIX)
        return None

    def run_scenarios(self, scenarios: Mapping[str, ScenarioCase]):
        """Run named typed scenarios through the representation's native mutation."""
        return _run_scenarios(self, scenarios)

    def explore_grid(self, axes, *, max_cases: int | None = 10_000, binding_tolerance: float = 1e-7):
        """Solve a full Cartesian grid of typed scenario axes via native mutation."""
        return _explore_grid(self, axes, max_cases=max_cases, binding_tolerance=binding_tolerance)

    def ablate_constraint(self, constraint_name: str) -> ExperimentResult:
        """Ablate one constraint through the representation's native scenario path.

        Where the live object can drop the block efficiently the constraint is
        deactivated in place, solved, and restored (Pyomo deactivation, OR-Tools
        bound relaxation, and the Gurobi/CPLEX fast freeing of an inequality with
        a settable right-hand side). Blocks that cannot be freed in place fall back
        to a structural rebuild that drops the block and solves the reduced model
        (equalities, SOS, general or quadratic blocks, and every cvxpy block)."""
        base_result = self.solve()
        executions = execute_scenarios(
            self.representation,
            {"ablation": ScenarioCase((RemoveConstraint(constraint_name),))},
            options=self.options,
        )
        return ExperimentResult(
            experiment=RemoveConstraint(constraint_name),
            representation=self.representation,
            result=executions[0].result,
            base_result=base_result,
            target_block_id=_block_id(self.representation, constraint_name),
        )


# --- Shared implementations (kept in one place; methods are per-class) -------

def _run_experiment(analyzer: Analyzer, experiment: BlockExperiment) -> ExperimentResult:
    base_result = analyzer.solve()
    experiment_representation = experiment.apply(analyzer.representation)
    experiment_result = analyzer._solve_representation(experiment_representation)
    return ExperimentResult(
        experiment=experiment,
        representation=experiment_representation,
        result=experiment_result,
        base_result=base_result,
        target_block_id=_block_id(
            analyzer.representation, getattr(experiment, "constraint_name", "")
        ),
    )


def _run_scenarios(analyzer: Analyzer, scenarios: Mapping[str, ScenarioCase]):
    return run_scenario_analysis(
        analyzer.representation,
        scenarios,
        options=analyzer.options,
        backend=analyzer.backend,
        reuse_sessions=analyzer.reuse_sessions,
    )


def _explore_grid(analyzer: Analyzer, axes, *, max_cases: int | None, binding_tolerance: float):
    try:
        binding_tolerance = float(binding_tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("binding_tolerance must be a finite nonnegative number.") from exc
    if not math.isfinite(binding_tolerance) or binding_tolerance < 0:
        raise ValueError("binding_tolerance must be a nonnegative number.")
    return _explore_grid_workflow(
        analyzer.representation,
        axes,
        base_result=analyzer.solve(),
        options=analyzer.options,
        backend=analyzer.backend,
        reuse_sessions=analyzer.reuse_sessions,
        max_cases=max_cases,
        binding_tolerance=binding_tolerance,
    )


def _analyzer_class_for(representation: AnalysisRepresentation) -> type[Analyzer]:
    kind = str(getattr(representation, "representation_kind", ""))
    if kind.endswith("_matrix_scenario"):
        return MatrixScenarioAnalyzer
    if isinstance(representation, LinearMatrixRepresentation):
        return LinearMatrixAnalyzer
    if isinstance(representation, QuadraticMatrixRepresentation):
        return QuadraticMatrixAnalyzer
    if kind.endswith("_scenario"):
        return ScenarioAnalyzer
    return BasicAnalyzer


def _require_representation(representation: Any) -> AnalysisRepresentation:
    if (
        hasattr(representation, "representation_kind")
        and hasattr(representation, "certificate")
        and hasattr(representation, "constraint_blocks")
        and hasattr(representation, "solve")
    ):
        return representation
    raise TypeError(
        "Analyzer expects an AnalysisRepresentation, not a ProblemHandle. "
        "Choose an explicit representation first, such as "
        "handle.basic_representation(), handle.linear_representation(), "
        "handle.quadratic_representation(), or "
        "handle.scenario_representation(...)."
    )


def _block_id(representation: Any, block_name: str) -> str | None:
    for block in getattr(representation, "constraint_blocks", []):
        if block.name == block_name:
            return block.id
    return None


def _sensitivity_solve_failure(feature: str, backend: Any, reason: str):
    from pyoptexplain.core.results import UnsupportedFeature

    return UnsupportedFeature(
        feature=feature,
        backend=getattr(backend, "name", type(backend).__name__),
        reason=f"The explicit basis-producing sensitivity solve failed: {reason}",
    )
