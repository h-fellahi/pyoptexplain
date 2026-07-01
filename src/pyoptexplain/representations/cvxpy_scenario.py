"""CVXPY-backed scenario representation."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyoptexplain.core.blocks import constraint_block
from pyoptexplain.core.certificates import (
    RepresentationCertificate,
    RepresentationRef,
)
from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations._cvxpy_common import (
    _flatten_named_values,
    _import_cvxpy,
    _normalize_status,
    _primal_solution,
    _solve_time,
    _solver_name,
    _solver_used,
)
from pyoptexplain.core.solvers import SolveParameters


@dataclass
class CvxpyScenarioRepresentation:
    """Analysis-ready selection of CVXPY parameters, variables, and constraints."""

    problem: Any
    variables: Mapping[str, Any]
    constraints: Mapping[str, Any]
    parameters: Mapping[str, Any]
    constraint_groups: Mapping[str, Sequence[str]] | None = None
    solver: str | None = None
    auto_select_solver: bool = False
    solver_options: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] | None = None
    certificate: RepresentationCertificate | None = None
    ablation_callback: Any = None

    representation_kind = "cvxpy_scenario"

    def __post_init__(self) -> None:
        cp = _import_cvxpy()
        if not isinstance(self.problem, cp.Problem):
            raise TypeError("problem must be an already-built cvxpy.Problem.")
        self.variables = dict(self.variables)
        self.constraints = dict(self.constraints)
        self.parameters = dict(self.parameters)
        self.constraint_groups = {
            str(group): [str(name) for name in members]
            for group, members in (self.constraint_groups or {}).items()
        }
        self.solver_options = dict(self.solver_options or {})
        self.metadata = dict(self.metadata or {})
        self.constraint_blocks = [
            constraint_block(
                name,
                constraint,
                kind="cvxpy_constraint",
                groups=self.constraint_groups,
            )
            for name, constraint in self.constraints.items()
        ]
        if self.certificate is None:
            self.certificate = RepresentationCertificate(
                representation_kind=self.representation_kind,
                problem_class="cvxpy",
                status="verified",
                source="cvxpy_handle_registration",
                block_mappings={
                    block.id: (
                        RepresentationRef(
                            kind="cvxpy_constraint",
                            identifier=block.name,
                        ),
                    )
                    for block in self.constraint_blocks
                },
                capabilities=(
                    "solve",
                    "scenario_analysis",
                    "objective_comparison",
                    "variable_value_comparison",
                    "dual_comparison_if_available",
                    "block_report",
                ),
                limitations=(
                    "Scenario execution restores parameter values but does not "
                    "restore CVXPY's cached status, primal values, or dual values.",
                    "DPP eligibility and warm-start requests do not prove that "
                    "CVXPY or the selected solver reused internal state.",
                ),
            )
        elif self.certificate.representation_kind != self.representation_kind:
            raise ValueError(
                "certificate.representation_kind must be 'cvxpy_scenario'."
            )
        self._resolve_scenario_solver(cp)

    def _resolve_scenario_solver(self, cp: Any) -> None:
        """Honor the user's solver; opt-in to a fast LP solver; warn on a mismatch.

        For a problem detected as linear: if no solver is configured and the user
        opted in via ``auto_select_solver``, select HiGHS (a dedicated LP solver,
        far faster than the conic/interior-point default for repeated solves). If
        the user explicitly configured a conic/interior-point solver, warn that an
        LP solver would be faster. An explicit non-conic choice is left untouched.
        """
        if not _problem_is_linear(self.problem):
            return
        if self.solver is None:
            if self.auto_select_solver and "HIGHS" in cp.installed_solvers():
                self.solver = "HIGHS"
            return
        if str(self.solver).upper() in _CONIC_SOLVERS:
            warnings.warn(
                f"CVXPY scenario problem is linear but is configured to solve with "
                f"{self.solver!r}, a conic/interior-point solver; a dedicated LP "
                f"solver such as solver='HIGHS' is typically much faster for "
                f"repeated scenario solves (or pass auto_select_solver=True).",
                stacklevel=3,
            )

    def with_removed_block(self, constraint_name: str) -> Any:
        # Structural removal: rebuild the CVXPY problem without the registered
        # block and reinspect/solve it through the same solver. An in-place RHS
        # deactivation is not used even for a constraint whose RHS is a registered
        # cp.Parameter: it stays DPP, but CVXPY forbids an infinite Parameter value
        # ("Parameter value must be real"), so the bound cannot be driven to a truly
        # vacuous one, and a large finite sentinel is an unsound substitute -- it is
        # silently wrong once the problem's scale approaches it and breaks
        # first-order solvers (measured: SCS returned 7.28 for a removal whose exact
        # optimum is 2.0 at sentinel 1e9). Rebuild is exact and structure-free; the
        # removed row is dropped from the solve report entirely. (A user who really
        # wants to slacken a parameter-RHS constraint can still do so explicitly via
        # SetParameter, which carries no exact-removal contract.)
        if self.ablation_callback is None:
            raise ValueError(
                "This CVXPY scenario representation does not support block ablation."
            )
        return self.ablation_callback(str(constraint_name))

    def solve(self, parameter_values: Mapping[str, Any] | None = None, *, options: SolveParameters | None = None, **solve_kwargs: Any) -> SolveResult:
        self._assign_parameters(parameter_values or {})
        solve_options = dict(self.solver_options)
        if options is not None:
            solve_options.update(dict(options.extra_options))
        solve_options.update(solve_kwargs)
        if self.solver is not None and "solver" not in solve_options:
            solve_options["solver"] = self.solver
        diagnostics = _scenario_solve_diagnostics(
            self.problem,
            solve_options,
            solver_error=False,
        )
        requested_solver = solve_options.get("solver", self.solver)

        cp = _import_cvxpy()
        try:
            self.problem.solve(**solve_options)
        except cp.error.SolverError as exc:
            return self._result_from_solver_error(
                exc,
                solve_options=solve_options,
            )

        cvxpy_status = str(self.problem.status)
        status, success = _normalize_status(cvxpy_status)
        solver_used = _solver_used(self.problem, requested_solver)
        diagnostics["cvxpy_compilation_time"] = _compilation_time(self.problem)
        return SolveResult(
            status=status,
            success=success,
            objective_value=_objective_value(self.problem.value),
            primal_solution=_primal_solution(self.variables),
            variable_values=_flatten_named_values(
                self.variables,
                value_attr="value",
                skip_missing=True,
            ),
            constraint_activity={},
            constraint_rhs={},
            constraint_slack={},
            constraint_duals=self._constraint_duals(),
            lower_bound_duals={},
            upper_bound_duals={},
            solver_name=_solver_name(solver_used),
            solve_time=_solve_time(self.problem),
            raw_result=self.problem,
            message=f"CVXPY status: {cvxpy_status}",
            metadata=self._metadata(
                cvxpy_status=cvxpy_status,
                solver_used=solver_used,
                diagnostics=diagnostics,
            ),
        )

    def _assign_parameters(self, parameter_values: Mapping[str, Any]) -> None:
        unknown = sorted(set(parameter_values) - set(self.parameters))
        if unknown:
            raise KeyError(f"Unknown CVXPY parameter name(s): {', '.join(unknown)}")
        for name, value in parameter_values.items():
            self.parameters[name].value = value

    def _snapshot_parameters(self) -> dict[str, Any]:
        return _snapshot_parameter_values(self.parameters)

    def _restore_parameters(self, values: Mapping[str, Any]) -> None:
        _restore_parameter_values(self.parameters, values)

    def _current_parameters(self) -> dict[str, float]:
        return _current_parameter_values(self.parameters)

    def _result_from_solver_error(
        self,
        exc: Exception,
        *,
        solve_options: Mapping[str, Any],
    ) -> SolveResult:
        solver_used = solve_options.get("solver", self.solver)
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
            solve_time=None,
            raw_result=self.problem,
            message=str(exc),
            metadata=self._metadata(
                cvxpy_status="solver_error",
                solver_used=solver_used,
                diagnostics=_scenario_solve_diagnostics(
                    self.problem,
                    solve_options,
                    solver_error=True,
                ),
            ),
        )

    def _metadata(
        self,
        *,
        cvxpy_status: str,
        solver_used: Any,
        diagnostics: Mapping[str, Any],
    ) -> dict[str, Any]:
        metadata = dict(self.metadata)
        metadata.update(
            {
                "representation_kind": self.representation_kind,
                "solver": solver_used,
                "cvxpy_status": cvxpy_status,
                "variable_names": list(self.variables),
                "constraint_names": list(self.constraints),
                "parameter_names": list(self.parameters),
                **dict(diagnostics),
            }
        )
        return metadata

    def _constraint_duals(self) -> dict[str, float]:
        return _flatten_named_values(
            self.constraints,
            value_attr="dual_value",
            skip_missing=True,
        )


# Constraint classes that carry only affine (linear) structure; cone constraints
# (SOC, ExpCone, PSD, ...) are excluded even though their args can be affine.
_LINEAR_CONSTRAINT_TYPES = frozenset({"Inequality", "Equality", "NonPos", "Zero"})
# General conic/interior-point solvers: correct for an LP but slower than a
# dedicated LP solver such as HiGHS over repeated scenario solves.
_CONIC_SOLVERS = frozenset({"CLARABEL", "SCS", "ECOS", "ECOS_BB", "CVXOPT"})


def _problem_is_linear(problem: Any) -> bool:
    if not problem.objective.expr.is_affine():
        return False
    return all(
        type(constraint).__name__ in _LINEAR_CONSTRAINT_TYPES
        and all(arg.is_affine() for arg in constraint.args)
        for constraint in problem.constraints
    )


def _objective_value(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _current_parameter_values(parameters: Mapping[str, Any]) -> dict[str, float]:
    return _flatten_named_values(
        parameters,
        value_attr="value",
        skip_missing=True,
    )


def _snapshot_parameter_values(parameters: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: _copied_parameter_value(getattr(parameter, "value", None))
        for name, parameter in parameters.items()
    }


def _copied_parameter_value(value: Any) -> Any:
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim == 0:
        return array.item()
    return np.array(array, copy=True)


def _restore_parameter_values(parameters: Mapping[str, Any], values: Mapping[str, Any]) -> None:
    for name, parameter in parameters.items():
        parameter.value = _copied_parameter_value(values[name])


def _compilation_time(problem: Any) -> float | None:
    value = getattr(problem, "compilation_time", None)
    if value is None:
        return None
    return float(value)


def _scenario_solve_diagnostics(
    problem: Any,
    solve_options: Mapping[str, Any],
    *,
    solver_error: bool,
) -> dict[str, Any]:
    is_dpp = bool(problem.is_dpp("dcp"))
    ignore_dpp = bool(solve_options.get("ignore_dpp", False))
    warm_start_requested = bool(solve_options.get("warm_start", False))
    if ignore_dpp:
        dpp_reuse_status = "disabled_by_ignore_dpp"
    elif is_dpp:
        dpp_reuse_status = "eligible_unverified"
    else:
        dpp_reuse_status = "unavailable_non_dpp"
    return {
        "cvxpy_is_dpp": is_dpp,
        "cvxpy_dpp_reuse_status": dpp_reuse_status,
        "cvxpy_compilation_time": None,
        "warm_start_requested": warm_start_requested,
        "solver_state_reuse": (
            None
            if solver_error
            else ("requested_unverified" if warm_start_requested else "not_requested")
        ),
    }
