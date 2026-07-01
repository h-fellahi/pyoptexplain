"""Solver backend abstractions and shared status vocabulary."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pyoptexplain.core.results import SolveResult


# --- Status vocabulary ------------------------------------------------------

NORMALIZED_SOLVE_STATUSES = frozenset(
    {
        "optimal",
        "optimal_inaccurate",
        "infeasible",
        "unbounded",
        "infeasible_or_unbounded",
        "time_limit",
        "node_limit",
        "gap_limit",
        "solution_limit",
        "memory_limit",
        "interrupted",
        "solver_error",
        "unknown",
    }
)

SUCCESSFUL_SOLVE_STATUSES = frozenset({"optimal", "optimal_inaccurate"})


def is_successful_status(status: str) -> bool:
    """Return whether a normalized status represents a successful solve."""
    return status in SUCCESSFUL_SOLVE_STATUSES


# --- Capabilities and support info ------------------------------------------

@dataclass(frozen=True)
class SolverCapabilities:
    supports_lp: bool = False
    supports_qp: bool = False
    supports_mip: bool = False
    supports_miqp: bool = False
    supports_slacks: bool = False
    supports_lp_duals: bool = False
    supports_qp_duals: bool = False
    supports_lp_reduced_costs: bool = False
    supports_lp_basis_status: bool = False
    supports_lp_rhs_ranges: bool = False
    supports_lp_objective_ranges: bool = False
    supports_warm_start: bool = False
    supports_reusable_sessions: bool = False


@dataclass(frozen=True)
class SupportInfo:
    supported: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class UnsupportedProblemError(ValueError):
    """Raised when a backend cannot solve a representation."""

    def __init__(self, backend_name: str, support: SupportInfo) -> None:
        self.backend_name = backend_name
        self.support = support
        reasons = "; ".join(support.reasons) or "problem is not supported"
        super().__init__(f"{backend_name} does not support this problem: {reasons}")


class BackendDependencyError(ImportError):
    """Raised when a selected backend's required package is unavailable."""


class NoDefaultBackendError(RuntimeError):
    """Raised when pyoptexplain intentionally has no default backend."""


# --- Solve parameters and sensitivity data ----------------------------------

@dataclass(frozen=True)
class SolveParameters:
    time_limit: float | None = None
    presolve: bool | None = None
    feasibility_tolerance: float | None = None
    optimality_tolerance: float | None = None
    relative_mip_gap: float | None = None
    absolute_mip_gap: float | None = None
    node_limit: int | None = None
    extra_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _ClassicalSensitivityData:
    """Normalized solver-native LP sensitivity values."""

    reduced_costs: np.ndarray | None = None
    variable_basis_codes: np.ndarray | None = None
    row_basis_codes: np.ndarray | None = None
    rhs_range_lower: np.ndarray | None = None
    rhs_range_upper: np.ndarray | None = None
    objective_range_lower: np.ndarray | None = None
    objective_range_upper: np.ndarray | None = None
    unavailable_reason: str | None = None
    basis_unavailable_reason: str | None = None


# --- Solver backend protocol ------------------------------------------------

class SolverBackend(ABC):
    name: str
    capabilities: SolverCapabilities

    @abstractmethod
    def supports(self, representation: object) -> SupportInfo:
        ...

    @abstractmethod
    def solve(self, representation: object, options: SolveParameters | None = None) -> SolveResult:
        ...

    def ensure_supported(self, representation: object) -> None:
        support = self.supports(representation)
        if not support.supported:
            raise UnsupportedProblemError(self.name, support)

    def ensure_available(self) -> None:
        """Validate that this backend's runtime dependency is available."""

    def _extract_classical_sensitivity(
        self,
        representation: object,
        result: SolveResult,
    ) -> _ClassicalSensitivityData:
        return _ClassicalSensitivityData(
            unavailable_reason=f"Backend {self.name!r} does not expose classical LP sensitivity."
        )

    def _solve_for_classical_sensitivity_basis(
        self,
        representation: object,
        options: SolveParameters,
    ) -> SolveResult:
        raise NotImplementedError(
            f"Backend {self.name!r} does not support an explicit basis-producing solve."
        )
