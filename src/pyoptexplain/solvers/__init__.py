"""Solver backends."""

from pyoptexplain.core.solvers import (
    BackendDependencyError,
    NoDefaultBackendError,
    SolveParameters,
    SolverBackend,
    SolverCapabilities,
    SupportInfo,
    UnsupportedProblemError,
)
from pyoptexplain.solvers.gurobi import GurobiBackend
from pyoptexplain.solvers.highs import HiGHSBackend
from pyoptexplain.solvers.osqp import OSQPBackend
from pyoptexplain.solvers.cplex import CPLEXBackend
from pyoptexplain.solvers.scip import SCIPBackend

__all__ = [
    "BackendDependencyError",
    "CPLEXBackend",
    "GurobiBackend",
    "HiGHSBackend",
    "NoDefaultBackendError",
    "OSQPBackend",
    "SCIPBackend",
    "SolveParameters",
    "SolverBackend",
    "SolverCapabilities",
    "SupportInfo",
    "UnsupportedProblemError",
]
