"""Core data types and protocols for pyoptexplain."""

from pyoptexplain.core.blocks import (
    ConstraintBlock,
    VariableBlock,
    block_by_name,
    constraint_block,
    group_for,
    variable_block,
    variable_block_by_name,
)
from pyoptexplain.core.certificates import RepresentationCertificate, RepresentationRef
from pyoptexplain.core.handles import ProblemHandle
from pyoptexplain.core.representations import (
    AnalysisRepresentation,
    BlockObservationProvider,
)
from pyoptexplain.core.results import SolveResult, UnsupportedFeature
from pyoptexplain.core.changes import (
    ChangeObjectiveCoefficient,
    ChangeVariableBounds,
    ScaleQuadraticDiagonal,
    ScaleQuadraticObjective,
    ScenarioCase,
    ScenarioChange,
    SetObjectiveCoefficient,
    SetParameter,
    SetVariableBounds,
)
from pyoptexplain.core.solvers import (
    NORMALIZED_SOLVE_STATUSES,
    SUCCESSFUL_SOLVE_STATUSES,
    BackendDependencyError,
    NoDefaultBackendError,
    SolveParameters,
    SolverBackend,
    SolverCapabilities,
    SupportInfo,
    UnsupportedProblemError,
    is_successful_status,
)

__all__ = [
    "AnalysisRepresentation",
    "BackendDependencyError",
    "BlockObservationProvider",
    "ChangeObjectiveCoefficient",
    "ChangeVariableBounds",
    "ConstraintBlock",
    "NORMALIZED_SOLVE_STATUSES",
    "NoDefaultBackendError",
    "ProblemHandle",
    "RepresentationCertificate",
    "RepresentationRef",
    "SUCCESSFUL_SOLVE_STATUSES",
    "ScaleQuadraticDiagonal",
    "ScaleQuadraticObjective",
    "ScenarioCase",
    "ScenarioChange",
    "SetObjectiveCoefficient",
    "SetParameter",
    "SetVariableBounds",
    "SolveParameters",
    "SolveResult",
    "SolverBackend",
    "SolverCapabilities",
    "SupportInfo",
    "UnsupportedFeature",
    "UnsupportedProblemError",
    "VariableBlock",
    "block_by_name",
    "constraint_block",
    "group_for",
    "is_successful_status",
    "variable_block",
    "variable_block_by_name",
]
