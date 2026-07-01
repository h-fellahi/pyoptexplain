"""Problem handle abstractions."""

from pyoptexplain.core.handles import ProblemHandle
from pyoptexplain.handles.basic import BasicProblemHandle
from pyoptexplain.handles.cplex import CplexProblemHandle, UnsupportedCplexStructureError
from pyoptexplain.handles.cvxpy import CvxpyProblemHandle, UnsupportedCvxpyStructureError
from pyoptexplain.handles.gurobi import GurobiProblemHandle, UnsupportedGurobiStructureError
from pyoptexplain.handles.linear_matrix import (
    LinearConstraintBlockInput,
    LinearMatrixProblemHandle,
)
from pyoptexplain.handles.ortools import (
    OrToolsProblemHandle,
    UnsupportedOrToolsStructureError,
)
from pyoptexplain.handles.pyomo import PyomoProblemHandle, UnsupportedPyomoStructureError
from pyoptexplain.handles.quadratic_matrix import QuadraticMatrixProblemHandle

__all__ = [
    "BasicProblemHandle",
    "CplexProblemHandle",
    "CvxpyProblemHandle",
    "GurobiProblemHandle",
    "LinearConstraintBlockInput",
    "LinearMatrixProblemHandle",
    "OrToolsProblemHandle",
    "ProblemHandle",
    "PyomoProblemHandle",
    "QuadraticMatrixProblemHandle",
    "UnsupportedCplexStructureError",
    "UnsupportedCvxpyStructureError",
    "UnsupportedGurobiStructureError",
    "UnsupportedOrToolsStructureError",
    "UnsupportedPyomoStructureError",
]
