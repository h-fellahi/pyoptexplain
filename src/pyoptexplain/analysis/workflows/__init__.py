"""Analysis workflows: scenarios, batches, grids, robustness, sensitivity.

Each module orchestrates one kind of post-optimality study by consuming
representations and producing analyzer-facing tables or result objects.
"""

from pyoptexplain.analysis.workflows.grid import GridAxis, GridResult
from pyoptexplain.analysis.workflows.robustness import (
    LocalStabilityThresholds,
    PerturbationPlan,
    PerturbationRobustnessResult,
)

__all__ = [
    "GridAxis",
    "GridResult",
    "LocalStabilityThresholds",
    "PerturbationPlan",
    "PerturbationRobustnessResult",
]
