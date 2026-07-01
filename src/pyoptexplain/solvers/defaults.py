"""Internal default backend selection for matrix representations."""

from __future__ import annotations

from pyoptexplain.representations.linear_matrix import LinearMatrixRepresentation
from pyoptexplain.representations.quadratic_matrix import QuadraticMatrixRepresentation
from pyoptexplain.core.solvers import SolverBackend


def default_backend_for(representation: object) -> SolverBackend:
    """Return and validate the intentional default matrix backend."""
    if isinstance(representation, LinearMatrixRepresentation):
        from pyoptexplain.solvers.highs import HiGHSBackend

        backend = HiGHSBackend()
    elif isinstance(representation, QuadraticMatrixRepresentation):
        if representation.is_mip:
            from pyoptexplain.solvers.scip import SCIPBackend

            backend = SCIPBackend()
        else:
            from pyoptexplain.solvers.osqp import OSQPBackend

            backend = OSQPBackend()
    else:
        raise TypeError(
            "Default backend selection requires LinearMatrixRepresentation or "
            "QuadraticMatrixRepresentation."
        )
    backend.ensure_available()
    return backend
