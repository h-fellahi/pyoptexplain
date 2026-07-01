"""Unit tests for ``BasicProblemHandle``.

The basic handle wraps a generic native object that only exposes observable
behavior. Its job: expose exactly one representation (the basic one), solve
through it, and refuse to masquerade as a richer handle. ``Analyzer`` must be
given an explicit representation, never a handle.
"""

import pytest

from pyoptexplain.analysis.analyzer import Analyzer
from pyoptexplain.core import SolveResult
from pyoptexplain.handles import BasicProblemHandle
from pyoptexplain.representations import BasicProblemRepresentation


def basic_result():
    return SolveResult(
        status="optimal",
        success=True,
        objective_value=12.0,
        primal_solution=None,
        variable_values={"x": 2.0, "y": 5.0},
        constraint_activity={"capacity": 7.0},
        constraint_rhs={"capacity": 7.0},
        constraint_slack={"capacity": 0.0},
        constraint_duals={"capacity": 1.5},
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name="custom-solver",
        message="solved by custom object",
    )


def test_basic_handle_exposes_basic_representation_only():
    handle = BasicProblemHandle(solve_callback=basic_result)

    assert handle.basic_representation().representation_kind == "basic_representation"
    assert handle.solve().objective_value == pytest.approx(12.0)
    assert not hasattr(handle, "default_representation")
    assert not hasattr(handle, "to_representation")
    assert not hasattr(handle, "available_representations")
    with pytest.raises(TypeError, match="Choose an explicit representation"):
        Analyzer(handle)


def test_analyzer_rejects_a_solver_backend_on_a_basic_representation():
    # Matrix backends solve matrix representations only; a basic representation
    # solves through its native solver, so an explicit backend is rejected at
    # construction (the returned analyzer is a BasicAnalyzer).
    from pyoptexplain.solvers import OSQPBackend

    representation = BasicProblemHandle(solve_callback=basic_result).basic_representation()
    with pytest.raises(ValueError, match="only supported for matrix representations"):
        Analyzer(representation, backend=OSQPBackend())


def test_analyzer_rejects_a_handle_and_accepts_an_explicit_representation():
    representation = BasicProblemRepresentation(solve_callback=basic_result)

    class StubHandle:
        @property
        def constraint_blocks(self):
            return []

        def basic_representation(self):
            return representation

        def solve(self):
            return representation.solve()

    with pytest.raises(TypeError, match="Choose an explicit representation"):
        Analyzer(StubHandle())
    assert Analyzer(representation).solve().solver_name == "custom-solver"


def test_basic_handle_threads_constraint_groups_into_its_representation():
    handle = BasicProblemHandle(
        solve_callback=basic_result,
        constraint_groups={"caps": ["capacity"]},
    )
    representation = handle.basic_representation()
    assert representation.constraint_groups == {"caps": ["capacity"]}
