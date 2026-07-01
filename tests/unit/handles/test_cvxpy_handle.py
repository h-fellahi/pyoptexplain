"""Unit tests for ``CvxpyProblemHandle``.

Inspection routes each supported problem class (LP/MILP/QP/MIQP) to a verified
representation; it refuses an unsupported structure rather than guessing, while
the basic representation still solves natively. The cross-language harness
additionally checks that the LP path agrees with the other modeling languages.
"""

import pytest

from conftest import requires_gurobi
from pyoptexplain import Analyzer, UnsupportedCvxpyStructureError
from pyoptexplain.solvers import GurobiBackend

cp = pytest.importorskip("cvxpy")

from pyoptexplain.handles.cvxpy import CvxpyProblemHandle


# --- Inspections ------------------------------------------------------------

def test_lp_inspection():
    x = cp.Variable(name="x")
    y = cp.Variable(name="y")
    capacity = x + y <= 3.0
    balance = x - y == 0.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x + 2 * y), [capacity, balance]),
        variables={"x": x, "y": y},
        constraints={"capacity": capacity, "balance": balance},
    )

    representation = handle.linear_representation()

    assert representation.certificate.problem_class == "lp"
    assert representation.certificate.source == "cvxpy_lp_inspection"
    assert Analyzer(representation).solve().objective_value == pytest.approx(4.5)


def test_milp_inspection():
    x = cp.Variable(integer=True, name="x")
    cap = x <= 3
    floor = x >= 0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x), [cap, floor]),
        variables={"x": x},
        constraints={"cap": cap, "floor": floor},
    )

    representation = handle.linear_representation()

    assert representation.certificate.problem_class == "milp"
    assert representation.certificate.source == "cvxpy_milp_inspection"
    assert Analyzer(representation).solve().objective_value == pytest.approx(3.0)


def test_qp_inspection():
    x = cp.Variable(name="x")
    y = cp.Variable(name="y")
    demand = x + y >= 1
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(cp.square(x - 2) + cp.square(y)), [demand]),
        variables={"x": x, "y": y},
        constraints={"demand": demand},
    )

    representation = handle.quadratic_representation()

    assert representation.certificate.problem_class == "qp"
    assert representation.certificate.source == "cvxpy_qp_inspection"
    assert Analyzer(representation).solve().objective_value == pytest.approx(0.0, abs=1e-6)


@requires_gurobi
def test_miqp_inspection():
    # CVXPY MIQP snapshot extraction canonicalizes through a Gurobi target.
    x = cp.Variable(integer=True, name="x")
    floor = x >= 1
    cap = x <= 3
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(cp.square(x - 2)), [floor, cap]),
        variables={"x": x},
        constraints={"floor": floor, "cap": cap},
    )

    representation = handle.quadratic_representation()

    assert representation.certificate.problem_class == "miqp"
    assert representation.certificate.source == "cvxpy_miqp_inspection"
    # solve with Gurobi (already required here) rather than the default SCIP backend
    assert Analyzer(representation, backend=GurobiBackend()).solve().objective_value == pytest.approx(0.0, abs=1e-6)


# --- Rejection and basic path -----------------------------------------------

def test_inspection_rejects_wrong_and_unsupported_structure():
    x = cp.Variable(name="x")
    y = cp.Variable(name="y")
    demand = x + y >= 1
    qp = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(cp.square(x - 2) + cp.square(y)), [demand]),
        variables={"x": x, "y": y},
        constraints={"demand": demand},
    )
    with pytest.raises(UnsupportedCvxpyStructureError, match="affine objective"):
        qp.linear_representation()

    z = cp.Variable(name="z", nonneg=True)
    floor = z >= 1
    cubic = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(cp.power(z, 3)), [floor]),
        variables={"z": z},
        constraints={"floor": floor},
    )
    with pytest.raises(UnsupportedCvxpyStructureError):
        cubic.quadratic_representation()
    assert cubic.basic_representation().solve().status == "optimal"


def test_basic_solve_and_ablation_do_not_mutate_the_problem():
    x = cp.Variable(name="x")
    y = cp.Variable(name="y")
    abs_constr = cp.abs(x) <= 1
    nonneg = y >= 0
    problem = cp.Problem(cp.Minimize(x + y), [abs_constr, nonneg])
    analyzer = Analyzer(
        CvxpyProblemHandle(
            problem,
            variables={"x": x, "y": y},
            constraints={"abs_constr": abs_constr, "nonneg": nonneg},
        ).basic_representation()
    )

    assert analyzer.solve().objective_value == pytest.approx(-1.0)
    assert analyzer.ablate_constraint("nonneg").result.status == "unbounded"
    assert len(problem.constraints) == 2  # the original problem is untouched


def test_basic_representation_solves_a_nonlinear_convex_problem_via_its_native_solver():
    # Convex but neither linear nor quadratic (exponential cone): matrix
    # inspection is unavailable, yet the basic representation solves it through
    # cvxpy's chosen solver (here CLARABEL) and still supports block studies.
    x = cp.Variable(name="x", nonneg=True)
    budget = cp.exp(x) <= 10.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x), [budget]),
        variables={"x": x},
        constraints={"budget": budget},
        solver="CLARABEL",
    )
    analyzer = Analyzer(handle.basic_representation())

    with pytest.raises(UnsupportedCvxpyStructureError):
        handle.linear_representation()
    base = analyzer.solve()
    assert base.status == "optimal"
    assert base.solver_name == "cvxpy:CLARABEL"
    assert base.variable_values["x"] == pytest.approx(2.302585, abs=1e-4)  # ln 10
    # ablating the only binding constraint makes the basic problem unbounded
    assert analyzer.ablate_constraint("budget").result.status == "unbounded"
