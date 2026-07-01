"""Canonical matrix problems with known optima, reused across the backend tests.

Each builder returns an analysis-ready representation; the companion dict records
the optimum (and a few duals/ranges) so a backend test reads as "solve this, get
that". Keeping them here keeps each backend file short and readable.
"""

from scipy import sparse

from pyoptexplain import (
    LinearMatrixProblemHandle,
    LinearMatrixScenarioRepresentation,
    QuadraticMatrixProblemHandle,
    QuadraticMatrixScenarioRepresentation,
)


def lp_scenario():
    """Structured matrix scenario surface over :func:`lp` for repeated solves."""
    return LinearMatrixScenarioRepresentation.from_matrix(lp())


def milp_scenario():
    return LinearMatrixScenarioRepresentation.from_matrix(milp())


def mixed_scenario():
    """Scenario surface over a program with one inequality and one equality block.

    Removing or relaxing the equality block is structural (it changes a row count),
    so it exercises the reusable-session fallback; the inequality block does not.
    """
    return LinearMatrixScenarioRepresentation.from_matrix(
        LinearMatrixProblemHandle(
            sense="max",
            c=[40.0, 30.0],
            A_ub=[[2.0, 1.0]],
            b_ub=[100.0],
            A_eq=[[1.0, 1.0]],
            b_eq=[50.0],
            bounds=[(0.0, None), (0.0, None)],
            variable_names=["chairs", "tables"],
            inequality_names=["labor"],
            equality_names=["balance"],
        ).linear_representation()
    )


def qp_scenario():
    return QuadraticMatrixScenarioRepresentation.from_matrix(qp())


def miqp_scenario():
    return QuadraticMatrixScenarioRepresentation.from_matrix(miqp())


def lp():
    """max 40·chairs + 30·tables  s.t.  2c+t <= 100 (labor), c+2t <= 80 (material)."""
    return LinearMatrixProblemHandle(
        sense="max",
        c=[40.0, 30.0],
        A_ub=[[2.0, 1.0], [1.0, 2.0]],
        b_ub=[100.0, 80.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["chairs", "tables"],
        inequality_names=["labor", "material"],
    ).linear_representation()


#: Optimum of ``lp()`` (both constraints bind; both variables basic).
LP = {
    "objective": 2200.0,
    "chairs": 40.0,
    "tables": 20.0,
    "labor_dual": 50.0 / 3.0,
    "material_dual": 20.0 / 3.0,
    "labor_rhs_range": (40.0, 160.0),
    "chairs_obj_range": (15.0, 60.0),
}


def milp():
    """max 2x + y  s.t.  x+y <= 3,  x binary, y integer in [0, 3]."""
    return LinearMatrixProblemHandle(
        sense="max",
        c=[2.0, 1.0],
        variable_types=["binary", "integer"],
        A_ub=[[1.0, 1.0]],
        b_ub=[3.0],
        bounds=[(0.0, 1.0), (0.0, 3.0)],
        variable_names=["x", "y"],
        inequality_names=["budget"],
    ).linear_representation()


#: Optimum of ``milp()`` (x=1, y=2).
MILP = {"objective": 4.0}


def qp():
    """min x² + y² − 2x − 4y + 3  s.t.  x + y <= 2.5  (capacity binds)."""
    return QuadraticMatrixProblemHandle(
        sense="min",
        Q=sparse.csr_matrix([[2.0, 0.0], [0.0, 2.0]]),  # CSR so session-reuse tests compose
        c=[-2.0, -4.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[2.5],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["capacity"],
        objective_constant=3.0,
    ).quadratic_representation()


#: Optimum of ``qp()`` (x=0.75, y=1.75).
QP = {"objective": -1.875, "x": 0.75, "y": 1.75, "capacity_dual": -0.5}


def miqp():
    """min x² + y² − 3x − 4y  s.t.  x + y <= 3,  x integer >= 0, y binary."""
    return QuadraticMatrixProblemHandle(
        sense="min",
        Q=[[2.0, 0.0], [0.0, 2.0]],
        c=[-3.0, -4.0],
        variable_types=["integer", "binary"],
        A_ub=[[1.0, 1.0]],
        b_ub=[3.0],
        bounds=[(0.0, None), (0.0, 1.0)],
        variable_names=["production", "open"],
        inequality_names=["capacity"],
    ).quadratic_representation()


#: Optimum of ``miqp()``.
MIQP = {"objective": -5.0}


def infeasible_lp():
    """x <= 0 and x >= 1 — no feasible point."""
    return LinearMatrixProblemHandle(
        sense="min",
        c=[1.0],
        A_ub=[[1.0], [-1.0]],
        b_ub=[0.0, -1.0],
        bounds=[(None, None)],
        variable_names=["x"],
        inequality_names=["upper", "lower"],
    ).linear_representation()


def unbounded_lp():
    """max x with no upper bound."""
    return LinearMatrixProblemHandle(
        sense="max", c=[1.0], bounds=[(None, None)], variable_names=["x"]
    ).linear_representation()
