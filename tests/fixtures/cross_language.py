"""The canonical cross-language problem, authored once and reused.

``min x + y`` subject to ``abs(x) <= 1`` (block ``abs_constr``) and ``y >= 0``
(block ``nonneg_constr``); the optimum is ``x = -1, y = 0, obj = -1``.

``abs_constr`` is deliberately an absolute-value limit so that it lowers to
several canonical rows (an LP-producing ``cp.abs`` atom in CVXPY, two explicit
rows in Pyomo/Gurobi) — exercising block→multi-row mappings.

Each builder imports its modeling language lazily so importing this module never
pulls in an optional dependency; absent ones skip via ``pytest.importorskip``.
"""

from __future__ import annotations

import pytest

#: Optimum shared by every language and representation of the problem.
OPTIMUM = {"objective": -1.0, "x": -1.0, "y": 0.0}

#: The two user-level constraint block names registered in every language.
BLOCK_NAMES = {"abs_constr", "nonneg_constr"}


def cvxpy_lp_handle():
    cp = pytest.importorskip("cvxpy")
    from pyoptexplain.handles.cvxpy import CvxpyProblemHandle

    x = cp.Variable(name="x")
    y = cp.Variable(name="y")
    abs_constr = cp.abs(x) <= 1
    nonneg_constr = y >= 0
    problem = cp.Problem(cp.Minimize(x + y), [abs_constr, nonneg_constr])
    return CvxpyProblemHandle(
        problem,
        variables={"x": x, "y": y},
        constraints={"abs_constr": abs_constr, "nonneg_constr": nonneg_constr},
    )


def pyomo_lp_handle():
    pyo = pytest.importorskip("pyomo.environ")
    from pyoptexplain.handles.pyomo import PyomoProblemHandle

    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()
    model.abs_constr = pyo.Constraint(
        [0, 1], rule=lambda m, i: m.x <= 1 if i == 0 else -m.x <= 1
    )
    model.nonneg_constr = pyo.Constraint(expr=model.y >= 0)
    model.objective = pyo.Objective(expr=model.x + model.y, sense=pyo.minimize)
    return PyomoProblemHandle(
        model,
        solver="highs",
        constraints={"abs_constr": model.abs_constr, "nonneg_constr": model.nonneg_constr},
    )


def ortools_lp_handle():
    pywraplp = pytest.importorskip("ortools.linear_solver.pywraplp")
    from pyoptexplain.handles.ortools import OrToolsProblemHandle

    solver = pywraplp.Solver.CreateSolver("GLOP")
    infinity = solver.infinity()
    x = solver.NumVar(-infinity, infinity, "x")
    y = solver.NumVar(-infinity, infinity, "y")
    abs_constr = solver.Constraint(-1.0, 1.0, "abs_constr")  # -1 <= x <= 1 -> two rows
    abs_constr.SetCoefficient(x, 1.0)
    nonneg_constr = solver.Constraint(0.0, infinity, "nonneg_constr")
    nonneg_constr.SetCoefficient(y, 1.0)
    objective = solver.Objective()
    objective.SetCoefficient(x, 1.0)
    objective.SetCoefficient(y, 1.0)
    objective.SetMinimization()
    return OrToolsProblemHandle(
        solver,
        variables={"x": x, "y": y},
        constraints={"abs_constr": abs_constr, "nonneg_constr": nonneg_constr},
    )


def cplex_lp_handle():
    Model = pytest.importorskip("docplex.mp.model").Model
    from pyoptexplain.handles.cplex import CplexProblemHandle

    model = Model(name="cross_language")
    x = model.continuous_var(lb=-model.infinity, name="x")
    y = model.continuous_var(lb=-model.infinity, name="y")
    abs_constr = model.add_range(-1, x, 1, "abs_constr")  # -1 <= x <= 1 -> two rows
    nonneg_constr = model.add_constraint(y >= 0, ctname="nonneg_constr")
    model.minimize(x + y)
    return CplexProblemHandle(
        model,
        variables={"x": x, "y": y},
        constraints={"abs_constr": abs_constr, "nonneg_constr": nonneg_constr},
    )


def gurobi_lp_handle():
    gp = pytest.importorskip("gurobipy")
    import numpy as np
    from scipy import sparse

    from pyoptexplain.handles.gurobi import GurobiProblemHandle

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(lb=-gp.GRB.INFINITY, name="x")
    y = model.addVar(lb=-gp.GRB.INFINITY, name="y")
    abs_constr = model.addMConstr(
        sparse.csr_matrix([[1.0], [-1.0]]),
        gp.MVar.fromlist([x]),
        "<",
        np.array([1.0, 1.0]),
        name="abs_constr",
    )
    nonneg_constr = model.addConstr(y >= 0, name="nonneg_constr")
    model.setObjective(x + y, gp.GRB.MINIMIZE)
    return GurobiProblemHandle(
        model,
        variables={"x": x, "y": y},
        constraints={"abs_constr": abs_constr, "nonneg_constr": nonneg_constr},
    )
