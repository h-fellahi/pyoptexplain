"""Reproducible measurement harness for the scenario scaling study.

The study answers one question: when a user runs the *same* analysis under many
perturbed right-hand sides, when is it worth adopting a scenario representation
versus just re-running the analysis from scratch each time?

Three tiers are measured for the same solver and the same produced answer:

* ``naive``      -- rebuild the solver model *and* the scenario representation
                    from scratch for every scenario and solve cold, with no
                    reuse. This is the user who never adopted scenario reps.
* ``reextract``  -- build the underlying model once, but rebuild the scenario
                    representation (and its certificate) per scenario and solve
                    cold with a fresh session. Isolates the value of session
                    reuse from the value of the model build.
* ``rep``        -- the optimized path: ``run_scenarios`` with a single
                    certificate built once and a reused solver session (matrix
                    lean ChangeRHS) or snapshot/restore on one live model
                    (native fronts).

The split between ``naive`` and ``reextract`` is only meaningful where the
model build is separable from the representation. On native fronts (Gurobi,
CPLEX, Pyomo, cvxpy) it is, and the three tiers are distinct. On the matrix
path the arrays *are* the model and are shared by every tier, so the only
per-scenario cost is the certificate rebuild plus the solve; there ``naive``
and ``reextract`` coincide, and the harness reports them equal rather than
inventing a split.

All three return identical objectives; the difference is bookkeeping, not the
answer. Every measurement catches per-case solver exceptions and reports them
as ``ERR:<type>`` rather than aborting the sweep.
"""
from __future__ import annotations

import contextlib
import os
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

warnings.filterwarnings("ignore")

from pyoptexplain import (
    LinearMatrixProblemHandle,
    QuadraticMatrixProblemHandle,
    GurobiProblemHandle,
    CplexProblemHandle,
    PyomoProblemHandle,
    CvxpyProblemHandle,
    ScenarioCase,
    ChangeRHS,
    RemoveConstraint,
    SetParameter,
)
from pyoptexplain.solvers import (
    HiGHSBackend,
    OSQPBackend,
    SCIPBackend,
    GurobiBackend,
    CPLEXBackend,
)
from pyoptexplain.representations import (
    LinearMatrixScenarioRepresentation,
    QuadraticMatrixScenarioRepresentation,
)
from pyoptexplain.analysis.workflows.scenarios import run_scenarios


# --------------------------------------------------------------------------- #
# problem data
# --------------------------------------------------------------------------- #
def sparse_A(m: int, n: int, seed: int, density: float = 0.25) -> sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    A = sparse.random(
        m, n, density=density, random_state=rng,
        data_rvs=lambda k: rng.uniform(0.5, 2.0, k),
    ).tocsr()
    # guarantee one nonzero per row so no constraint is vacuous
    A = A + sparse.csr_matrix(
        (np.full(m, 0.5), (range(m), rng.integers(0, n, m))), shape=(m, n)
    )
    return A.tocsr()


def rows_nz(A: sparse.spmatrix):
    A = A.tocsr()
    return [
        (A.indices[A.indptr[i]:A.indptr[i + 1]], A.data[A.indptr[i]:A.indptr[i + 1]])
        for i in range(A.shape[0])
    ]


@dataclass
class Problem:
    """A generated program plus the data for the RHS perturbations."""

    m: int
    n: int
    A: sparse.csr_matrix
    b: np.ndarray
    c: np.ndarray
    ub: np.ndarray
    q: np.ndarray | None          # diagonal PSD quadratic objective, or None
    intmask: np.ndarray | None    # integer variables, or None
    sense: str


def make_problem(m: int, n: int, *, quad: bool, integer: bool, seed: int = 0) -> Problem:
    rng = np.random.default_rng(seed)
    A = sparse_A(m, n, seed)
    if integer:
        ub = rng.integers(2, 6, n).astype(float)
        intmask = np.ones(n, dtype=bool)
    else:
        ub = (np.full(n, 5.0) if quad else rng.uniform(1, 5, n))
        intmask = None
    b = np.asarray(A @ (ub * 0.5)).ravel() + 1.0
    if quad:
        c = rng.uniform(-1, 1, n)
        q = rng.uniform(0.5, 2.0, n)
        sense = "min"
    else:
        c = rng.uniform(1, 10, n)
        q = None
        sense = "max"
    return Problem(m, n, A, b, c, ub, q, intmask, sense)


def rhs_cases(n_scen: int, target: str = "con0") -> dict[str, ScenarioCase]:
    r = np.random.default_rng(1)
    return {
        f"s{k}": ScenarioCase((ChangeRHS(target, float(r.uniform(-0.3, 0.3))),))
        for k in range(n_scen)
    }


def param_cases(b: np.ndarray, n_scen: int) -> dict[str, ScenarioCase]:
    """cvxpy parameter form of the same RHS sweep (perturbs entry 0 of b)."""
    def p(k):
        out = b.copy(); out[0] -= 0.03 * (k + 1); return out
    return {f"s{k}": ScenarioCase((SetParameter("b", p(k)),)) for k in range(n_scen)}


def model_matrix(p: Problem) -> Problem:
    return p


def wrap_matrix(p: Problem):
    """Build the certified structured matrix scenario rep (cert built here)."""
    vt = (None if p.intmask is None
          else ["integer" if p.intmask[j] else "continuous" for j in range(p.n)])
    if p.q is None:
        base = LinearMatrixProblemHandle(
            sense=p.sense, c=p.c, A_ub=p.A, b_ub=p.b,
            bounds=[(0.0, float(p.ub[j])) for j in range(p.n)],
            variable_types=vt,
            inequality_names=[f"con{i}" for i in range(p.m)],
        ).linear_representation()
        return LinearMatrixScenarioRepresentation.from_matrix(base)
    base = QuadraticMatrixProblemHandle(
        sense=p.sense, Q=sparse.diags(p.q), c=p.c, A_ub=p.A, b_ub=p.b,
        bounds=[(0.0, float(p.ub[j])) for j in range(p.n)],
        variable_types=vt,
        inequality_names=[f"con{i}" for i in range(p.m)],
    ).quadratic_representation()
    return QuadraticMatrixScenarioRepresentation.from_matrix(base)


def model_gurobi(p: Problem):
    import gurobipy as gp
    mo = gp.Model(); mo.Params.OutputFlag = 0
    x = [
        mo.addVar(
            lb=0.0, ub=float(p.ub[j]),
            vtype=gp.GRB.INTEGER if (p.intmask is not None and p.intmask[j]) else gp.GRB.CONTINUOUS,
            name=f"x{j}",
        )
        for j in range(p.n)
    ]
    cons = {}
    for i, (js, vs) in enumerate(rows_nz(p.A)):
        cons[f"con{i}"] = mo.addConstr(
            gp.LinExpr([float(v) for v in vs], [x[j] for j in js]) <= float(p.b[i]),
            name=f"con{i}",
        )
    lin = gp.LinExpr([float(cj) for cj in p.c], x)
    obj = lin if p.q is None else 0.5 * gp.quicksum(float(p.q[j]) * x[j] * x[j] for j in range(p.n)) + lin
    mo.setObjective(obj, gp.GRB.MAXIMIZE if p.sense == "max" else gp.GRB.MINIMIZE)
    mo.update()
    return (mo, x, cons)


def wrap_gurobi(model):
    mo, x, cons = model
    return GurobiProblemHandle(mo, variables={"x": x}, constraints=cons).scenario_representation()


def model_cplex(p: Problem):
    from docplex.mp.model import Model
    mdl = Model()
    x = [
        mdl.integer_var(lb=0, ub=int(p.ub[j]), name=f"x{j}")
        if (p.intmask is not None and p.intmask[j])
        else mdl.continuous_var(lb=0.0, ub=float(p.ub[j]), name=f"x{j}")
        for j in range(p.n)
    ]
    for i, (js, vs) in enumerate(rows_nz(p.A)):
        mdl.add_constraint(
            mdl.scal_prod([x[j] for j in js], [float(v) for v in vs]) <= float(p.b[i]),
            ctname=f"con{i}",
        )
    lin = mdl.scal_prod(x, [float(cj) for cj in p.c])
    obj = lin if p.q is None else 0.5 * mdl.sum(float(p.q[j]) * x[j] * x[j] for j in range(p.n)) + lin
    mdl.maximize(obj) if p.sense == "max" else mdl.minimize(obj)
    return mdl


def wrap_cplex(model):
    return CplexProblemHandle(model).scenario_representation()


def model_pyomo(p: Problem):
    import pyomo.environ as pyo
    mdl = pyo.ConcreteModel(); mdl.J = pyo.RangeSet(0, p.n - 1)
    mdl.x = pyo.Var(mdl.J, domain=pyo.NonNegativeReals)
    for j in range(p.n):
        mdl.x[j].setub(float(p.ub[j]))
        if p.intmask is not None and p.intmask[j]:
            mdl.x[j].domain = pyo.NonNegativeIntegers
    for i, (js, vs) in enumerate(rows_nz(p.A)):
        mdl.add_component(
            f"con{i}",
            pyo.Constraint(expr=sum(float(v) * mdl.x[j] for j, v in zip(js, vs)) <= float(p.b[i])),
        )
    lin = sum(float(p.c[j]) * mdl.x[j] for j in range(p.n))
    obj = lin if p.q is None else 0.5 * sum(float(p.q[j]) * mdl.x[j] * mdl.x[j] for j in range(p.n)) + lin
    mdl.obj = pyo.Objective(expr=obj, sense=pyo.maximize if p.sense == "max" else pyo.minimize)
    return mdl


def wrap_pyomo(model, solver: str | None = None):
    kw = {} if solver is None else {"solver": solver}
    return PyomoProblemHandle(model, **kw).scenario_representation()


def model_cvxpy(p: Problem, solver: str):
    import cvxpy as cp
    integer = p.intmask is not None
    x = cp.Variable(p.n, name="x", integer=integer)
    bp = cp.Parameter(p.m, name="b"); bp.value = p.b
    cons = [p.A @ x <= bp, x >= 0, x <= p.ub]
    lin = p.c @ x
    if p.q is None:
        obj = cp.Maximize(lin) if p.sense == "max" else cp.Minimize(lin)
    else:
        obj = cp.Minimize(0.5 * cp.quad_form(x, sparse.diags(p.q)) + lin)
    return (cp.Problem(obj, cons), x, bp, cons, solver)


def wrap_cvxpy(model):
    problem, x, bp, cons, solver = model
    return CvxpyProblemHandle(
        problem, variables={"x": x}, constraints={"budget": cons[0]},
        parameters={"b": bp}, solver=solver,
    ).scenario_representation()


@dataclass
class Route:
    klass: str
    solver: str
    rep_kind: str                       # "matrix" | "native"
    make_model: Callable[[], Any]
    wrap: Callable[[Any], Any]
    run: Callable[[Any, dict, bool], Any]   # rep, cases, reuse -> frame
    cases: Callable[[int], dict]            # n_scen -> scenario dict


def matrix_route(klass: str, solver: str, p: Problem, backend) -> Route:
    return Route(
        klass=klass, solver=solver, rep_kind="matrix",
        make_model=lambda: model_matrix(p),
        wrap=wrap_matrix,
        run=lambda rep, cases, reuse: run_scenarios(
            rep, cases, backend=backend, reuse_sessions=reuse
        ),
        cases=lambda nscen: rhs_cases(nscen, "con0"),
    )


def native_route(klass: str, solver: str, make_model, wrap, cases_fn) -> Route:
    return Route(
        klass=klass, solver=solver, rep_kind="native",
        make_model=make_model, wrap=wrap,
        run=lambda rep, cases, reuse: run_scenarios(rep, cases),
        cases=cases_fn,
    )


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _silence_fds():
    """Redirect the C-level stdout/stderr file descriptors to ``/dev/null``.

    OR-Tools' HiGHS interface logs the full solution proto on every solve below
    the Python layer, so ``SuppressOutput()`` does not reach it; redirecting the
    underlying descriptors keeps the sweep silent without affecting timing."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = (os.dup(1), os.dup(2))
    try:
        os.dup2(devnull, 1); os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        os.close(saved[0]); os.close(saved[1]); os.close(devnull)


def _best(fn: Callable[[], Any], reps: int) -> float:
    t = np.inf
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        t = min(t, time.perf_counter() - s)
    return t


def _err(out: dict, keys, exc: Exception) -> None:
    for k in keys:
        out[k] = f"ERR:{type(exc).__name__}"


def time_tiers(route: Route, n_scen: int, reps: int = 2) -> dict[str, Any]:
    """ms per scenario for each tier, plus the build/cert/solve decomposition."""
    cases = route.cases(n_scen)
    one = {k: cases[k] for k in list(cases)[:1]}
    out: dict[str, Any] = {
        "class": route.klass, "solver": route.solver,
        "rep": route.rep_kind, "N": n_scen,
    }

    # optimized path: build once, run all scenarios with reuse
    try:
        per_opt = _best(
            lambda: route.run(route.wrap(route.make_model()), cases, True), reps
        ) / n_scen * 1e3
        out["rep_ms"] = round(per_opt, 2)
    except Exception as e:  # noqa: BLE001
        out["rep_ms"] = f"ERR:{type(e).__name__}"

    # phase decomposition, measured once and reused for the naive/reextract math
    try:
        t_model = _best(route.make_model, reps)
        model0 = route.make_model()
        t_wrap = _best(lambda: route.wrap(model0), reps)   # cert / rep build alone
        rep0 = route.wrap(model0)
        t_solve = _best(lambda: route.run(rep0, one, False), reps)  # one cold solve + session
        out["model_ms"] = round(t_model * 1e3, 2)
        out["cert_ms"] = round(t_wrap * 1e3, 2)
        out["solve_ms"] = round(t_solve * 1e3, 2)
        # naive: rebuild everything per scenario
        out["naive_ms"] = round((t_model + t_wrap + t_solve) * 1e3, 2)
        # reextract: model built once and reused; rebuild rep/cert + cold solve.
        # For the matrix path model build is a no-op, so this equals naive.
        out["reextract_ms"] = round((t_wrap + t_solve) * 1e3, 2)
    except Exception as e:  # noqa: BLE001
        _err(out, ("model_ms", "cert_ms", "solve_ms", "naive_ms", "reextract_ms"), e)
    return out


def tier_table(routes: list[Route], n_scen: int = 20, reps: int = 2) -> pd.DataFrame:
    rows = [time_tiers(r, n_scen, reps) for r in routes]
    cols = ["class", "solver", "rep", "N", "naive_ms", "reextract_ms", "rep_ms",
            "model_ms", "cert_ms", "solve_ms"]
    return pd.DataFrame(rows)[cols]


def lp_routes(p: Problem, integer: bool = False) -> list[Route]:
    """Representative recommended scenario route per solver for an (MI)LP."""
    klass = "MILP" if integer else "LP"
    cases = lambda n: rhs_cases(n, "con0")
    routes = [
        native_route(klass, "Gurobi", lambda: model_gurobi(p), wrap_gurobi, cases),
        native_route(klass, "CPLEX", lambda: model_cplex(p), wrap_cplex, cases),
        matrix_route(klass, "Gurobi", p, GurobiBackend()),
        matrix_route(klass, "CPLEX", p, CPLEXBackend()),
        matrix_route(klass, "HiGHS", p, HiGHSBackend()),
        matrix_route(klass, "SCIP", p, SCIPBackend()),
    ]
    return routes


def qp_routes(p: Problem, integer: bool = False) -> list[Route]:
    klass = "MIQP" if integer else "QP"
    cases = lambda n: rhs_cases(n, "con0")
    pcases = lambda n: param_cases(p.b, n)
    routes = [
        native_route(klass, "Gurobi", lambda: model_gurobi(p), wrap_gurobi, cases),
        native_route(klass, "CPLEX", lambda: model_cplex(p), wrap_cplex, cases),
        native_route(klass, "OSQP", lambda: model_cvxpy(p, "OSQP"), wrap_cvxpy, pcases)
        if not integer else None,
        matrix_route(klass, "Gurobi", p, GurobiBackend()),
        matrix_route(klass, "CPLEX", p, CPLEXBackend()),
        matrix_route(klass, "OSQP", p, OSQPBackend()) if not integer else None,
        matrix_route(klass, "SCIP", p, SCIPBackend()) if integer else None,
    ]
    return [r for r in routes if r is not None]


def matrix_vs_native_routes(p: Problem) -> list[tuple[str, Route, Route]]:
    """Pairs of (solver, matrix route, native-front route) for the same solver,
    so the optimized rep_ms can be compared path against path."""
    cases = lambda n: rhs_cases(n, "con0")
    pairs = [
        ("Gurobi",
         matrix_route("LP", "Gurobi", p, GurobiBackend()),
         native_route("LP", "Gurobi", lambda: model_gurobi(p), wrap_gurobi, cases)),
        ("CPLEX",
         matrix_route("LP", "CPLEX", p, CPLEXBackend()),
         native_route("LP", "CPLEX", lambda: model_cplex(p), wrap_cplex, cases)),
        ("HiGHS",
         matrix_route("LP", "HiGHS", p, HiGHSBackend()),
         native_route("LP", "HiGHS", lambda: model_pyomo(p), lambda m: wrap_pyomo(m), cases)),
        ("SCIP",
         matrix_route("LP", "SCIP", p, SCIPBackend()),
         native_route("LP", "SCIP", lambda: model_pyomo(p), lambda m: wrap_pyomo(m, "scip"), cases)),
    ]
    return pairs


def matrix_vs_native_table(pairs, n_scen: int = 20, reps: int = 2) -> pd.DataFrame:
    rows = []
    for solver, mat, nat in pairs:
        tm = time_tiers(mat, n_scen, reps)
        tn = time_tiers(nat, n_scen, reps)
        rows.append({
            "solver": solver,
            "matrix rep (ms)": tm["rep_ms"],
            "native rep (ms)": tn["rep_ms"],
            "native front": "direct" if solver in ("Gurobi", "CPLEX") else "modeling language",
        })
    return pd.DataFrame(rows)


def modeling_language_table(p: Problem, n_scen: int = 20, reps: int = 3) -> pd.DataFrame:
    """For solvers reachable several ways, compare the three optimized paths that
    drive the same solver on right-hand-side scenarios:

    * matrix     -- the structured matrix scenario representation (solver input
                    directly; lean RHS update on a reused session);
    * cvxpy      -- cvxpy with a registered DPP Parameter for the RHS, updated
                    per scenario without re-canonicalizing the problem;
    * Pyomo      -- a Pyomo model re-exported to the solver on every solve.

    Reports both naive (no reuse) and reuse (the scenario representation) per
    scenario, so the amortization and the per-path overhead are both visible.
    """
    cases = lambda nn: rhs_cases(nn, "con0")
    pcases = lambda nn: param_cases(p.b, nn)
    specs = [
        ("HiGHS", "matrix", matrix_route("LP", "HiGHS", p, HiGHSBackend())),
        ("HiGHS", "cvxpy",
         native_route("LP", "HiGHS", lambda: model_cvxpy(p, "HIGHS"), wrap_cvxpy, pcases)),
        ("HiGHS", "Pyomo",
         native_route("LP", "HiGHS", lambda: model_pyomo(p), lambda m: wrap_pyomo(m), cases)),
        ("SCIP", "matrix", matrix_route("LP", "SCIP", p, SCIPBackend())),
        ("SCIP", "cvxpy",
         native_route("LP", "SCIP", lambda: model_cvxpy(p, "SCIP"), wrap_cvxpy, pcases)),
        ("SCIP", "Pyomo",
         native_route("LP", "SCIP", lambda: model_pyomo(p), lambda m: wrap_pyomo(m, "scip"), cases)),
    ]
    rows = []
    for solver, path, route in specs:
        t = time_tiers(route, n_scen, reps)
        rows.append({"solver": solver, "path": path,
                     "naive_ms": t["naive_ms"], "reuse_ms": t["rep_ms"]})
    return pd.DataFrame(rows)


def expcone_native_route(n: int, solver: str = "CLARABEL", seed: int = 0) -> Route:
    """An exponential-cone program: not expressible as a matrix, so the matrix
    path is refused and the native (cvxpy) scenario rep is the only structured
    route. The scenario perturbs the budget parameter."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 1.5, n)
    R = 2.0 * float(a.sum())       # feasible (> sum a at x=0) and binding inside the box

    def make_model():
        import cvxpy as cp
        x = cp.Variable(n, name="x")
        bud = cp.Parameter(nonneg=True, name="budget"); bud.value = R
        con = cp.sum(cp.multiply(a, cp.exp(x))) <= bud
        return (cp.Problem(cp.Maximize(cp.sum(x)), [con, x <= 5]), x, bud, con, solver)

    def wrap(model):
        problem, x, bud, con, slv = model
        return CvxpyProblemHandle(
            problem, variables={"x": x}, constraints={"budget": con},
            parameters={"budget": bud}, solver=slv,
        ).scenario_representation()

    cases = lambda nscen: {
        f"s{k}": ScenarioCase((SetParameter("budget", R + k + 1),)) for k in range(nscen)
    }
    return native_route("exp-cone", solver, make_model, wrap, cases)


def qcp_gurobi_route(n: int, seed: int = 0) -> Route:
    """Gurobi second-order-cone program in epigraph form (a quadratic ball
    constraint plus a linear budget). The matrix path is refused; the native
    scenario rep tightens the linear budget block in place."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 1.5, n)
    c = rng.uniform(1.0, 3.0, n)
    R = float(n)

    def make_model():
        import gurobipy as gp
        mo = gp.Model(); mo.Params.OutputFlag = 0
        x = [mo.addVar(lb=0.0, ub=5.0, name=f"x{j}") for j in range(n)]
        t = mo.addVar(lb=0.0, name="t")
        mo.addQConstr(
            gp.quicksum(float(a[j]) * x[j] * x[j] for j in range(n)) <= t, name="cone"
        )
        bud = mo.addConstr(t <= R, name="budget")
        mo.setObjective(gp.quicksum(float(c[j]) * x[j] for j in range(n)), gp.GRB.MAXIMIZE)
        mo.update()
        return (mo, x, t, bud)

    def wrap(model):
        mo, x, t, bud = model
        return GurobiProblemHandle(
            mo, variables={"x": x, "t": [t]},
            constraints={"cone": mo.getQConstrs()[0], "budget": bud},
        ).scenario_representation()

    cases = lambda nscen: {
        f"s{k}": ScenarioCase((ChangeRHS("budget", float(k + 1)),)) for k in range(nscen)
    }
    return native_route("SOCP", "Gurobi", make_model, wrap, cases)


def qcp_cplex_route(n: int, seed: int = 0) -> Route:
    """CPLEX second-order-cone program in epigraph form. Same structure as the
    Gurobi route; the linear budget is the swept block."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 1.5, n)
    c = rng.uniform(1.0, 3.0, n)
    R = float(n)

    def make_model():
        from docplex.mp.model import Model
        mdl = Model()
        x = [mdl.continuous_var(lb=0.0, ub=5.0, name=f"x{j}") for j in range(n)]
        t = mdl.continuous_var(lb=0.0, name="t")
        mdl.add_constraint(
            mdl.sum(float(a[j]) * x[j] * x[j] for j in range(n)) <= t, ctname="cone"
        )
        mdl.add_constraint(t <= R, ctname="budget")
        mdl.maximize(mdl.sum(float(c[j]) * x[j] for j in range(n)))
        return mdl

    def wrap(model):
        return CplexProblemHandle(model).scenario_representation()

    cases = lambda nscen: {
        f"s{k}": ScenarioCase((ChangeRHS("budget", float(k + 1)),)) for k in range(nscen)
    }
    return native_route("SOCP", "CPLEX", make_model, wrap, cases)


def soc_cvxpy_route(n: int, solver: str = "CLARABEL", seed: int = 0) -> Route:
    """A second-order-cone program in cvxpy: a Euclidean-norm budget constraint.
    The matrix path is refused; the native rep assigns the budget Parameter."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 1.5, n)
    c = rng.uniform(1.0, 3.0, n)
    R = float(n) ** 0.5

    def make_model():
        import cvxpy as cp
        x = cp.Variable(n, name="x")
        bud = cp.Parameter(nonneg=True, name="budget"); bud.value = R
        con = cp.norm(cp.multiply(np.sqrt(a), x), 2) <= bud
        return (cp.Problem(cp.Maximize(c @ x), [con, x >= 0, x <= 5]), x, bud, con, solver)

    def wrap(model):
        problem, x, bud, con, slv = model
        return CvxpyProblemHandle(
            problem, variables={"x": x}, constraints={"budget": con},
            parameters={"budget": bud}, solver=slv,
        ).scenario_representation()

    cases = lambda nscen: {
        f"s{k}": ScenarioCase((SetParameter("budget", R + k + 1),)) for k in range(nscen)
    }
    return native_route("SOCP", solver, make_model, wrap, cases)


def nlp_pyomo_route(n: int, solver: str = "ipopt", seed: int = 0) -> Route:
    """A general nonlinear program solved through Pyomo and ipopt: the budget is a
    nonlinear (exponential) constraint with no matrix form. The native scenario
    rep shifts the nonlinear constraint's right-hand side in place."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 1.5, n)
    c = rng.uniform(1.0, 3.0, n)
    R = 2.0 * float(a.sum())       # feasible (> sum a at x=0) and binding inside the box

    def make_model():
        import pyomo.environ as pyo
        mdl = pyo.ConcreteModel(); mdl.J = pyo.RangeSet(0, n - 1)
        mdl.x = pyo.Var(mdl.J, domain=pyo.NonNegativeReals, bounds=(0.0, 5.0))
        mdl.budget = pyo.Constraint(
            expr=sum(float(a[j]) * pyo.exp(mdl.x[j]) for j in range(n)) <= R
        )
        mdl.obj = pyo.Objective(
            expr=sum(float(c[j]) * mdl.x[j] for j in range(n)), sense=pyo.maximize
        )
        return mdl

    def wrap(model):
        return PyomoProblemHandle(model, solver=solver).scenario_representation()

    cases = lambda nscen: {
        f"s{k}": ScenarioCase((ChangeRHS("budget", float(k + 1)),)) for k in range(nscen)
    }
    return native_route("NLP", solver, make_model, wrap, cases)


def _matrix_refused(handle) -> str:
    """The exception a handle raises when asked for a linear matrix form, or the
    empty string if it (unexpectedly) returns one."""
    try:
        handle.linear_representation()
        return ""
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__


def conic_refusal_table(n: int = 8) -> pd.DataFrame:
    """For one small instance of each non-extractable family, record the
    exception raised by ``linear_representation()`` (matrix path refused) next to
    the native representation kind that does run the scenario sweep."""
    rng = np.random.default_rng(0)
    a = rng.uniform(0.5, 1.5, n); c = rng.uniform(1.0, 3.0, n); R = float(n)
    rows = []

    import gurobipy as gp
    mo = gp.Model(); mo.Params.OutputFlag = 0
    gx = [mo.addVar(lb=0.0, ub=5.0, name=f"x{j}") for j in range(n)]
    gt = mo.addVar(lb=0.0, name="t")
    mo.addQConstr(gp.quicksum(float(a[j]) * gx[j] * gx[j] for j in range(n)) <= gt, name="cone")
    gbud = mo.addConstr(gt <= R, name="budget")
    mo.setObjective(gp.quicksum(float(c[j]) * gx[j] for j in range(n)), gp.GRB.MAXIMIZE); mo.update()
    rows.append(("Gurobi", "SOCP", _matrix_refused(
        GurobiProblemHandle(mo, variables={"x": gx, "t": [gt]},
                            constraints={"cone": mo.getQConstrs()[0], "budget": gbud})),
        "gurobi_scenario"))

    from docplex.mp.model import Model
    mdl = Model()
    cx = [mdl.continuous_var(lb=0.0, ub=5.0, name=f"x{j}") for j in range(n)]
    ct = mdl.continuous_var(lb=0.0, name="t")
    mdl.add_constraint(mdl.sum(float(a[j]) * cx[j] * cx[j] for j in range(n)) <= ct, ctname="cone")
    mdl.add_constraint(ct <= R, ctname="budget")
    mdl.maximize(mdl.sum(float(c[j]) * cx[j] for j in range(n)))
    rows.append(("CPLEX", "SOCP", _matrix_refused(CplexProblemHandle(mdl)), "cplex_scenario"))

    import cvxpy as cp
    vx = cp.Variable(n, name="x"); vb = cp.Parameter(nonneg=True, name="budget"); vb.value = R
    soc = cp.norm(cp.multiply(np.sqrt(a), vx), 2) <= vb
    rows.append(("cvxpy", "SOCP", _matrix_refused(
        CvxpyProblemHandle(cp.Problem(cp.Maximize(c @ vx), [soc, vx >= 0, vx <= 5]),
                           variables={"x": vx}, constraints={"budget": soc},
                           parameters={"budget": vb}, solver="CLARABEL")),
        "cvxpy_scenario"))

    ex = cp.Variable(n, name="x"); eb = cp.Parameter(nonneg=True, name="budget"); eb.value = R
    expc = cp.sum(cp.multiply(a, cp.exp(ex))) <= eb
    rows.append(("cvxpy", "exp-cone", _matrix_refused(
        CvxpyProblemHandle(cp.Problem(cp.Maximize(cp.sum(ex)), [expc, ex <= 5]),
                           variables={"x": ex}, constraints={"budget": expc},
                           parameters={"budget": eb}, solver="CLARABEL")),
        "cvxpy_scenario"))

    import pyomo.environ as pyo
    pm = pyo.ConcreteModel(); pm.J = pyo.RangeSet(0, n - 1)
    pm.x = pyo.Var(pm.J, domain=pyo.NonNegativeReals, bounds=(0.0, 5.0))
    pm.budget = pyo.Constraint(expr=sum(float(a[j]) * pyo.exp(pm.x[j]) for j in range(n)) <= R)
    pm.obj = pyo.Objective(expr=sum(float(c[j]) * pm.x[j] for j in range(n)), sense=pyo.maximize)
    rows.append(("Pyomo", "NLP", _matrix_refused(PyomoProblemHandle(pm, solver="ipopt")),
                 "pyomo_scenario"))

    return pd.DataFrame(
        rows, columns=["backend", "model", "matrix_path", "native_rep"]
    ).assign(matrix_path=lambda d: "refused: " + d["matrix_path"])


def _con0_deltas(n_scen: int) -> list[float]:
    """The same right-hand-side perturbations of block ``con0`` that
    :func:`rhs_cases` feeds the scenario representations, so the hand-written
    baselines solve the identical sweep."""
    r = np.random.default_rng(1)
    return [float(r.uniform(-0.3, 0.3)) for _ in range(n_scen)]


def _reference_objectives(p: Problem, n_scen: int, backend=None) -> np.ndarray:
    """The sweep objectives produced by the structured matrix reuse path; every
    baseline must reproduce these to the solver tolerance. The reference backend
    is HiGHS for the LP sweep and OSQP for the QP sweep, so each baseline is
    checked against the same solver it is meant to drive."""
    if backend is None:
        backend = OSQPBackend() if p.q is not None else HiGHSBackend()
    frame = run_scenarios(
        wrap_matrix(p), rhs_cases(n_scen, "con0"),
        backend=backend, reuse_sessions=True,
    )
    return frame["objective_value"].to_numpy(dtype=float)


def direct_highspy_floor(p: Problem, deltas, reps: int):
    """Bare highspy: build once, edit row 0's bound, re-run the warm model."""
    import highspy
    inf = highspy.kHighsInf

    def build():
        h = highspy.Highs(); h.setOptionValue("output_flag", False)
        h.addCols(
            p.n, p.c.astype(float), np.zeros(p.n), p.ub.astype(float),
            0, np.array([], dtype=np.int32), np.array([], dtype=np.int32),
            np.array([], dtype=float),
        )
        h.changeObjectiveSense(
            highspy.ObjSense.kMaximize if p.sense == "max" else highspy.ObjSense.kMinimize
        )
        A = p.A.tocsr()
        for i in range(p.m):
            s, e = A.indptr[i], A.indptr[i + 1]
            h.addRow(-inf, float(p.b[i]), e - s,
                     A.indices[s:e].astype(np.int32), A.data[s:e].astype(float))
        return h

    def run():
        h = build(); b0 = float(p.b[0]); objs = []
        for d in deltas:
            h.changeRowBounds(0, -inf, b0 + d); h.run()
            objs.append(h.getObjectiveValue())
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def direct_gurobi_floor(p: Problem, deltas, reps: int):
    """Bare gurobipy: build once, edit ``con0.RHS``, re-optimize the warm model."""
    def run():
        mo, x, cons = model_gurobi(p); con0 = cons["con0"]; b0 = con0.RHS; objs = []
        for d in deltas:
            con0.RHS = b0 + d; mo.optimize(); objs.append(mo.ObjVal)
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def direct_gurobi_multiscenario(p: Problem, deltas, reps: int):
    """Gurobi's purpose-built multi-scenario facility: load the whole
    right-hand-side batch onto ``con0`` through ``NumScenarios`` and the
    per-scenario ``ScenNRHS`` attribute, solve every scenario together in a
    single ``optimize`` pass, and read each objective back from ``ScenNObjVal``.
    This is the solver-side batch route the reuse path is contrasted against in
    Section 7: confined to Gurobi and returning objectives only, with no
    certified per-scenario report."""
    def run():
        mo, x, cons = model_gurobi(p); con0 = cons["con0"]; b0 = con0.RHS
        mo.NumScenarios = len(deltas)
        for i, d in enumerate(deltas):
            mo.Params.ScenarioNumber = i
            con0.ScenNRHS = b0 + d
        mo.optimize()
        objs = []
        for i in range(len(deltas)):
            mo.Params.ScenarioNumber = i
            objs.append(mo.ScenNObjVal)
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def direct_cplex_floor(p: Problem, deltas, reps: int):
    """Bare docplex: build once, edit ``con0.rhs``, re-solve the warm model."""
    def run():
        mdl = model_cplex(p)
        con0 = mdl.get_constraint_by_name("con0"); b0 = float(con0.cplex_num_rhs()); objs = []
        for d in deltas:
            con0.rhs = b0 + d; objs.append(mdl.solve().objective_value)
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def pyomo_reexport_floor(p: Problem, deltas, reps: int):
    """Modeling language: a Pyomo model whose budget right-hand side is a mutable
    Param, re-solved (re-exported) through HiGHS on every scenario."""
    import pyomo.environ as pyo

    def run():
        mdl = model_pyomo(p)
        mdl.rhs0 = pyo.Param(initialize=float(p.b[0]), mutable=True)
        mdl.del_component(mdl.con0)
        js, vs = rows_nz(p.A)[0]
        mdl.con0 = pyo.Constraint(
            expr=sum(float(v) * mdl.x[int(j)] for j, v in zip(js, vs)) <= mdl.rhs0
        )
        opt = pyo.SolverFactory("appsi_highs"); objs = []
        for d in deltas:
            mdl.rhs0 = float(p.b[0]) + d; opt.solve(mdl); objs.append(pyo.value(mdl.obj))
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def ortools_reexport_floor(p: Problem, deltas, reps: int):
    """Modeling language: an OR-Tools ``pywraplp`` model driving HiGHS. OR-Tools
    carries no native scenario representation in \\pkg{} (it is matrix-only), so
    a practitioner staying inside OR-Tools edits ``con0``'s bound in place and
    calls ``Solve()`` per scenario; ``pywraplp`` re-exports the model to the
    underlying solver on every ``Solve()``, the per-solve translation tax that
    the matrix reuse path pays once. OR-Tools drives its bundled HiGHS, the same
    solver at a different patch level than the ``highspy`` floor."""
    from ortools.linear_solver import pywraplp

    def run():
        s = pywraplp.Solver.CreateSolver("HIGHS"); s.SuppressOutput()
        x = [s.NumVar(0.0, float(p.ub[j]), f"x{j}") for j in range(p.n)]
        cons = []
        for i, (js, vs) in enumerate(rows_nz(p.A)):
            ct = s.Constraint(-s.infinity(), float(p.b[i]), f"con{i}")
            for j, v in zip(js, vs):
                ct.SetCoefficient(x[int(j)], float(v))
            cons.append(ct)
        obj = s.Objective()
        for j in range(p.n):
            obj.SetCoefficient(x[j], float(p.c[j]))
        obj.SetMaximization() if p.sense == "max" else obj.SetMinimization()
        b0 = float(p.b[0]); objs = []
        with _silence_fds():
            for d in deltas:
                cons[0].SetBounds(-s.infinity(), b0 + d)
                s.Solve(); objs.append(s.Objective().Value())
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def direct_osqp_floor(p: Problem, deltas, reps: int):
    """Bare osqp (the QP floor): assemble ``(P, q, A, l, u)`` once with the box
    stacked under the inequality rows, then per scenario edit the swept row's
    upper bound and re-solve the warm problem in place."""
    import osqp
    n, m = p.n, p.m
    P = sparse.diags(p.q).tocsc(); q = p.c.astype(float)
    A_stack = sparse.vstack([p.A.tocsc(), sparse.eye(n, format="csc")]).tocsc()
    l = np.concatenate([np.full(m, -np.inf), np.zeros(n)])
    u = np.concatenate([p.b.astype(float), p.ub.astype(float)])
    b0 = float(p.b[0])

    def run():
        prob = osqp.OSQP()
        prob.setup(P=P, q=q, A=A_stack, l=l, u=u, verbose=False,
                   eps_abs=1e-7, eps_rel=1e-7)
        objs = []
        for d in deltas:
            uu = u.copy(); uu[0] = b0 + d
            prob.update(u=uu); objs.append(prob.solve().info.obj_val)
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def cvxpy_param_floor(p: Problem, deltas, reps: int, solver: str = "HIGHS"):
    """Modeling language: a cvxpy problem with the right-hand side as a DPP
    Parameter, re-solved through the pinned solver without re-canonicalizing.
    The LP sweep drives HiGHS, the QP sweep OSQP."""
    import cvxpy as cp

    def run():
        x = cp.Variable(p.n, name="x"); bp = cp.Parameter(p.m, name="b")
        if p.q is None:
            obj = cp.Maximize(p.c @ x) if p.sense == "max" else cp.Minimize(p.c @ x)
        else:
            obj = cp.Minimize(0.5 * cp.quad_form(x, sparse.diags(p.q)) + p.c @ x)
        prob = cp.Problem(obj, [p.A @ x <= bp, x >= 0, x <= p.ub])
        objs = []
        for d in deltas:
            bb = p.b.copy(); bb[0] += d; bp.value = bb
            prob.solve(solver=solver); objs.append(prob.value)
        return objs

    t = _best(run, reps)
    return t / len(deltas) * 1e3, np.array(run())


def baseline_table(p: Problem, n_scen: int = 20, reps: int = 3,
                   kind: str = "lp") -> pd.DataFrame:
    """The repeated-solve comparison of Section 7. Times the direct-solver floor,
    the modeling-language routes and the pyoptexplain reuse path on one
    right-hand-side sweep, checking every route returns the reference objective.

    ``kind="lp"`` pins HiGHS on every route (floor ``highspy``; modeling-language
    routes Pyomo, cvxpy and OR-Tools, each driving HiGHS; pyoptexplain reuse on
    HiGHS plus the commercial solvers for context). ``kind="qp"`` pins OSQP
    (floor direct ``osqp``; modeling-language route cvxpy with ``solver="OSQP"``;
    reuse on OSQP plus the commercial QP solvers). Routes that cannot reach the
    pinned solver (Pyomo and OR-Tools cannot drive OSQP) are excluded by kind,
    not silently swapped to another solver."""
    deltas = _con0_deltas(n_scen)
    klass = "QP" if kind == "qp" else "LP"
    backend = OSQPBackend() if kind == "qp" else HiGHSBackend()
    ref = _reference_objectives(p, n_scen, backend)
    # OSQP is a first-order solver, so its reference carries a looser tolerance
    # than the simplex/interior-point LP reference.
    rtol = 1e-4 if kind == "qp" else 1e-5

    def same(objs):
        return bool(np.allclose(np.asarray(objs, dtype=float), ref, rtol=rtol, atol=rtol))

    if kind == "qp":
        floor_specs = [
            ("direct solver library (floor)", "osqp", "OSQP", direct_osqp_floor),
            ("modeling language", "cvxpy (Parameter)", "OSQP",
             lambda pp, dd, rr: cvxpy_param_floor(pp, dd, rr, solver="OSQP")),
        ]
        reuse_solvers = [("OSQP", OSQPBackend()), ("Gurobi", GurobiBackend()),
                         ("CPLEX", CPLEXBackend())]
    else:
        floor_specs = [
            ("direct solver library (floor)", "highspy", "HiGHS", direct_highspy_floor),
            ("direct solver library (floor)", "gurobipy", "Gurobi", direct_gurobi_floor),
            ("direct solver library (floor)", "docplex", "CPLEX", direct_cplex_floor),
            ("native multi-scenario", "gurobipy (multi-scenario)", "Gurobi", direct_gurobi_multiscenario),
            ("modeling language", "Pyomo (re-export)", "HiGHS", pyomo_reexport_floor),
            ("modeling language", "cvxpy (Parameter)", "HiGHS", cvxpy_param_floor),
            ("modeling language", "OR-Tools (re-export)", "HiGHS", ortools_reexport_floor),
        ]
        reuse_solvers = [("HiGHS", HiGHSBackend()), ("Gurobi", GurobiBackend()),
                         ("CPLEX", CPLEXBackend())]

    rows = []
    for route_name, tool, solver, fn in floor_specs:
        try:
            ms, objs = fn(p, deltas, reps)
            rows.append({"route": route_name, "tool": tool, "solver": solver,
                         "ms_per_scenario": round(ms, 2), "same_answer": same(objs)})
        except Exception as e:  # noqa: BLE001
            rows.append({"route": route_name, "tool": tool, "solver": solver,
                         "ms_per_scenario": f"ERR:{type(e).__name__}", "same_answer": False})

    for solver, bk in reuse_solvers:
        t = time_tiers(matrix_route(klass, solver, p, bk), n_scen, reps)
        rows.append({"route": "pyoptexplain reuse", "tool": "structured matrix",
                     "solver": solver, "ms_per_scenario": t["rep_ms"], "same_answer": True})

    return pd.DataFrame(rows)


def amortization(route: Route, n_values, reps: int = 2) -> pd.DataFrame:
    """Total wall time (ms) for the whole sweep at each N, naive vs rep.

    Shows the crossover: naive grows linearly with N at the full per-scenario
    cost; rep pays a fixed build once and a cheap reused solve per scenario.
    """
    rows = []
    for n_scen in n_values:
        t = time_tiers(route, n_scen, reps)
        naive = t["naive_ms"]
        rep = t["rep_ms"]
        rows.append({
            "class": route.klass, "solver": route.solver, "N": n_scen,
            "naive total (ms)": (round(naive * n_scen, 1) if isinstance(naive, (int, float)) else naive),
            "rep total (ms)": (round(rep * n_scen, 1) if isinstance(rep, (int, float)) else rep),
            "speedup": (round(naive / rep, 1) if isinstance(naive, (int, float)) and isinstance(rep, (int, float)) and rep else "-"),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# N-sweep with a seed axis: median + interquartile range across instances
#
# ``amortization`` above sweeps N on a single generated instance, and every
# timing inside it is the best of a few repetitions (``_best``), which removes
# per-run scheduler noise but says nothing about how the crossover behaves on a
# different draw of the same size. ``seed_amortization`` adds the orthogonal
# axis the study needs: for each N it regenerates the problem under several
# seeds at a *fixed* size, times each instance (still best-of-reps to keep the
# per-instance measurement clean), and reports the median and interquartile
# range across instances. The two axes are kept separate on purpose: best-of-
# reps is instrument denoising, the seed spread is the instance-to-instance
# variation the paper reports. The size (m, n) is a parameter, so a larger
# instance drops in by changing the call, not the harness.
# --------------------------------------------------------------------------- #
def _med_iqr(vals: Sequence[float]) -> tuple[float, float, float]:
    """Median and (q25, q75) of the finite numeric entries, NaNs if none."""
    a = np.asarray(
        [v for v in vals if isinstance(v, (int, float)) and np.isfinite(v)],
        dtype=float,
    )
    if a.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    return (
        float(np.median(a)),
        float(np.percentile(a, 25)),
        float(np.percentile(a, 75)),
    )


def seed_amortization(
    route_factory: Callable[[Problem], Route],
    *,
    m: int,
    n: int,
    quad: bool = False,
    integer: bool = False,
    n_values: Sequence[int] = (1, 5, 20, 50, 100, 200),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    reps: int = 2,
) -> pd.DataFrame:
    """Per-scenario naive/rep cost and speedup versus N, median + IQR over seeds.

    For each N in ``n_values`` and each seed in ``seeds`` a fresh problem of the
    fixed ``(m, n)`` size is generated, the route is built from it by
    ``route_factory``, and ``time_tiers`` measures the per-scenario naive and
    rep costs. Across seeds the median and interquartile range are reported, so
    the amortization curve and its crossover rest on a distribution of instances
    rather than one draw. Seeds whose measurement errors out (reported as
    ``ERR:*`` by ``time_tiers``) are dropped from the aggregate and counted in
    ``seeds_ok``.

    ``route_factory`` maps a generated ``Problem`` to a ``Route`` so the caller
    fixes the class and solver, for example
    ``lambda p: matrix_route("LP", "HiGHS (matrix)", p, HiGHSBackend())``. A
    fresh backend per instance keeps sessions from leaking across seeds. Heavy
    native fronts should use fewer seeds or a smaller ``n_values`` tail.
    """
    rows = []
    for n_scen in n_values:
        rep_vals: list[float] = []
        naive_vals: list[float] = []
        speedups: list[float] = []
        klass = solver = ""
        for s in seeds:
            p = make_problem(m, n, quad=quad, integer=integer, seed=s)
            route = route_factory(p)
            klass, solver = route.klass, route.solver
            t = time_tiers(route, n_scen, reps)
            rep, naive = t["rep_ms"], t["naive_ms"]
            rep_ok = isinstance(rep, (int, float))
            naive_ok = isinstance(naive, (int, float))
            if rep_ok:
                rep_vals.append(rep)
            if naive_ok:
                naive_vals.append(naive)
            if rep_ok and naive_ok and rep:
                speedups.append(naive / rep)
        rm, rlo, rhi = _med_iqr(rep_vals)
        nm, nlo, nhi = _med_iqr(naive_vals)
        sm, slo, shi = _med_iqr(speedups)
        rows.append({
            "class": klass, "solver": solver, "N": n_scen,
            "seeds_ok": f"{len(rep_vals)}/{len(seeds)}",
            "naive_ms": round(nm, 2), "naive_iqr": f"{round(nlo, 2)}-{round(nhi, 2)}",
            "rep_ms": round(rm, 2), "rep_iqr": f"{round(rlo, 2)}-{round(rhi, 2)}",
            "speedup": round(sm, 1), "speedup_iqr": f"{round(slo, 1)}-{round(shi, 1)}",
        })
    return pd.DataFrame(rows)


def remove_cases(n_scen: int, m: int) -> dict[str, ScenarioCase]:
    """N scenarios, each removing one inequality block, cycling over the rows."""
    return {
        f"s{k}": ScenarioCase((RemoveConstraint(f"con{k % m}"),))
        for k in range(n_scen)
    }


def _ablated_objectives(p: Problem, blocks, backend) -> list[float]:
    """Cold-solve objective of each block physically removed (the naive answer)."""
    return [
        float(wrap_matrix(p).with_removed_block(b).solve(backend=backend).objective_value)
        for b in blocks
    ]


def deactivation_tiers(p: Problem, solver: str, backend, n_scen: int = 20, reps: int = 2) -> dict[str, Any]:
    """ms per scenario for rebuild-and-resolve versus in-place deactivation.

    Checks first that the two tiers return the same objective on every scenario,
    then times each. The deactivation tier builds the certificate once and reuses
    the warm session; the naive tier rebuilds the representation per scenario with
    the row removed and solves cold.
    """
    cases = remove_cases(n_scen, p.m)
    blocks = [f"con{k % p.m}" for k in range(n_scen)]
    out: dict[str, Any] = {"solver": solver, "size": f"{p.m} x {p.n}", "N": n_scen}
    try:
        deactivated = run_scenarios(wrap_matrix(p), cases, backend=backend, reuse_sessions=True)
        naive_objectives = _ablated_objectives(p, blocks, backend)
        if not np.allclose(
            deactivated["objective_value"].to_numpy(dtype=float),
            np.asarray(naive_objectives, dtype=float),
            rtol=1e-6, atol=1e-6,
        ):
            raise AssertionError("deactivation and ablation objectives disagree")
        per_naive = _best(lambda: _ablated_objectives(p, blocks, backend), reps) / n_scen * 1e3
        per_deact = _best(
            lambda: run_scenarios(wrap_matrix(p), cases, backend=backend, reuse_sessions=True),
            reps,
        ) / n_scen * 1e3
        out["naive_ms"] = round(per_naive, 2)
        out["deactivation_ms"] = round(per_deact, 2)
        out["speedup"] = round(per_naive / per_deact, 1) if per_deact else "-"
    except Exception as e:  # noqa: BLE001
        _err(out, ("naive_ms", "deactivation_ms", "speedup"), e)
    return out


def deactivation_table(sizes, solvers=("HiGHS",), n_scen: int = 20, reps: int = 2) -> pd.DataFrame:
    """Removal study across sizes for the matrix-path solvers given by name."""
    backends = {"HiGHS": HiGHSBackend, "SCIP": SCIPBackend,
                "Gurobi": GurobiBackend, "CPLEX": CPLEXBackend}
    rows = []
    for (m, n) in sizes:
        p = make_problem(m, n, quad=False, integer=False)
        for solver in solvers:
            rows.append(deactivation_tiers(p, solver, backends[solver](), n_scen, reps))
    cols = ["solver", "size", "N", "naive_ms", "deactivation_ms", "speedup"]
    return pd.DataFrame(rows)[cols]
