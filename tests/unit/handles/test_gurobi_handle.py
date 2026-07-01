"""Unit tests for ``GurobiProblemHandle``.

Inspection routes each supported problem class (LP/MILP/QP/MIQP) to a verified
snapshot of the native model; specific cases cover ``>=``-row conversion and
multi-row ``MConstr`` blocks. The remaining tests are Gurobi-specific: native
dual observation, snapshot independence, parameter restoration, registration
validation, and rejection of models richer than an LP.
"""

import numpy as np
import pytest
from scipy import sparse

from conftest import requires_gurobi
from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    GurobiProblemHandle,
    RelaxConstraint,
    ScenarioCase,
    UnsupportedGurobiStructureError,
)
from pyoptexplain.core.solvers import SolveParameters
from pyoptexplain.solvers import GurobiBackend

pytestmark = requires_gurobi


def _scalar_capacity_model():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(lb=0.0, name="production")
    model.addConstr(x <= 4.0, name="capacity")
    model.setObjective(2.0 * x + 3.0, gp.GRB.MAXIMIZE)
    return model


# --- Inspections ------------------------------------------------------------

def test_lp_inspection():
    representation = GurobiProblemHandle(_scalar_capacity_model()).linear_representation()

    assert representation.certificate.problem_class == "lp"
    assert representation.certificate.source == "gurobi_lp_inspection"
    assert sparse.isspmatrix_csr(representation.A_ub)
    assert representation.objective_constant == pytest.approx(3.0)
    assert representation.bounds == [(0.0, None)]
    assert representation.certificate.refs_for("bound:production:lower")[0].kind == "variable_bound"
    assert representation.solve().objective_value == pytest.approx(11.0)
    assert "snapshot" in representation.certificate.limitations[0]


def test_milp_inspection():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(vtype=gp.GRB.INTEGER, lb=0, ub=5, name="x")
    cap = model.addConstr(x <= 3, name="cap")
    model.setObjective(x, gp.GRB.MAXIMIZE)

    representation = GurobiProblemHandle(
        model, variables={"x": x}, constraints={"cap": cap}
    ).linear_representation()

    assert representation.certificate.problem_class == "milp"
    assert representation.variable_types == ["integer"]
    assert representation.solve().objective_value == pytest.approx(3.0)


def test_qp_inspection():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(lb=0.0, name="x")
    y = model.addVar(lb=0.0, name="y")
    demand = model.addConstr(x + y >= 1, name="demand")
    model.setObjective(x * x + y * y, gp.GRB.MINIMIZE)

    representation = GurobiProblemHandle(
        model, variables={"x": x, "y": y}, constraints={"demand": demand}
    ).quadratic_representation()

    assert representation.certificate.problem_class == "qp"
    assert representation.certificate.source == "gurobi_qp_inspection"
    assert representation.solve().objective_value == pytest.approx(0.5, abs=1e-6)


def test_miqp_inspection():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(vtype=gp.GRB.INTEGER, lb=0, ub=3, name="x")
    floor = model.addConstr(x >= 1, name="floor")
    model.setObjective(x * x - 2 * x, gp.GRB.MINIMIZE)

    representation = GurobiProblemHandle(
        model, variables={"x": x}, constraints={"floor": floor}
    ).quadratic_representation()

    assert representation.certificate.problem_class == "miqp"
    assert representation.variable_types == ["integer"]
    # solve with Gurobi (already required here) rather than the default SCIP backend
    assert representation.solve(backend=GurobiBackend()).objective_value == pytest.approx(-1.0, abs=1e-6)


@pytest.mark.parametrize(
    "kind, match",
    [
        ("qconstraint", "quadratic constraints"),
        ("linear", "no quadratic objective"),
        ("nonconvex", "objective curvature"),
    ],
)
def test_quadratic_inspection_rejects_unsupported_structure(kind, match):
    import gurobipy as gp

    model = gp.Model(kind)
    model.Params.OutputFlag = 0
    x = model.addVar(name="x")
    constraints = {}
    if kind == "qconstraint":
        constraints["ball"] = model.addQConstr(x * x <= 1.0, name="ball")
        model.setObjective(x * x)
    elif kind == "linear":
        model.setObjective(x)
    else:  # a nonconvex (concave-min) quadratic objective
        model.setObjective(-(x * x), gp.GRB.MINIMIZE)

    with pytest.raises(UnsupportedGurobiStructureError, match=match):
        GurobiProblemHandle(model, variables={"x": x}, constraints=constraints).quadratic_representation()


# --- Specific inspection cases ----------------------------------------------

def test_geq_rows_converted_to_canonical_form():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(lb=-gp.GRB.INFINITY, ub=5.0, name="x")
    lower = model.addConstr(x >= 2.0, name="lower")
    upper = model.addConstr(x <= 4.0, name="upper")
    model.setObjective(x + 7.0, gp.GRB.MINIMIZE)
    handle = GurobiProblemHandle(
        model, variables={"decision": x}, constraints={"minimum": lower, "maximum": upper}
    )

    representation = handle.linear_representation()
    minimum_ref = representation.certificate.refs_for("constraint:minimum")[0]

    assert representation.solve().objective_value == pytest.approx(handle.solve().objective_value)
    assert representation.solve().objective_value == pytest.approx(9.0)
    assert np.allclose(representation.A_ub.toarray(), [[-1.0], [1.0]])
    assert representation.b_ub == pytest.approx([-2.0, 4.0])
    assert minimum_ref.metadata["source_sense"] == ">"


def test_mconstr_block_maps_to_multiple_rows_with_its_group():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    production = model.addMVar(2, lb=0.0, name="production")
    limits = model.addMConstr(
        sparse.csr_matrix([[1.0, 1.0], [2.0, 1.0]]),
        production,
        "<",
        np.asarray([4.0, 6.0]),
        name="native_limits",
    )
    balance = model.addConstr(production[0] - production[1] == 0.0, name="native_balance")
    model.setObjective(production[0] + production[1], gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(
        model,
        variables={"production": production},
        constraints={"limits": limits, "balance": balance},
        constraint_groups={"resources": ["limits"], "policy": ["balance"]},
    )

    representation = handle.linear_representation()
    limit_refs = representation.certificate.refs_for("constraint:limits")

    assert [ref.identifier for ref in limit_refs] == [0, 1]
    assert representation.block("limits").group == "resources"
    assert representation.block("balance").group == "policy"
    assert representation.certificate.refs_for("constraint:balance")[0].kind == "eq_row"


@pytest.mark.parametrize(
    "kind", ["quadratic", "qconstraint", "general", "sos", "pwl", "multiobjective"]
)
def test_inspection_rejects_models_richer_than_an_lp(kind):
    import gurobipy as gp

    model = gp.Model(kind)
    model.Params.OutputFlag = 0
    x = model.addVar(lb=0.0, ub=2.0, name="x")
    if kind == "quadratic":
        model.setObjective(x * x, gp.GRB.MINIMIZE)
    elif kind == "qconstraint":
        model.addQConstr(x * x <= 1.0, name="quadratic_limit")
        model.setObjective(x, gp.GRB.MAXIMIZE)
    elif kind == "general":
        y = model.addVar(lb=0.0, name="y")
        model.addGenConstrAbs(y, x, name="abs")
        model.setObjective(y, gp.GRB.MINIMIZE)
    elif kind == "sos":
        y = model.addVar(lb=0.0, ub=2.0, name="y")
        model.addSOS(gp.GRB.SOS_TYPE1, [x, y])
        model.setObjective(x + y, gp.GRB.MINIMIZE)
    elif kind == "pwl":
        model.setPWLObj(x, [0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
    elif kind == "multiobjective":
        model.setObjectiveN(x, 0, priority=1)
        model.setObjectiveN(-x, 1, priority=0)
    handle = GurobiProblemHandle(model)

    assert handle.basic_representation().solve().status == "optimal"
    with pytest.raises(UnsupportedGurobiStructureError, match="linear inspection"):
        handle.linear_representation()


# --- Gurobi-specific behavior -----------------------------------------------

def test_basic_observation_reports_a_native_dual():
    basic = GurobiProblemHandle(_scalar_capacity_model()).basic_representation()

    assert basic.certificate.source == "gurobi_basic"
    assert basic.certificate.status == "unknown"
    assert basic.solve().objective_value == pytest.approx(11.0)
    assert Analyzer(basic).dual_details().loc[0, "dual"] == pytest.approx(2.0)


def test_snapshot_is_independent_of_later_model_edits():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(lb=0.0, name="x")
    capacity = model.addConstr(x <= 2.0, name="capacity")
    model.setObjective(x, gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(model, variables={"x": x}, constraints={"capacity": capacity})
    representation = handle.linear_representation()

    model.setAttr("RHS", [capacity], [5.0])  # mutate the live model after extraction
    model.update()

    assert representation.solve().objective_value == pytest.approx(2.0)
    assert Analyzer(representation, backend=GurobiBackend()).solve().objective_value == pytest.approx(2.0)
    assert handle.solve().objective_value == pytest.approx(5.0)  # live model reflects the edit
    relaxed = Analyzer(representation).run_experiment(RelaxConstraint("capacity", delta=1.0))
    assert relaxed.result.objective_value == pytest.approx(3.0)


def test_native_solve_restores_changed_parameters():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(ub=1.0)
    model.setObjective(x, gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(model)
    original_time_limit = model.Params.TimeLimit

    assert handle.solve(options=SolveParameters(time_limit=2.0)).status == "optimal"
    assert model.Params.TimeLimit == pytest.approx(original_time_limit)
    with pytest.raises(RuntimeError, match="Native Gurobi optimization failed"):
        handle.solve(options=SolveParameters(extra_options={"TimeLimit": 3.0, "NotAGurobiParameter": 1}))
    assert model.Params.TimeLimit == pytest.approx(original_time_limit)


def test_extraction_requires_complete_and_unique_registration():
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(name="x")
    y = model.addVar(name="y")
    first = model.addConstr(x <= 1.0, name="first")
    second = model.addConstr(y <= 1.0, name="second")
    model.update()

    with pytest.raises(UnsupportedGurobiStructureError, match="complete gurobi variable"):
        GurobiProblemHandle(
            model, variables={"x": x}, constraints={"first": first, "second": second}
        ).linear_representation()
    with pytest.raises(UnsupportedGurobiStructureError, match="complete gurobi linear constraint"):
        GurobiProblemHandle(
            model, variables={"x": x, "y": y}, constraints={"first": first}
        ).linear_representation()
    with pytest.raises(ValueError, match="registered by both"):
        GurobiProblemHandle(model, variables={"x": x, "duplicate": x, "y": y})


def test_basic_representation_solves_a_convex_qcp_via_its_native_solver():
    # Convex but neither linear nor quadratic-objective (a quadratic constraint):
    # matrix inspection is unavailable, yet the basic representation solves it
    # natively and still supports block ablation.
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(lb=-10.0, ub=10.0, name="x")
    y = model.addVar(lb=-10.0, ub=10.0, name="y")
    ball = model.addQConstr(x * x + y * y <= 2.0, name="ball")
    model.setObjective(x + y, gp.GRB.MINIMIZE)
    handle = GurobiProblemHandle(
        model, variables={"x": x, "y": y}, constraints={"ball": ball}
    )
    analyzer = Analyzer(handle.basic_representation())

    with pytest.raises(UnsupportedGurobiStructureError):
        handle.linear_representation()
    assert analyzer.solve().objective_value == pytest.approx(-2.0, abs=1e-5)
    # ablating the ball leaves min x + y bounded only by the variable boxes.
    assert analyzer.ablate_constraint("ball").result.objective_value == pytest.approx(-20.0)


def test_native_scenario_reports_vectorized_constraint_duals():
    """The native scenario path extracts constraint duals and activities from the
    live model in one batched, vectorized pass; check it against the closed-form
    product-mix shadow prices."""
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    chairs = model.addVar(lb=0.0, name="chairs")
    tables = model.addVar(lb=0.0, name="tables")
    labor = model.addConstr(2 * chairs + tables <= 100, name="labor")
    material = model.addConstr(chairs + 2 * tables <= 80, name="material")
    model.setObjective(40 * chairs + 30 * tables, gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(
        model,
        variables={"chairs": chairs, "tables": tables},
        constraints={"labor": labor, "material": material},
    )
    scenarios = Analyzer(handle.scenario_representation()).run_scenarios(
        {
            "base": ScenarioCase(),
            "less_material": ScenarioCase((ChangeRHS("material", -20.0),)),
        }
    )
    base = scenarios.iloc[0]
    assert base["objective_value"] == pytest.approx(2200.0)
    assert base["dual:labor"] == pytest.approx(50.0 / 3.0)
    assert base["dual:material"] == pytest.approx(20.0 / 3.0)
    # Losing 20 units of material lowers profit by 20 times the material dual.
    assert scenarios.iloc[1]["objective_value"] == pytest.approx(2200.0 - 20.0 * (20.0 / 3.0))
