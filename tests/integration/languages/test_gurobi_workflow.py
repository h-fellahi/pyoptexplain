"""Gurobi end-to-end workflow: native ablation, scenarios and grids.

Working through a native Gurobi model, block ablation copies the model (the
original is untouched) and chains; native scenarios apply ordered typed changes
reversibly and restore the model; selection and change types are validated up
front; and grids restore native state. Gurobi *backend* solving and sensitivity
live in the backends suite.
"""

import numpy as np
import pytest
from scipy import sparse

from conftest import requires_gurobi
from pyoptexplain import (
    Analyzer,
    ChangeObjectiveCoefficient,
    ChangeRHS,
    ChangeVariableBounds,
    GridAxis,
    GurobiProblemHandle,
    GurobiScenarioRepresentation,
    RelaxConstraint,
    RemoveConstraint,
    ScenarioCase,
    SetObjectiveCoefficient,
    SetParameter,
    SetVariableBounds,
)
from pyoptexplain.solvers import HiGHSBackend

pytestmark = requires_gurobi


def test_native_ablation_preserves_the_original_and_chains():
    import gurobipy as gp

    model = gp.Model("ablation")
    model.Params.OutputFlag = 0
    x = model.addMVar(2, lb=0.0, ub=10.0, name="x")
    limits = model.addMConstr(sparse.eye(2, format="csr"), x, "<", np.asarray([2.0, 3.0]), name="limits")
    total = model.addConstr(x.sum() <= 4.0, name="total")
    model.setObjective(x.sum(), gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(
        model, variables={"decisions": x}, constraints={"limits": limits, "total": total}
    )

    first = Analyzer(handle.basic_representation()).ablate_constraint("total")
    second = Analyzer(first.representation).ablate_constraint("limits")

    assert handle.solve().objective_value == pytest.approx(4.0)  # original untouched
    assert first.result.objective_value == pytest.approx(5.0)
    assert second.result.objective_value == pytest.approx(20.0)
    assert [block.name for block in first.representation.constraint_blocks] == ["limits"]
    assert first.representation.constraint_blocks[0].metadata["component_count"] == 2  # MConstr -> 2 rows
    assert second.representation.constraint_blocks == []
    assert first.representation.native_object is not model

    first.representation.native_object.dispose()
    second.representation.native_object.dispose()
    model.dispose()


@pytest.mark.parametrize("kind", ["quadratic", "general", "sos"])
def test_ablation_supports_richer_registered_blocks(kind):
    import gurobipy as gp

    model = gp.Model(kind)
    model.Params.OutputFlag = 0
    x = model.addVar(lb=0.0, ub=2.0, name="x")
    if kind == "quadratic":
        target = model.addQConstr(x * x <= 1.0, name="target")
    elif kind == "general":
        y = model.addVar(lb=0.0, name="y")
        target = model.addGenConstrAbs(y, x, name="target")
    else:
        y = model.addVar(lb=0.0, ub=2.0, name="y")
        target = model.addSOS(gp.GRB.SOS_TYPE1, [x, y])
    model.setObjective(x, gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(model, constraints={"target": target})

    ablated = Analyzer(handle.basic_representation()).ablate_constraint("target")

    assert ablated.result.objective_value == pytest.approx(2.0)
    assert ablated.representation.constraint_blocks == []
    # a non-linear block cannot take a linear RHS change
    with pytest.raises(ValueError, match="not a linear constraint block"):
        Analyzer(handle.scenario_representation()).run_scenarios(
            {"bad": ScenarioCase((ChangeRHS("target", 1.0),))}
        )

    ablated.representation.native_object.dispose()
    model.dispose()


def test_native_scenarios_apply_ordered_changes_and_restore_the_model():
    import gurobipy as gp

    model = gp.Model("scenarios")
    model.Params.OutputFlag = 0
    x = model.addMVar(2, lb=0.0, ub=[10.0, 10.0], name="x")
    limits = model.addMConstr(
        sparse.csr_matrix([[1.0, 1.0], [1.0, 0.0]]), x, "<", np.asarray([4.0, 3.0]), name="limits"
    )
    model.setObjective(2.0 * x[0] + x[1], gp.GRB.MAXIMIZE)
    representation = GurobiProblemHandle(
        model, variables={"production": x}, constraints={"capacity": limits}
    ).scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "stress": ScenarioCase(
                (
                    ChangeRHS("capacity", delta=-1.0),
                    SetObjectiveCoefficient("production", [1.0, 1.0]),
                    ChangeObjectiveCoefficient("production", [1.0, 0.0]),
                )
            ),
            "bounds": ScenarioCase(
                (
                    SetVariableBounds("production", [0.0, 0.0], [2.0, 2.0]),
                    ChangeVariableBounds("production", upper_delta=[1.0, 0.0]),
                )
            ),
        }
    )

    assert isinstance(representation, GurobiScenarioRepresentation)
    assert results["objective_value"].tolist() == pytest.approx([7.0, 5.0, 7.0])
    assert results["execution_mode"].tolist() == ["native_reuse"] * 3
    # the native model is restored to its baseline afterwards
    assert [row.RHS for row in limits.tolist()] == pytest.approx([4.0, 3.0])
    assert [var.Obj for var in x.tolist()] == pytest.approx([2.0, 1.0])
    assert [var.UB for var in x.tolist()] == pytest.approx([10.0, 10.0])

    model.dispose()


@requires_gurobi
def test_native_scenarios_chain_correctly_across_repeated_runs():
    # Minimal-touch chaining keeps a dirty set across scenarios; a second
    # run_scenarios on the same representation must not leak the first run's
    # changes (each scenario still sees baseline + its own delta).
    import gurobipy as gp

    model = gp.Model("rerun")
    model.Params.OutputFlag = 0
    x = model.addMVar(2, lb=0.0, ub=[10.0, 10.0], name="x")
    limits = model.addMConstr(
        sparse.csr_matrix([[1.0, 1.0], [1.0, 0.0]]), x, "<", np.asarray([4.0, 3.0]), name="limits"
    )
    model.setObjective(2.0 * x[0] + x[1], gp.GRB.MAXIMIZE)
    representation = GurobiProblemHandle(
        model, variables={"production": x}, constraints={"capacity": limits}
    ).scenario_representation()
    analyzer = Analyzer(representation)

    first = analyzer.run_scenarios(
        {"base": ScenarioCase(), "stress": ScenarioCase((ChangeRHS("capacity", delta=-1.0),))}
    )
    # A different scenario set on the same representation; "base" must be the
    # untouched baseline optimum again, not poisoned by the first run.
    second = analyzer.run_scenarios(
        {
            "base": ScenarioCase(),
            "bounds": ScenarioCase((SetVariableBounds("production", [0.0, 0.0], [1.0, 1.0]),)),
        }
    )

    assert first["objective_value"].tolist() == pytest.approx([7.0, 5.0])
    assert second["objective_value"].tolist() == pytest.approx([7.0, 3.0])
    assert [row.RHS for row in limits.tolist()] == pytest.approx([4.0, 3.0])  # restored
    assert [var.UB for var in x.tolist()] == pytest.approx([10.0, 10.0])  # restored

    model.dispose()


def test_native_mip_scenarios_support_rhs_and_relaxation():
    import gurobipy as gp

    model = gp.Model("mip_scenarios")
    model.Params.OutputFlag = 0
    x = model.addMVar(2, vtype=gp.GRB.BINARY, name="x")
    budget = model.addConstr(x.sum() <= 1.0, name="budget")
    floor = model.addConstr(x.sum() >= 0.0, name="floor")
    model.setObjective(x.sum(), gp.GRB.MAXIMIZE)
    representation = GurobiProblemHandle(
        model, variables={"projects": x}, constraints={"budget": budget, "floor": floor}
    ).scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "more_budget": ScenarioCase((RelaxConstraint("budget", 1.0),)),
            "higher_floor": ScenarioCase((ChangeRHS("floor", 1.0),)),
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([1.0, 2.0, 1.0])
    assert budget.RHS == pytest.approx(1.0)  # restored

    model.dispose()


def test_native_scenarios_validate_selection_and_restore_after_failure():
    import gurobipy as gp

    model = gp.Model("selection")
    model.Params.OutputFlag = 0
    x = model.addMVar(2, lb=[-gp.GRB.INFINITY, 0.0], ub=[2.0, 2.0], name="x")
    limit = model.addConstr(x.sum() <= 2.0, name="limit")
    equality = model.addConstr(x[0] == 1.0, name="equality")
    model.setObjective(x.sum(), gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(
        model, variables={"x": x}, constraints={"limit": limit, "equality": equality}
    )

    with pytest.raises(KeyError, match="Unknown registered Gurobi variable"):
        handle.scenario_representation(variables=["missing"])

    selected = handle.scenario_representation(variables=["x"], constraints=["equality"])
    with pytest.raises(ValueError, match="only linear inequality"):
        Analyzer(selected).run_scenarios({"bad": ScenarioCase((RelaxConstraint("equality", 1.0),))})
    with pytest.raises(ValueError, match="do not support change type 'SetParameter'"):
        Analyzer(selected).run_scenarios({"bad": ScenarioCase((SetParameter("demand", 1.0),))})
    # A native scenario representation yields a ScenarioAnalyzer, which rejects a
    # matrix solver backend at construction.
    with pytest.raises(ValueError, match="only supported for matrix representations"):
        Analyzer(selected, backend=HiGHSBackend())

    # a bad change is rejected before any solve and leaves the model untouched
    full = GurobiProblemHandle(model, variables={"x": x}, constraints={"limit": limit}).scenario_representation()
    with pytest.raises(ValueError, match="unbounded variable block"):
        Analyzer(full).run_scenarios(
            {"bad": ScenarioCase((ChangeVariableBounds("x", lower_delta=[1.0, 0.0]),))}
        )
    assert [component.UB for component in x.tolist()] == pytest.approx([2.0, 2.0])

    model.dispose()


def test_gurobi_grid_restores_native_model_state():
    import gurobipy as gp

    model = gp.Model("grid")
    model.Params.OutputFlag = 0
    x = model.addVar(lb=0.0, name="x")
    capacity = model.addConstr(x <= 1.0, name="capacity")
    model.setObjective(x, gp.GRB.MAXIMIZE)
    representation = GurobiProblemHandle(
        model, variables={"x": x}, constraints={"capacity": capacity}
    ).scenario_representation()

    grid = Analyzer(representation).explore_grid([GridAxis.relaxation("capacity", [0.0, 1.0])])

    assert grid.dataset["objective_value"].values.tolist() == pytest.approx([1.0, 2.0])
    assert capacity.RHS == pytest.approx(1.0)  # restored
    model.dispose()


def test_native_scenarios_solve_a_convex_qcp():
    # The scenario representation solves a convex QCP (not matrix-inspectable)
    # through Gurobi's native solver.
    import gurobipy as gp

    model = gp.Model()
    model.Params.OutputFlag = 0
    x = model.addVar(lb=-10.0, ub=10.0, name="x")
    y = model.addVar(lb=-10.0, ub=10.0, name="y")
    model.addQConstr(x * x + y * y <= 2.0, name="ball")
    model.setObjective(x + y, gp.GRB.MINIMIZE)
    representation = GurobiProblemHandle(
        model, variables={"x": x, "y": y}
    ).scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),  # -2
            "floor_x": ScenarioCase((ChangeVariableBounds("x", lower_delta=10.0),)),
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([-2.0, -(2 ** 0.5)], abs=1e-4)


def test_native_scenarios_remove_inequality_in_place_and_equality_by_rebuild():
    # RemoveConstraint never withholds the capability: an inequality with a
    # settable RHS is freed in place (live model reused), while an equality has no
    # RHS that makes it vacuous and falls back to a structural rebuild on a copied
    # model. Both reach the same optimum a physical ablation would.
    import gurobipy as gp

    model = gp.Model("removal")
    model.Params.OutputFlag = 0
    x = model.addMVar(2, lb=0.0, ub=2.0, name="x")
    total = model.addConstr(x[0] + x[1] <= 1.0, name="total")  # inequality
    balance = model.addConstr(x[0] - x[1] == 0.0, name="balance")  # equality
    model.setObjective(x[0] + x[1], gp.GRB.MAXIMIZE)
    handle = GurobiProblemHandle(
        model, variables={"x": x}, constraints={"total": total, "balance": balance}
    )

    ablated_total = (
        Analyzer(handle.basic_representation()).ablate_constraint("total").result.objective_value
    )
    ablated_balance = (
        Analyzer(handle.basic_representation()).ablate_constraint("balance").result.objective_value
    )

    representation = handle.scenario_representation()
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),  # x0=x1, x0+x1<=1 -> 1
            "rm_total": ScenarioCase((RemoveConstraint("total"),)),  # fast, in place
            "rm_balance": ScenarioCase((RemoveConstraint("balance"),)),  # structural rebuild
        }
    )

    assert results["objective_value"].tolist() == pytest.approx(
        [1.0, ablated_total, ablated_balance]
    )
    # The freed inequality reuses the live model; the equality removal cannot be
    # freed in place and solves an independent copied, ablated model.
    assert results["execution_mode"].tolist() == ["native_reuse", "native_reuse", "independent"]
    # Report semantics differ by route: the freed inequality stays as an inactive
    # row (zero dual); the rebuilt equality is dropped from the report entirely.
    assert results.loc[1, "dual:total"] == pytest.approx(0.0)
    assert np.isnan(results.loc[2, "dual:balance"])
    # The live model is restored to its finite baseline afterwards.
    model.update()
    assert total.RHS == pytest.approx(1.0)
    assert handle.solve().objective_value == pytest.approx(1.0)
    model.dispose()


def test_native_scenarios_remove_a_quadratic_inequality_in_place():
    # Structure-agnostic fast route: a quadratic inequality has a sense and a
    # settable RHS (QCRHS), so it is freed in place (QCRHS -> +inf) exactly like a
    # linear inequality, with no rebuild, and is restored to its finite baseline.
    import gurobipy as gp

    model = gp.Model("qcp_removal")
    model.Params.OutputFlag = 0
    x = model.addVar(lb=-10.0, ub=10.0, name="x")
    y = model.addVar(lb=-10.0, ub=10.0, name="y")
    ball = model.addQConstr(x * x + y * y <= 2.0, name="ball")
    model.setObjective(x + y, gp.GRB.MINIMIZE)
    handle = GurobiProblemHandle(
        model, variables={"x": x, "y": y}, constraints={"ball": ball}
    )

    ablated = Analyzer(handle.basic_representation()).ablate_constraint("ball").result.objective_value

    results = Analyzer(handle.scenario_representation()).run_scenarios(
        {
            "base": ScenarioCase(),  # min x+y on the disk r^2=2 -> -2
            "rm_ball": ScenarioCase((RemoveConstraint("ball"),)),  # -> bounds: -20
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([-2.0, ablated], abs=1e-4)
    assert results["execution_mode"].tolist() == ["native_reuse", "native_reuse"]
    model.update()
    assert ball.QCRHS == pytest.approx(2.0)  # restored
    model.dispose()
