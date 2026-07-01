"""CPLEX (docplex) end-to-end workflow.

Inspecting a docplex model into a matrix representation lets the analyzer report
the same optimum, duals and classical sensitivity it would for direct arrays;
MILP solves and relaxes; native scenarios and grids over a scenario
representation mutate and restore the live model; and infeasible models are
reported honestly. Inspection details live in the unit handle tests. The package
must not import docplex eagerly.
"""

import importlib

import pytest

from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    ChangeVariableBounds,
    CplexProblemHandle,
    GridAxis,
    RelaxIntegrality,
    RemoveConstraint,
    ScenarioCase,
    SetObjectiveCoefficient,
)

Model = pytest.importorskip("docplex.mp.model").Model


def test_cplex_modules_import_without_importing_docplex_eagerly():
    assert hasattr(
        importlib.import_module("pyoptexplain.handles.cplex"), "CplexProblemHandle"
    )
    assert hasattr(
        importlib.import_module("pyoptexplain.representations.cplex_scenario"),
        "CplexScenarioRepresentation",
    )


def _production_model():
    model = Model(name="production")
    chairs = model.continuous_var(lb=0, name="chairs")
    tables = model.continuous_var(lb=0, name="tables")
    model.add_constraint(2 * chairs + tables <= 100, ctname="labor")
    model.add_constraint(chairs + 2 * tables <= 80, ctname="material")
    model.maximize(40 * chairs + 30 * tables)
    return model


def _capacity_model():
    model = Model(name="capacity")
    x = model.continuous_var(lb=0, ub=10, name="x")
    model.add_constraint(x <= 5, ctname="cap")
    model.maximize(x)
    return model, x


def test_lp_inspection_reports_optimum_duals_and_sensitivity():
    analyzer = Analyzer(CplexProblemHandle(_production_model()).linear_representation())

    duals = analyzer.duals().set_index("name")
    rhs = analyzer.rhs_ranges().set_index("name")

    assert analyzer.solve().objective_value == pytest.approx(2200.0)
    assert duals.loc["labor", "dual"] == pytest.approx(50.0 / 3.0)
    assert duals.loc["material", "dual"] == pytest.approx(20.0 / 3.0)
    assert (rhs.loc["labor", "range_lower"], rhs.loc["labor", "range_upper"]) == pytest.approx(
        (40.0, 160.0)
    )
    assert set(analyzer.reduced_costs()["backend"]) == {"highs"}


def test_milp_inspection_solves_and_relaxes_to_lp():
    model = Model(name="milp")
    b = model.binary_var(name="b")
    y = model.integer_var(lb=0, ub=3, name="y")
    model.add_constraint(b + y <= 3, ctname="limit")
    model.maximize(2 * b + y)
    analyzer = Analyzer(CplexProblemHandle(model).linear_representation())

    assert analyzer.solve().objective_value == pytest.approx(4.0)
    assert analyzer.run_experiment(RelaxIntegrality()).representation.certificate.problem_class == "lp"


def test_native_scenarios_restore_objective_bounds_and_rhs():
    model, x = _capacity_model()
    representation = CplexProblemHandle(model).scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),  # max x s.t. x <= 5 -> 5
            "raise_cap": ScenarioCase((ChangeRHS("cap", 3.0),)),  # x <= 8 -> 8
            "tighten_x": ScenarioCase(  # x <= 7, cap still binds -> 5
                (ChangeVariableBounds("x", upper_delta=-3.0),)
            ),
            "double_obj": ScenarioCase(  # max 2x s.t. x <= 5 -> 10
                (SetObjectiveCoefficient("x", 2.0),)
            ),
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([5.0, 8.0, 5.0, 10.0])
    # the native model is restored to its baseline afterwards
    assert model.get_constraint_by_name("cap").cplex_num_rhs() == pytest.approx(5.0)
    assert x.ub == pytest.approx(10.0)
    assert model.get_objective_expr().get_coef(x) == pytest.approx(1.0)


def test_grid_restores_native_model_state():
    model, _ = _capacity_model()
    representation = CplexProblemHandle(model).scenario_representation()

    grid = Analyzer(representation).explore_grid([GridAxis.rhs_change("cap", [0.0, 3.0])])

    assert grid.dataset["objective_value"].values.tolist() == pytest.approx([5.0, 8.0])
    assert model.get_constraint_by_name("cap").cplex_num_rhs() == pytest.approx(5.0)
    assert set(grid.dataset["native_reuse_scope"].values) == {"cplex_model_object"}


def test_infeasible_model_is_reported_honestly():
    model = Model(name="infeasible")
    x = model.continuous_var(lb=0, name="x")
    model.add_constraint(x >= 5, ctname="floor")
    model.add_constraint(x <= 3, ctname="ceiling")
    model.minimize(x)

    result = Analyzer(CplexProblemHandle(model).linear_representation()).solve()

    assert result.status == "infeasible"
    assert result.success is False
    assert result.objective_value is None


def test_native_scenarios_solve_a_convex_qcp():
    # The scenario representation solves a convex QCP (not matrix-inspectable)
    # through CPLEX's native solver and restores the model afterwards.
    model = Model(name="qcp")
    x = model.continuous_var(lb=-10, ub=10, name="x")
    y = model.continuous_var(lb=-10, ub=10, name="y")
    model.add_constraint(x * x + y * y <= 2.0, ctname="ball")
    model.minimize(x + y)
    representation = CplexProblemHandle(model).scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),  # min x+y on the disk r^2=2 -> -2
            "floor_x": ScenarioCase(  # x >= 0 -> x=0, y=-sqrt(2)
                (ChangeVariableBounds("x", lower_delta=10.0),)
            ),
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([-2.0, -(2 ** 0.5)], abs=1e-4)
    assert x.lb == pytest.approx(-10.0)  # restored


def _qp_model():
    model = Model(name="qp")
    x = model.continuous_var(lb=0.0, ub=5.0, name="x")
    y = model.continuous_var(lb=0.0, ub=5.0, name="y")
    model.add_constraint(x + y <= 3.0, ctname="cap")
    model.minimize(0.5 * (x * x + y * y) + 2 * x - 4 * y)
    return model


def test_native_scenarios_solve_a_quadratic_objective():
    # A quadratic objective (QuadExpr) is preserved through the scenario rep's
    # snapshot/restore (which reads/writes only the objective's linear part); RHS
    # and bound scenarios on a QP match the matrix path exactly.
    scenarios = {
        "base": ScenarioCase(),
        "tighter": ScenarioCase((ChangeRHS("cap", delta=-1.0),)),
        "bound": ScenarioCase((ChangeVariableBounds("y", upper_delta=-3.0),)),
    }
    native = Analyzer(CplexProblemHandle(_qp_model()).scenario_representation()).run_scenarios(scenarios)
    matrix = Analyzer(
        CplexProblemHandle(_qp_model()).scenario_representation(extract_structure=True)
    ).run_scenarios(scenarios)

    assert native["objective_value"].tolist() == pytest.approx(matrix["objective_value"].tolist(), abs=1e-4)
    assert native.loc[0, "objective_value"] == pytest.approx(-7.5, abs=1e-4)  # base optimum


def test_native_objective_coefficient_scenario_rejected_for_quadratic_objective():
    # docplex does not register an in-place linear-coefficient edit on a QuadExpr
    # with the solver, so an objective-coefficient scenario on a QP is rejected
    # (the matrix path handles quadratic-objective scenarios instead).
    representation = CplexProblemHandle(_qp_model()).scenario_representation()
    with pytest.raises(ValueError, match="quadratic objective"):
        Analyzer(representation).run_scenarios(
            {"obj": ScenarioCase((SetObjectiveCoefficient("y", -3.0),))}
        )


def test_native_scenarios_remove_inequality_in_place_and_equality_by_rebuild():
    # RemoveConstraint never withholds the capability: a linear inequality with a
    # settable RHS is freed in place (live model reused), while an equality has no
    # RHS that makes it vacuous and falls back to a structural rebuild on a cloned
    # model. Both reach the same optimum a physical ablation would.
    model = Model(name="removal")
    x = model.continuous_var(lb=0, ub=2, name="x")
    y = model.continuous_var(lb=0, ub=2, name="y")
    total = model.add_constraint(x + y <= 1.0, ctname="total")  # inequality
    balance = model.add_constraint(x - y == 0.0, ctname="balance")  # equality
    model.maximize(x + y)
    handle = CplexProblemHandle(
        model, variables={"x": x, "y": y}, constraints={"total": total, "balance": balance}
    )

    ablated_total = (
        Analyzer(handle.basic_representation()).ablate_constraint("total").result.objective_value
    )
    ablated_balance = (
        Analyzer(handle.basic_representation()).ablate_constraint("balance").result.objective_value
    )

    results = Analyzer(handle.scenario_representation()).run_scenarios(
        {
            "base": ScenarioCase(),  # x=y, x+y<=1 -> 1
            "rm_total": ScenarioCase((RemoveConstraint("total"),)),  # fast, in place
            "rm_balance": ScenarioCase((RemoveConstraint("balance"),)),  # structural rebuild
        }
    )

    assert results["objective_value"].tolist() == pytest.approx(
        [1.0, ablated_total, ablated_balance]
    )
    assert results["execution_mode"].tolist() == ["native_reuse", "native_reuse", "independent"]
    # The freed inequality stays as an inactive row (zero dual) in its report.
    assert results.loc[1, "dual:total"] == pytest.approx(0.0)
    # The live model is restored to its finite baseline afterwards.
    assert float(total.cplex_num_rhs()) == pytest.approx(1.0)
    assert len(list(model.iter_constraints())) == 2


def test_native_scenarios_remove_a_quadratic_inequality_by_rebuild():
    # docplex rejects an in-place RHS edit on a quadratic constraint, so its
    # removal falls back to a structural rebuild rather than raising -- capability
    # is preserved by routing, not by limiting the change.
    model = Model(name="qcp_removal")
    x = model.continuous_var(lb=-10, ub=10, name="x")
    y = model.continuous_var(lb=-10, ub=10, name="y")
    ball = model.add_constraint(x * x + y * y <= 2.0, ctname="ball")
    model.minimize(x + y)
    handle = CplexProblemHandle(model, variables={"x": x, "y": y}, constraints={"ball": ball})

    ablated = Analyzer(handle.basic_representation()).ablate_constraint("ball").result.objective_value

    results = Analyzer(handle.scenario_representation()).run_scenarios(
        {
            "base": ScenarioCase(),  # min x+y on the disk r^2=2 -> -2
            "rm_ball": ScenarioCase((RemoveConstraint("ball"),)),  # rebuild -> bounds: -20
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([-2.0, ablated], abs=1e-4)
    assert results.loc[1, "execution_mode"] == "independent"  # structural rebuild
    assert len(list(model.iter_constraints())) == 1  # live model intact
