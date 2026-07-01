"""Pyomo end-to-end workflow across problem classes.

Inspecting a Pyomo model into a matrix representation lets the analyzer report
the same optimum, duals, classical sensitivity, integrality relaxation and
quadratic objective it would for direct arrays. Native scenarios and grids over
a scenario representation restore the model state, and infeasible models are
reported honestly. Pyomo inspection details are covered in the unit handle tests.
"""

import pytest

from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    ChangeVariableBounds,
    GridAxis,
    PyomoProblemHandle,
    RelaxIntegrality,
    ScenarioCase,
    SetParameter,
)

pyo = pytest.importorskip("pyomo.environ")


def _production_model():
    model = pyo.ConcreteModel()
    model.chairs = pyo.Var(domain=pyo.NonNegativeReals)
    model.tables = pyo.Var(domain=pyo.NonNegativeReals)
    model.labor = pyo.Constraint(expr=2 * model.chairs + model.tables <= 100)
    model.material = pyo.Constraint(expr=model.chairs + 2 * model.tables <= 80)
    model.objective = pyo.Objective(expr=40 * model.chairs + 30 * model.tables, sense=pyo.maximize)
    return model


def test_pyomo_lp_inspection_reports_optimum_duals_and_sensitivity():
    analyzer = Analyzer(PyomoProblemHandle(_production_model()).linear_representation())

    duals = analyzer.duals().set_index("name")
    rhs = analyzer.rhs_ranges().set_index("name")

    assert analyzer.solve().objective_value == pytest.approx(2200.0)
    assert duals.loc["labor", "dual"] == pytest.approx(50.0 / 3.0)
    assert duals.loc["material", "dual"] == pytest.approx(20.0 / 3.0)
    assert (rhs.loc["labor", "range_lower"], rhs.loc["labor", "range_upper"]) == pytest.approx((40.0, 160.0))
    assert set(analyzer.reduced_costs()["backend"]) == {"highs"}


def test_pyomo_milp_inspection_solves_and_relaxes_to_lp():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.Binary)
    model.y = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(0, 3))
    model.limit = pyo.Constraint(expr=model.x + model.y <= 3)
    model.objective = pyo.Objective(expr=2 * model.x + model.y, sense=pyo.maximize)
    analyzer = Analyzer(PyomoProblemHandle(model).linear_representation())

    assert analyzer.representation.certificate.problem_class == "milp"
    assert analyzer.solve().objective_value == pytest.approx(4.0)
    assert analyzer.run_experiment(RelaxIntegrality()).representation.certificate.problem_class == "lp"


def test_pyomo_qp_inspection_reports_the_quadratic_objective():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, None))
    model.limit = pyo.Constraint(expr=(0, model.x, 3))
    model.objective = pyo.Objective(expr=model.x**2 - 2 * model.x + 1)
    analyzer = Analyzer(PyomoProblemHandle(model).quadratic_representation())

    assert analyzer.representation.certificate.problem_class == "qp"
    assert analyzer.solve().objective_value == pytest.approx(0.0, abs=1e-6)
    assert list(analyzer.quadratic_objective()["effective_coefficient"]) == [1.0]


def test_pyomo_native_scenarios_restore_parameters_bounds_and_rhs():
    model = pyo.ConcreteModel()
    model.I = pyo.RangeSet(2)
    model.x = pyo.Var(bounds=(0, 10))
    model.demand = pyo.Param(model.I, initialize={1: 1.0, 2: 2.0}, mutable=True)
    model.floor = pyo.Constraint(expr=model.x >= model.demand[1])
    model.capacity = pyo.Constraint(expr=model.x <= 5.0)
    model.objective = pyo.Objective(expr=model.x)
    representation = PyomoProblemHandle(model, solver="highs").scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "changed": ScenarioCase(
                (
                    SetParameter("demand", {1: 3.0, 2: 4.0}),
                    ChangeRHS("capacity", 1.0),
                    ChangeVariableBounds("x", upper_delta=-2.0),
                )
            ),
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([1.0, 3.0])
    # the native model is restored to its baseline afterwards
    assert pyo.value(model.demand[1]) == pytest.approx(1.0)
    assert pyo.value(model.capacity.upper) == pytest.approx(5.0)
    assert model.x.ub == pytest.approx(10.0)


def test_pyomo_infeasible_model_is_reported_honestly():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, None))
    model.floor = pyo.Constraint(expr=model.x >= 5)
    model.ceiling = pyo.Constraint(expr=model.x <= 3)
    model.objective = pyo.Objective(expr=model.x)

    result = Analyzer(PyomoProblemHandle(model, solver="highs").linear_representation()).solve()

    assert result.status == "infeasible"
    assert result.success is False
    assert result.objective_value is None


def test_pyomo_grid_restores_native_model_state():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 10))
    model.demand = pyo.Param(initialize=1.0, mutable=True)
    model.floor = pyo.Constraint(expr=model.x >= model.demand)
    model.objective = pyo.Objective(expr=model.x)
    representation = PyomoProblemHandle(model, solver="highs").scenario_representation()

    grid = Analyzer(representation).explore_grid([GridAxis.parameter("demand", [1.0, 2.0])])

    assert grid.dataset["objective_value"].values.tolist() == pytest.approx([1.0, 2.0])
    assert pyo.value(model.demand) == pytest.approx(1.0)  # restored
    assert set(grid.dataset["native_reuse_scope"].values) == {"pyomo_model_object"}


def test_native_scenarios_solve_a_nonlinear_convex_problem_via_ipopt():
    # The scenario representation solves a convex but nonlinear (exponential)
    # problem through Pyomo's configured ipopt solver.
    if not pyo.SolverFactory("ipopt").available(exception_flag=False):
        pytest.skip("ipopt is not available")
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 5))
    model.budget = pyo.Param(initialize=10.0, mutable=True)
    model.limit = pyo.Constraint(expr=pyo.exp(model.x) <= model.budget)
    model.objective = pyo.Objective(expr=model.x, sense=pyo.maximize)
    representation = PyomoProblemHandle(model, solver="ipopt").scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),  # exp(x) <= 10 -> ln 10 ~ 2.3026
            "tighter": ScenarioCase((SetParameter("budget", 7.389056),)),  # e^2 -> x <= 2
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([2.302585, 2.0], abs=1e-4)
    assert pyo.value(model.budget) == pytest.approx(10.0)  # restored


def test_native_scenario_ablation_deactivates_and_restores_in_place():
    # ScenarioAnalyzer.ablate_constraint mutates the live model (Pyomo
    # deactivation) rather than deriving a new representation, and restores it.
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 10))
    model.cap = pyo.Constraint(expr=model.x <= 5)
    model.objective = pyo.Objective(expr=model.x, sense=pyo.maximize)
    analyzer = Analyzer(PyomoProblemHandle(model, solver="highs").scenario_representation())

    ablated = analyzer.ablate_constraint("cap")

    assert ablated.base_result.objective_value == pytest.approx(5.0)
    assert ablated.result.objective_value == pytest.approx(10.0)  # cap deactivated
    assert model.cap.active is True  # reactivated on restore


def _dual_model():
    model = pyo.ConcreteModel()
    model.chairs = pyo.Var(bounds=(0.0, 50.0))
    model.tables = pyo.Var(bounds=(0.0, 50.0))
    model.labor_cap = pyo.Param(initialize=100.0, mutable=True)
    model.labor = pyo.Constraint(expr=2 * model.chairs + model.tables <= model.labor_cap)
    model.material = pyo.Constraint(expr=model.chairs + 2 * model.tables <= 80)
    model.objective = pyo.Objective(
        expr=40 * model.chairs + 30 * model.tables, sense=pyo.maximize
    )
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return model


def test_default_scenario_solver_reuses_a_persistent_appsi_solver_at_parity():
    # With no solver configured the scenario loop reuses one persistent appsi
    # HiGHS solver (incremental updates) instead of re-exporting the model every
    # solve. It must agree with the explicit SolverFactory("highs") path on
    # objectives and duals across every change type.
    if not pyo.SolverFactory("appsi_highs").available(exception_flag=False):
        pytest.skip("appsi_highs is not available")

    scenarios = {
        "base": ScenarioCase(),
        "rhs": ScenarioCase((ChangeRHS("material", delta=-10.0),)),
        "param": ScenarioCase((SetParameter("labor_cap", 120.0),)),
        "bounds": ScenarioCase((ChangeVariableBounds("chairs", upper_delta=-5.0),)),
    }
    default = Analyzer(
        PyomoProblemHandle(_dual_model()).scenario_representation()
    ).run_scenarios(scenarios)
    explicit = Analyzer(
        PyomoProblemHandle(_dual_model(), solver="highs").scenario_representation()
    ).run_scenarios(scenarios)

    assert default["objective_value"].tolist() == pytest.approx(
        explicit["objective_value"].tolist()
    )
    for column in (col for col in explicit.columns if col.startswith("dual:")):
        assert default[column].tolist() == pytest.approx(explicit[column].tolist())
    # the default path actually uses the persistent appsi interface
    assert default["pyomo_persistent_solver_eligible"].all()
    assert default["pyomo_solver_interface"].str.contains("appsi").all()


def test_extract_structure_downgrades_to_a_structured_matrix_scenario_rep():
    # extract_structure=True routes an extractable model through the structured
    # matrix scenario path (no native snapshot/restore); same answers, faster.
    from pyoptexplain import LinearMatrixScenarioRepresentation

    def _model():
        model = pyo.ConcreteModel()
        model.chairs = pyo.Var(bounds=(0.0, 50.0))
        model.tables = pyo.Var(bounds=(0.0, 50.0))
        model.labor = pyo.Constraint(expr=2 * model.chairs + model.tables <= 100)
        model.material = pyo.Constraint(expr=model.chairs + 2 * model.tables <= 80)
        model.obj = pyo.Objective(expr=40 * model.chairs + 30 * model.tables, sense=pyo.maximize)
        return model

    scenarios = {"base": ScenarioCase(), "stress": ScenarioCase((ChangeRHS("labor", delta=-10.0),))}
    structured = PyomoProblemHandle(_model()).scenario_representation(extract_structure=True)
    native = PyomoProblemHandle(_model()).scenario_representation()

    assert isinstance(structured, LinearMatrixScenarioRepresentation)
    assert Analyzer(structured).run_scenarios(scenarios)["objective_value"].tolist() == pytest.approx(
        Analyzer(native).run_scenarios(scenarios)["objective_value"].tolist()
    )


def test_extract_structure_rejects_a_non_extractable_model():
    if not pyo.SolverFactory("ipopt").available(exception_flag=False):
        pytest.skip("ipopt is not available")
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 5))
    model.c = pyo.Constraint(expr=pyo.exp(model.x) <= 10)
    model.obj = pyo.Objective(expr=model.x, sense=pyo.maximize)
    with pytest.raises(ValueError):
        PyomoProblemHandle(model, solver="ipopt").scenario_representation(extract_structure=True)
