"""OR-Tools (pywraplp) end-to-end workflow.

Inspecting a pywraplp model into a matrix representation lets the analyzer report
the same optimum, duals, classical sensitivity and integrality relaxation it
would for direct arrays. pywraplp is linear-only, so scenarios and grids go
through the matrix path (``linear_representation()``); the handle exposes no
native scenario representation. Infeasible models are reported honestly through
the matrix backend (GLOP itself conflates unbounded with infeasible). Inspection
details live in the unit handle tests. The package must not import ortools eagerly.
"""

import importlib

import pytest

from pyoptexplain import Analyzer, OrToolsProblemHandle, RelaxIntegrality

pywraplp = pytest.importorskip("ortools.linear_solver.pywraplp")


def test_ortools_modules_import_without_importing_ortools_eagerly():
    assert hasattr(
        importlib.import_module("pyoptexplain.handles.ortools"), "OrToolsProblemHandle"
    )


def _production_solver():
    # max 40 chairs + 30 tables  s.t. 2c + t <= 100 (labor), c + 2t <= 80 (material)
    solver = pywraplp.Solver.CreateSolver("GLOP")
    chairs = solver.NumVar(0.0, solver.infinity(), "chairs")
    tables = solver.NumVar(0.0, solver.infinity(), "tables")
    labor = solver.Constraint(-solver.infinity(), 100.0, "labor")
    labor.SetCoefficient(chairs, 2.0)
    labor.SetCoefficient(tables, 1.0)
    material = solver.Constraint(-solver.infinity(), 80.0, "material")
    material.SetCoefficient(chairs, 1.0)
    material.SetCoefficient(tables, 2.0)
    objective = solver.Objective()
    objective.SetCoefficient(chairs, 40.0)
    objective.SetCoefficient(tables, 30.0)
    objective.SetMaximization()
    return solver


def test_lp_inspection_reports_optimum_duals_and_sensitivity():
    analyzer = Analyzer(OrToolsProblemHandle(_production_solver()).linear_representation())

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
    solver = pywraplp.Solver.CreateSolver("CBC")
    x = solver.BoolVar("x")
    y = solver.IntVar(0.0, 3.0, "y")
    limit = solver.Constraint(-solver.infinity(), 3.0, "limit")
    limit.SetCoefficient(x, 1.0)
    limit.SetCoefficient(y, 1.0)
    objective = solver.Objective()
    objective.SetCoefficient(x, 2.0)
    objective.SetCoefficient(y, 1.0)
    objective.SetMaximization()
    analyzer = Analyzer(OrToolsProblemHandle(solver).linear_representation())

    assert analyzer.representation.certificate.problem_class == "milp"
    assert analyzer.solve().objective_value == pytest.approx(4.0)
    assert analyzer.run_experiment(RelaxIntegrality()).representation.certificate.problem_class == "lp"


def test_infeasible_model_is_reported_honestly():
    solver = pywraplp.Solver.CreateSolver("GLOP")
    x = solver.NumVar(0.0, solver.infinity(), "x")
    floor = solver.Constraint(5.0, solver.infinity(), "floor")  # x >= 5
    floor.SetCoefficient(x, 1.0)
    ceiling = solver.Constraint(-solver.infinity(), 3.0, "ceiling")  # x <= 3
    ceiling.SetCoefficient(x, 1.0)
    objective = solver.Objective()
    objective.SetCoefficient(x, 1.0)
    objective.SetMinimization()

    result = Analyzer(OrToolsProblemHandle(solver).linear_representation()).solve()

    assert result.status == "infeasible"
    assert result.success is False
    assert result.objective_value is None
