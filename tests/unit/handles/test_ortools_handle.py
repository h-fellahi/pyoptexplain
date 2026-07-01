"""Unit tests for ``OrToolsProblemHandle`` (pywraplp basic/native path).

Registration defaults to every native component keyed by its OR-Tools name, the
basic representation observes the native optimum (LP duals included), and groups
are validated strictly. Verified matrix inspection and native scenarios land in
later increments and are not exercised here.
"""

import numpy as np
import pytest
from scipy import sparse

from pyoptexplain import Analyzer, OrToolsProblemHandle
from pyoptexplain.handles.ortools import UnsupportedOrToolsStructureError

pywraplp = pytest.importorskip("ortools.linear_solver.pywraplp")
mathopt = pytest.importorskip("ortools.math_opt.python.mathopt")


def _production_solver():
    # max 40 c + 30 t  s.t. 2c + t <= 100 (labor), c + 2t <= 80 (material); c,t >= 0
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


def test_registration_defaults_to_named_components_and_blocks():
    handle = OrToolsProblemHandle(_production_solver())

    assert set(handle.variables) == {"chairs", "tables"}
    assert {block.name for block in handle.constraint_blocks} == {"labor", "material"}
    assert all(block.kind == "ortools_linear_constraint" for block in handle.constraint_blocks)


def test_basic_representation_observes_the_native_optimum_and_lp_duals():
    handle = OrToolsProblemHandle(
        _production_solver(), constraint_groups={"capacity": ["labor", "material"]}
    )
    analyzer = Analyzer(handle.basic_representation())
    result = analyzer.solve()

    assert analyzer.summary().loc[0, "certificate_status"] == "unknown"
    assert result.objective_value == pytest.approx(2200.0)
    assert result.variable_values == pytest.approx({"chairs": 40.0, "tables": 20.0})
    assert result.constraint_slack["labor"] == pytest.approx(0.0, abs=1e-9)
    assert result.constraint_duals["labor"] == pytest.approx(50.0 / 3.0)
    assert handle.constraint_blocks[0].group == "capacity"


def test_explicit_registration_rejects_a_foreign_component():
    solver = _production_solver()
    other = pywraplp.Solver.CreateSolver("GLOP")
    stranger = other.NumVar(0.0, 1.0, "stranger")
    with pytest.raises(ValueError, match="not part of the model"):
        OrToolsProblemHandle(solver, variables={"stranger": stranger})


def test_unknown_group_member_is_rejected():
    with pytest.raises(ValueError, match="unknown names"):
        OrToolsProblemHandle(
            _production_solver(), constraint_groups={"bad": ["labor", "ghost"]}
        )


def test_basic_ablation_rebuilds_a_reduced_model_without_mutating_the_original():
    handle = OrToolsProblemHandle(_production_solver())
    analyzer = Analyzer(handle.basic_representation())

    assert analyzer.solve().objective_value == pytest.approx(2200.0)
    # Dropping the labor limit leaves only material (c + 2t <= 80): c=80, t=0.
    assert analyzer.ablate_constraint("labor").result.objective_value == pytest.approx(3200.0)
    # Iterative ablation composes over the already-reduced model; removing both
    # capacity limits makes the maximization ill-posed. (GLOP conflates unbounded
    # with infeasible, so we assert the honest "no successful optimum" rather than
    # a specific status.)
    reduced = analyzer.representation.with_removed_block("labor").with_removed_block(
        "material"
    )
    assert Analyzer(reduced).solve().success is False
    assert handle.model.NumConstraints() == 2  # the original solver is untouched


def test_lp_inspection_reconstructs_the_optimum_and_maps_a_ranged_block():
    solver = pywraplp.Solver.CreateSolver("GLOP")
    x = solver.NumVar(0.0, solver.infinity(), "x")
    ranged = solver.Constraint(1.0, 3.0, "window")  # 1 <= x <= 3 -> two rows
    ranged.SetCoefficient(x, 1.0)
    objective = solver.Objective()
    objective.SetCoefficient(x, 2.0)
    objective.SetOffset(5.0)
    objective.SetMaximization()

    representation = OrToolsProblemHandle(
        solver, constraint_groups={"operations": ["window"]}
    ).linear_representation()

    assert representation.certificate.source == "ortools_lp_inspection"
    assert representation.certificate.metadata["snapshot_semantics"] is True
    assert representation.variable_names == ["x"]
    assert representation.objective_constant == pytest.approx(5.0)
    assert isinstance(representation.A_ub, sparse.csr_matrix)
    window_refs = representation.certificate.refs_for("constraint:window")
    assert len(window_refs) == 2 and all(ref.kind == "ineq_row" for ref in window_refs)
    assert representation.block("window").group == "operations"
    assert Analyzer(representation).solve().objective_value == pytest.approx(11.0)


def test_milp_inspection_classifies_binary_and_integer_and_relaxes_to_lp():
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
    assert analyzer.representation.variable_types == ["binary", "integer"]
    assert analyzer.solve().objective_value == pytest.approx(4.0)
    assert analyzer.lp_relaxation().representation.certificate.problem_class == "lp"


def test_quadratic_representation_is_rejected_for_a_linear_model():
    handle = OrToolsProblemHandle(_production_solver())
    with pytest.raises(UnsupportedOrToolsStructureError, match="linear_representation"):
        handle.quadratic_representation()


# --- MathOpt backend (LP/MILP/QP/MIQP) --------------------------------------
def test_mathopt_qp_inspection():
    model = mathopt.Model(name="qp")
    x = model.add_variable(lb=0.0, ub=10.0, name="x")
    model.minimize(x * x - 2.0 * x + 1.0)  # (x - 1)^2

    representation = OrToolsProblemHandle(model).quadratic_representation()

    assert representation.certificate.source == "ortools_qp_inspection"
    assert representation.certificate.metadata["inspection_method"] == "mathopt_model"
    assert np.allclose(representation.Q.toarray(), [[2.0]])
    assert representation.c == pytest.approx([-2.0])
    assert representation.objective_constant == pytest.approx(1.0)
    assert Analyzer(representation).solve().objective_value == pytest.approx(0.0, abs=1e-6)


def test_mathopt_miqp_inspection():
    model = mathopt.Model(name="miqp")
    x = model.add_variable(lb=0.0, ub=1.0, is_integer=True, name="x")
    y = model.add_variable(lb=0.0, ub=2.0, is_integer=True, name="y")
    model.add_linear_constraint(x + y <= 2.0, name="limit")
    model.minimize(x * x + x * y + y * y + y)

    representation = OrToolsProblemHandle(model).quadratic_representation()

    assert representation.certificate.problem_class == "miqp"
    assert representation.variable_types == ["binary", "integer"]
    assert np.allclose(representation.Q.toarray(), [[2.0, 1.0], [1.0, 2.0]])


def test_mathopt_milp_inspection_solves_through_the_matrix_backend():
    model = mathopt.Model(name="milp")
    b = model.add_variable(lb=0.0, ub=1.0, is_integer=True, name="b")
    y = model.add_variable(lb=0.0, ub=3.0, is_integer=True, name="y")
    model.add_linear_constraint(b + y <= 3.0, name="limit")
    model.maximize(2.0 * b + y)
    analyzer = Analyzer(OrToolsProblemHandle(model).linear_representation())

    assert analyzer.representation.certificate.problem_class == "milp"
    assert analyzer.solve().objective_value == pytest.approx(4.0)


def test_mathopt_lp_inspection_and_basic_solve_observe_native_duals():
    model = mathopt.Model(name="lp")
    x = model.add_variable(lb=0.0, ub=10.0, name="x")
    model.add_linear_constraint(x <= 5.0, name="cap")
    model.maximize(2.0 * x)
    handle = OrToolsProblemHandle(model)

    assert handle.linear_representation().certificate.problem_class == "lp"
    assert Analyzer(handle.linear_representation()).solve().objective_value == pytest.approx(10.0)
    basic = Analyzer(handle.basic_representation()).solve()
    assert basic.objective_value == pytest.approx(10.0)
    assert basic.constraint_duals["cap"] == pytest.approx(2.0)  # GLOP exposes LP duals


def test_mathopt_inspection_rejects_the_wrong_objective_class():
    linear = mathopt.Model(name="linear")
    a = linear.add_variable(lb=0.0, ub=5.0, name="a")
    linear.add_linear_constraint(a <= 3.0, name="c")
    linear.maximize(a)
    with pytest.raises(UnsupportedOrToolsStructureError, match="linear_representation"):
        OrToolsProblemHandle(linear).quadratic_representation()

    quadratic = mathopt.Model(name="quadratic")
    b = quadratic.add_variable(lb=0.0, ub=5.0, name="b")
    quadratic.minimize(b * b)
    with pytest.raises(UnsupportedOrToolsStructureError, match="quadratic_representation"):
        OrToolsProblemHandle(quadratic).linear_representation()


def test_mathopt_basic_ablation_does_not_mutate_the_original_model():
    model = mathopt.Model(name="lp")
    x = model.add_variable(lb=0.0, ub=10.0, name="x")
    model.add_linear_constraint(x <= 4.0, name="cap")
    model.maximize(x)
    analyzer = Analyzer(OrToolsProblemHandle(model).basic_representation())

    assert analyzer.solve().objective_value == pytest.approx(4.0)
    # Dropping the cap leaves max x bounded only by the variable's ub (10).
    reduced = analyzer.representation.with_removed_block("cap")
    assert Analyzer(reduced).solve().objective_value == pytest.approx(10.0)
    assert len(list(model.linear_constraints())) == 1  # original untouched


def test_inspection_requires_complete_registration():
    solver = _production_solver()
    chairs = solver.variables()[0]
    handle = OrToolsProblemHandle(solver, variables={"chairs": chairs})
    with pytest.raises(UnsupportedOrToolsStructureError, match="every variable"):
        handle.linear_representation()
