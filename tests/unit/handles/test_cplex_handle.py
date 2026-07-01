"""Unit tests for ``CplexProblemHandle`` (docplex basic/native path).

Registration defaults to every model component keyed by its docplex name, the
basic representation observes the native optimum (LP duals included), and
clone-based ablation leaves the original model intact. Verified matrix
inspection and native scenarios land in later increments.
"""

import numpy as np
import pytest
from scipy import sparse

from pyoptexplain import Analyzer, CplexProblemHandle
from pyoptexplain.handles.cplex import (
    UnsupportedCplexStructureError,
    _constraint_observations,
    _CplexActivityCache,
)

Model = pytest.importorskip("docplex.mp.model").Model


def _production_model():
    # max 40 chairs + 30 tables  s.t. 2c + t <= 100 (labor), c + 2t <= 80 (material)
    model = Model(name="production")
    chairs = model.continuous_var(lb=0, name="chairs")
    tables = model.continuous_var(lb=0, name="tables")
    model.add_constraint(2 * chairs + tables <= 100, ctname="labor")
    model.add_constraint(chairs + 2 * tables <= 80, ctname="material")
    model.maximize(40 * chairs + 30 * tables)
    return model


def test_registration_defaults_to_named_components_and_blocks():
    handle = CplexProblemHandle(_production_model())

    assert set(handle.variables) == {"chairs", "tables"}
    assert {block.name for block in handle.constraint_blocks} == {"labor", "material"}
    assert all(block.kind == "cplex_constraint" for block in handle.constraint_blocks)


def test_basic_representation_observes_the_native_optimum_and_lp_duals():
    handle = CplexProblemHandle(
        _production_model(), constraint_groups={"capacity": ["labor", "material"]}
    )
    analyzer = Analyzer(handle.basic_representation())
    result = analyzer.solve()

    assert analyzer.summary().loc[0, "certificate_status"] == "unknown"
    assert result.objective_value == pytest.approx(2200.0)
    assert result.variable_values == pytest.approx({"chairs": 40.0, "tables": 20.0})
    assert result.constraint_duals["labor"] == pytest.approx(50.0 / 3.0)
    assert result.constraint_duals["material"] == pytest.approx(20.0 / 3.0)
    assert handle.constraint_blocks[0].group == "capacity"


def test_basic_ablation_clones_without_mutating_the_original_model():
    model = _production_model()
    handle = CplexProblemHandle(model)
    analyzer = Analyzer(handle.basic_representation())

    assert analyzer.solve().objective_value == pytest.approx(2200.0)
    # Dropping labor leaves only material (c + 2t <= 80): c=80, t=0 -> 3200.
    assert analyzer.ablate_constraint("labor").result.objective_value == pytest.approx(3200.0)
    # the original model still has both constraints
    assert model.get_constraint_by_name("labor") is not None
    assert model.number_of_constraints == 2


def test_explicit_registration_rejects_a_foreign_component():
    model = _production_model()
    other = Model(name="other")
    stranger = other.continuous_var(lb=0, name="stranger")
    with pytest.raises(ValueError, match="not part of the model"):
        CplexProblemHandle(model, variables={"stranger": stranger})


def test_unknown_group_member_is_rejected():
    with pytest.raises(ValueError, match="unknown names"):
        CplexProblemHandle(
            _production_model(), constraint_groups={"bad": ["labor", "ghost"]}
        )


# --- Verified inspection ----------------------------------------------------
def test_lp_inspection_maps_a_range_to_two_rows():
    model = Model(name="lp")
    x = model.continuous_var(lb=0, ub=10, name="x")
    model.add_range(1, x, 3, "window")  # 1 <= x <= 3 -> two rows
    model.maximize(2 * x + 5)

    representation = CplexProblemHandle(
        model, constraint_groups={"operations": ["window"]}
    ).linear_representation()

    assert representation.certificate.source == "cplex_lp_inspection"
    assert representation.certificate.metadata["snapshot_semantics"] is True
    assert isinstance(representation.A_ub, sparse.csr_matrix)
    window_refs = representation.certificate.refs_for("constraint:window")
    assert len(window_refs) == 2 and all(ref.kind == "ineq_row" for ref in window_refs)
    assert representation.block("window").group == "operations"
    assert representation.objective_constant == pytest.approx(5.0)
    assert Analyzer(representation).solve().objective_value == pytest.approx(11.0)


def test_lp_inspection_reports_duals_and_sensitivity():
    analyzer = Analyzer(CplexProblemHandle(_production_model()).linear_representation())
    duals = analyzer.duals().set_index("name")
    rhs = analyzer.rhs_ranges().set_index("name")

    assert analyzer.solve().objective_value == pytest.approx(2200.0)
    assert duals.loc["labor", "dual"] == pytest.approx(50.0 / 3.0)
    assert (rhs.loc["labor", "range_lower"], rhs.loc["labor", "range_upper"]) == pytest.approx(
        (40.0, 160.0)
    )


def test_milp_inspection_classifies_and_relaxes_to_lp():
    model = Model(name="milp")
    b = model.binary_var(name="b")
    y = model.integer_var(lb=0, ub=3, name="y")
    model.add_constraint(b + y <= 3, ctname="limit")
    model.maximize(2 * b + y)
    analyzer = Analyzer(CplexProblemHandle(model).linear_representation())

    assert analyzer.representation.certificate.problem_class == "milp"
    assert analyzer.representation.variable_types == ["binary", "integer"]
    assert analyzer.solve().objective_value == pytest.approx(4.0)
    assert analyzer.lp_relaxation().representation.certificate.problem_class == "lp"


def test_qp_inspection():
    model = Model(name="qp")
    x = model.continuous_var(lb=0, ub=10, name="x")
    model.minimize(x * x - 2 * x + 1)  # (x - 1)^2

    representation = CplexProblemHandle(model).quadratic_representation()

    assert representation.certificate.source == "cplex_qp_inspection"
    assert np.allclose(representation.Q.toarray(), [[2.0]])
    assert representation.c == pytest.approx([-2.0])
    assert Analyzer(representation).solve().objective_value == pytest.approx(0.0, abs=1e-6)


def test_miqp_inspection():
    model = Model(name="miqp")
    x = model.binary_var(name="x")
    y = model.integer_var(lb=0, ub=2, name="y")
    model.add_constraint(x + y <= 2, ctname="limit")
    model.minimize(x * x + x * y + y * y + y)

    representation = CplexProblemHandle(model).quadratic_representation()

    assert representation.certificate.problem_class == "miqp"
    assert representation.variable_types == ["binary", "integer"]
    assert np.allclose(representation.Q.toarray(), [[2.0, 1.0], [1.0, 2.0]])


def test_inspection_rejects_the_wrong_objective_class():
    linear = Model(name="linear")
    a = linear.continuous_var(lb=0, ub=5, name="a")
    linear.add_constraint(a <= 3, ctname="c")
    linear.maximize(a)
    with pytest.raises(UnsupportedCplexStructureError, match="linear_representation"):
        CplexProblemHandle(linear).quadratic_representation()

    quadratic = Model(name="quadratic")
    z = quadratic.continuous_var(lb=0, ub=5, name="z")
    quadratic.minimize(z * z)
    with pytest.raises(UnsupportedCplexStructureError, match="quadratic_representation"):
        CplexProblemHandle(quadratic).linear_representation()


def test_inspection_requires_complete_registration():
    model = _production_model()
    chairs = model.get_var_by_name("chairs")
    handle = CplexProblemHandle(model, variables={"chairs": chairs})
    with pytest.raises(UnsupportedCplexStructureError, match="every variable"):
        handle.linear_representation()


def test_basic_representation_solves_a_convex_qcp_via_its_native_solver():
    # Convex but neither linear nor quadratic-objective (a quadratic constraint):
    # matrix inspection rejects it, yet the basic representation solves it
    # natively and still supports block ablation.
    model = Model(name="qcp")
    x = model.continuous_var(lb=-10, ub=10, name="x")
    y = model.continuous_var(lb=-10, ub=10, name="y")
    ball = model.add_constraint(x * x + y * y <= 2.0, ctname="ball")
    model.minimize(x + y)
    handle = CplexProblemHandle(model, variables={"x": x, "y": y}, constraints={"ball": ball})
    analyzer = Analyzer(handle.basic_representation())

    with pytest.raises(UnsupportedCplexStructureError):
        handle.linear_representation()
    assert analyzer.solve().objective_value == pytest.approx(-2.0, abs=1e-5)
    # ablating the ball leaves min x + y bounded only by the variable boxes.
    assert analyzer.ablate_constraint("ball").result.objective_value == pytest.approx(-20.0)


def test_cplex_activity_cache_matches_lhs_solution_value_extraction():
    # The cached A@primal extraction must agree with the docplex
    # ``lhs.solution_value`` path on activity, rhs, slack and duals, including a
    # bare-variable constraint left-hand side.
    model = Model()
    x = model.continuous_var(lb=0.0, ub=10.0, name="x")
    y = model.continuous_var(lb=0.0, ub=10.0, name="y")
    cap = model.add_constraint(2 * x + 3 * y + 1 <= 12, ctname="cap")
    bare = model.add_constraint(x <= 5, ctname="bare")  # bare-Var lhs
    model.maximize(x + y)
    model.solve()
    constraints = {"cap": cap, "bare": bare}

    cache = _CplexActivityCache(constraints)
    cached = cache.observe(constraints, has_solution=True, is_mip=False)
    legacy = _constraint_observations(constraints, has_solution=True, is_mip=False)
    for got, want in zip(cached, legacy):  # activity, rhs, slack, duals
        assert got.keys() == want.keys()
        assert all(got[key] == pytest.approx(want[key]) for key in want)
