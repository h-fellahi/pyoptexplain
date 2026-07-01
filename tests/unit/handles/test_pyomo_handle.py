"""Unit tests for ``PyomoProblemHandle``.

Verified algebraic inspection routes each problem class to the right
representation and preserves user blocks, groups and ranged constraints; the
basic path solves and ablates without mutating the original model. Rejections
are explicit when a representation does not fit.
"""

import numpy as np
import pytest
from scipy import sparse

from pyoptexplain import Analyzer, PyomoProblemHandle
from pyoptexplain.handles.pyomo import (
    UnsupportedPyomoStructureError,
    _constraint_observations,
    _LinearActivityCache,
)

pyo = pytest.importorskip("pyomo.environ")


def test_lp_inspection():
    model = pyo.ConcreteModel()
    model.I = pyo.RangeSet(2)
    model.x = pyo.Var(model.I, domain=pyo.NonNegativeReals)
    model.demand = pyo.Param(initialize=1.0, mutable=True)
    model.capacity = pyo.Constraint(expr=model.x[1] + model.x[2] <= 4.0)
    model.range = pyo.Constraint(expr=(model.demand, model.x[1], 3.0))
    model.objective = pyo.Objective(expr=2.0 * model.x[1] + model.x[2] + 5.0, sense=pyo.maximize)

    representation = PyomoProblemHandle(
        model, constraint_groups={"operations": ["capacity", "range"]}
    ).linear_representation()

    assert representation.certificate.source == "pyomo_lp_inspection"
    assert representation.certificate.metadata["snapshot_semantics"] is True
    assert representation.variable_names == ["x[1]", "x[2]"]
    assert representation.objective_constant == pytest.approx(5.0)
    assert isinstance(representation.A_ub, sparse.csr_matrix)
    assert len(representation.certificate.refs_for("constraint:range")) == 2  # ranged -> two rows
    assert representation.block("capacity").group == "operations"
    assert Analyzer(representation).solve().objective_value == pytest.approx(12.0)
    assert model.x[1].value is None  # inspection is a snapshot; it does not solve the model


def test_milp_inspection():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.Binary)
    model.y = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(0, 3))
    model.limit = pyo.Constraint(expr=model.x + model.y <= 3)
    model.objective = pyo.Objective(expr=2 * model.x + model.y, sense=pyo.maximize)

    representation = PyomoProblemHandle(model).linear_representation()

    assert representation.certificate.problem_class == "milp"
    assert representation.variable_types == ["binary", "integer"]
    assert Analyzer(representation).solve().success is True
    assert Analyzer(representation).lp_relaxation().representation.certificate.problem_class == "lp"


def test_qp_inspection():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, None))
    model.limit = pyo.Constraint(expr=(0, model.x, 3))
    model.objective = pyo.Objective(expr=model.x**2 - 2 * model.x + 1)

    representation = PyomoProblemHandle(model).quadratic_representation()

    assert representation.certificate.source == "pyomo_qp_inspection"
    assert np.allclose(representation.Q.toarray(), [[2.0]])
    assert representation.c == pytest.approx([-2.0])
    assert Analyzer(representation).solve().objective_value == pytest.approx(0.0, abs=1e-6)


def test_miqp_inspection():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.Binary)
    model.y = pyo.Var(domain=pyo.Integers, bounds=(0, 2))
    model.limit = pyo.Constraint(expr=model.x + model.y <= 2)
    model.objective = pyo.Objective(expr=model.x**2 + model.x * model.y + model.y**2 + model.y)

    representation = PyomoProblemHandle(model).quadratic_representation()

    assert representation.certificate.problem_class == "miqp"
    assert representation.variable_types == ["binary", "integer"]
    assert np.allclose(representation.Q.toarray(), [[2.0, 1.0], [1.0, 2.0]])


def test_inspection_rejects_wrong_and_nonlinear_structure():
    quadratic = pyo.ConcreteModel()
    quadratic.x = pyo.Var()
    quadratic.limit = pyo.Constraint(expr=quadratic.x <= 2)
    quadratic.objective = pyo.Objective(expr=quadratic.x**2)
    with pytest.raises(UnsupportedPyomoStructureError, match="quadratic_representation"):
        PyomoProblemHandle(quadratic).linear_representation()

    nonlinear = pyo.ConcreteModel()
    nonlinear.x = pyo.Var()
    nonlinear.limit = pyo.Constraint(expr=pyo.exp(nonlinear.x) <= 2)
    nonlinear.objective = pyo.Objective(expr=nonlinear.x)
    handle = PyomoProblemHandle(nonlinear)
    with pytest.raises(UnsupportedPyomoStructureError, match="nonlinear"):
        handle.linear_representation()
    assert handle.basic_representation().certificate.source == "pyomo_basic"


def test_basic_solve_and_ablation_preserve_the_original_model():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, None))
    model.capacity = pyo.Constraint(expr=model.x <= 3)
    model.objective = pyo.Objective(expr=model.x, sense=pyo.maximize)
    analyzer = Analyzer(PyomoProblemHandle(model, solver="highs").basic_representation())

    assert analyzer.solve().objective_value == pytest.approx(3.0)
    assert analyzer.ablate_constraint("capacity").result.status == "unbounded"
    assert model.capacity.active is True  # ablation cloned the model; the original is untouched


def test_basic_reads_an_existing_dual_suffix():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, None))
    model.floor = pyo.Constraint(expr=model.x >= 1)
    model.objective = pyo.Objective(expr=model.x)
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    result = PyomoProblemHandle(model, solver="highs").solve()

    assert result.constraint_duals["floor"] == pytest.approx(1.0)


def test_incomplete_registration_is_rejected():
    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()
    model.limit = pyo.Constraint(expr=model.x + model.y <= 2)
    model.objective = pyo.Objective(expr=model.x)

    handle = PyomoProblemHandle(model, variables={"x": model.x})
    with pytest.raises(UnsupportedPyomoStructureError, match="every active variable"):
        handle.linear_representation()


def test_multi_variable_registration_uses_identity_membership():
    # Registering several scalar components by name must match by identity, not
    # ``==`` (which builds a relational expression that raises in a bool context).
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 4.0))
    model.y = pyo.Var(bounds=(0.0, 4.0))
    model.cap = pyo.Constraint(expr=model.x + model.y <= 5.0)
    model.objective = pyo.Objective(expr=model.x + model.y, sense=pyo.maximize)

    handle = PyomoProblemHandle(model, variables={"x": model.x, "y": model.y}, constraints={"cap": model.cap})

    assert set(handle.variables) == {"x", "y"}
    assert {block.name for block in handle.constraint_blocks} == {"cap"}


def test_basic_representation_solves_a_nonlinear_convex_problem_via_ipopt():
    # Convex but neither linear nor quadratic (an exponential constraint): matrix
    # inspection rejects it, yet the basic representation solves it through Pyomo's
    # configured nonlinear solver (ipopt) and still supports block ablation.
    if not pyo.SolverFactory("ipopt").available(exception_flag=False):
        pytest.skip("ipopt is not available")
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 5))
    model.budget = pyo.Constraint(expr=pyo.exp(model.x) <= 10.0)
    model.objective = pyo.Objective(expr=model.x, sense=pyo.maximize)
    handle = PyomoProblemHandle(model, solver="ipopt")
    analyzer = Analyzer(handle.basic_representation())

    with pytest.raises(UnsupportedPyomoStructureError, match="nonlinear"):
        handle.linear_representation()
    assert analyzer.solve().objective_value == pytest.approx(2.302585, abs=1e-4)  # ln 10
    # ablating the budget leaves max x bounded only by the variable's box -> 5.
    assert analyzer.ablate_constraint("budget").result.objective_value == pytest.approx(5.0, abs=1e-4)


def test_linear_activity_cache_matches_pyo_value_extraction():
    # The cached A@primal extraction must agree with the per-constraint
    # ``pyo.value`` path exactly, caching only numeric-coefficient linear blocks
    # and falling back for param-coefficient, quadratic and inactive constraints.
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0.0, 10.0))
    model.y = pyo.Var(bounds=(0.0, 10.0))
    model.p = pyo.Param(initialize=3.0, mutable=True)
    model.lin = pyo.Constraint(expr=2 * model.x + 5 * model.y <= 10)  # cached
    model.rhs_param = pyo.Constraint(expr=model.x + model.y <= model.p)  # cached
    model.eqn = pyo.Constraint(expr=model.x - model.y == 1)  # cached
    model.coef_param = pyo.Constraint(expr=model.p * model.x + model.y <= 12)  # fallback
    model.quad = pyo.Constraint(expr=model.x**2 + model.y <= 30)  # fallback
    constraints = {
        name: getattr(model, name)
        for name in ("lin", "rhs_param", "eqn", "coef_param", "quad")
    }
    cache = _LinearActivityCache(constraints, pyo)
    assert len(cache._row_of) == 3  # only the numeric-coefficient linear blocks

    for x_value, y_value, p_value in ((2.0, 1.0, 3.0), (3.0, 2.0, 5.0), (0.0, 0.0, 10.0)):
        model.x.value, model.y.value, model.p = x_value, y_value, p_value
        cached = cache.observe(constraints, pyo)
        legacy = _constraint_observations(constraints, pyo)
        for got, want in zip(cached, legacy):  # activity, rhs, slack
            assert got.keys() == want.keys()
            assert all(got[key] == pytest.approx(want[key]) for key in want)

    # a deactivated constraint is skipped by both paths
    model.lin.deactivate()
    assert "lin" not in cache.observe(constraints, pyo)[0]
    assert "lin" not in _constraint_observations(constraints, pyo)[0]
