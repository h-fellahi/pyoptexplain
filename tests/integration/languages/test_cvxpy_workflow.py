"""CVXPY end-to-end workflow and capabilities.

Wrapping a native ``cvxpy.Problem``: verified LP/QP inspection reproduces the
native optimum (with multi-row atoms and variable-attribute bounds), the basic
representation observes native duals with honest ``unknown`` provenance, and
native parameter scenarios/grids reuse the problem object and restore its state.
The package must not import cvxpy eagerly.
"""

import importlib

import numpy as np
import pytest

from pyoptexplain import (
    Analyzer,
    GridAxis,
    RemoveConstraint,
    ScenarioCase,
    SetParameter,
)
from pyoptexplain.handles import CvxpyProblemHandle
from pyoptexplain.handles.cvxpy import UnsupportedCvxpyStructureError


def test_cvxpy_modules_import_without_importing_cvxpy_eagerly():
    assert hasattr(importlib.import_module("pyoptexplain.handles.cvxpy"), "CvxpyProblemHandle")
    assert hasattr(
        importlib.import_module("pyoptexplain.representations.cvxpy_scenario"),
        "CvxpyScenarioRepresentation",
    )


# --- Verified inspection matches the native solve ---------------------------

def test_lp_inspection_matches_native_solve_and_maps_rows_to_blocks():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    limits = x <= np.array([1.0, 2.0])
    balance = cp.sum(x) == 1.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(3.0 + x[0] + 2.0 * x[1]), [limits, balance]),
        variables={"x": x},
        constraints={"limits": limits, "balance": balance},
        constraint_groups={"policy": ["limits", "balance"]},
    )

    native = handle.solve()
    representation = handle.linear_representation()
    extracted = representation.solve()

    assert representation.certificate.source == "cvxpy_lp_inspection"
    assert representation.certificate.metadata["canonicalization_target"] == "SCIPY"
    assert representation.certificate.metadata["cvxpy_version_in_exercised_family"] is True
    assert representation.objective_constant == pytest.approx(3.0)
    assert len(representation.certificate.refs_for("constraint:limits")) == 2  # vector -> two rows
    assert {block.group for block in representation.constraint_blocks} == {"policy"}
    assert extracted.objective_value == pytest.approx(6.0)
    assert extracted.objective_value == pytest.approx(native.objective_value)
    assert extracted.variable_values == pytest.approx(native.variable_values)


@pytest.mark.parametrize("atom", ["abs", "norm1"])
def test_lp_producing_atoms_map_to_multiple_rows(atom):
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    if atom == "abs":
        expression, objective = cp.abs(x[0] - x[1]), x[0] - x[1]
    else:
        expression, objective = cp.norm(x, 1), x[0] + 2.0 * x[1]
    limit = expression <= 3.0
    balance = cp.sum(x) == 0.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(objective), [limit, balance]),
        variables={"x": x},
        constraints={"limit": limit, "balance": balance},
    )

    native = handle.solve()
    representation = handle.linear_representation()

    assert len(representation.certificate.refs_for("constraint:limit")) > 1
    assert any(name.startswith("cvxpy_aux_") for name in representation.variable_names)
    assert representation.solve().objective_value == pytest.approx(native.objective_value)


def test_qp_inspection_matches_native_solve():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    demand = cp.sum(x) >= 1.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(cp.quad_form(x, np.eye(2)) + np.array([1.0, 2.0]) @ x + 3.0), [demand]),
        variables={"x": x},
        constraints={"demand": demand},
    )

    native = handle.solve()
    representation = handle.quadratic_representation()

    assert representation.certificate.source == "cvxpy_qp_inspection"
    assert representation.certificate.metadata["canonicalization_target"] == "OSQP"
    assert representation.objective_constant == pytest.approx(3.0)
    assert representation.solve().objective_value == pytest.approx(native.objective_value, abs=1e-5)


def test_variable_attributes_and_signs_become_bounds():
    cp = pytest.importorskip("cvxpy")
    bounded = cp.Variable(2, name="x", bounds=[-1.0, 3.0])
    capacity = cp.sum(bounded) <= 5.0
    representation = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(2.0 * bounded[0] + bounded[1]), [capacity]),
        variables={"x": bounded},
        constraints={"capacity": capacity},
    ).linear_representation()
    assert representation.bounds == [(-1.0, 3.0), (-1.0, 3.0)]

    nonneg = cp.Variable(name="x", nonneg=True)
    nonpos = cp.Variable(name="y", nonpos=True)
    signed_capacity = nonneg - nonpos <= 3.0
    signed = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(nonneg + nonpos), [signed_capacity]),
        variables={"x": nonneg, "y": nonpos},
        constraints={"capacity": signed_capacity},
    ).linear_representation()
    assert signed.bounds == [(0.0, None), (None, 0.0)]


# --- Basic observation and native dual provenance ---------------------------

def test_basic_observes_native_duals_with_unknown_provenance():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x")
    floor = x >= 1.0
    analyzer = Analyzer(
        CvxpyProblemHandle(
            cp.Problem(cp.Minimize(x), [floor, x <= 3.0]),
            variables={"x": x},
            constraints={"floor": floor, "capacity": x <= 3.0},
        ).basic_representation()
    )

    floor_row = analyzer.duals().set_index("name").loc["floor"]
    assert floor_row["dual"] == pytest.approx(1.0)
    assert floor_row["dual_source"] == "cvxpy_constraint_dual"
    assert floor_row["certificate_status"] == "unknown"
    assert bool(floor_row["mapped_to_representation"]) is False


def test_vector_duals_are_component_details_not_a_block_aggregate():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    floor = x >= np.array([1.0, 2.0])
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(cp.sum(x)), [floor]),
        variables={"x": x},
        constraints={"floor": floor},
    )
    analyzer = Analyzer(handle.basic_representation())

    assert np.isnan(analyzer.duals().set_index("name").loc["floor", "dual"])  # no honest aggregate
    details = analyzer.dual_details()
    assert details["detail_name"].tolist() == ["floor[0]", "floor[1]"]
    assert details["dual"].tolist() == pytest.approx([1.0, 1.0])


def test_l1_budget_block_withholds_its_scalar_dual():
    # An l1 budget lowers with auxiliary variables into several rows, only one
    # of which carries the budget. The certificate does not record which, so no
    # scalar block dual is sound: it is withheld (NaN) and the components are
    # deferred to dual_details.
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    budget = cp.norm(x, 1) <= 1.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(-cp.sum(x)), [budget]),
        variables={"x": x},
        constraints={"l1_budget": budget},
    )

    linear = Analyzer(handle.linear_representation())
    row = linear.constraints().set_index("name").loc["l1_budget"]
    assert bool(row["binding"]) is True
    assert np.isnan(row["dual"])
    components = linear.dual_details()
    assert (components["name"] == "l1_budget").any()


def test_shared_rhs_block_withholds_the_coincidental_scalar_dual():
    # A vector inequality x <= b shares one scalar right-hand side across every
    # row (the inf-norm budget structure), so the marginal value of b is the
    # SUM of the row duals. Here both rows bind with equal component duals, so
    # the old magnitude-agreement aggregate returned that single value and was
    # silently wrong by a factor of the block width. The sound rule withholds
    # the scalar and directs to dual_details, whose components recover the sum.
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    cap = x <= 1.0
    floor = x >= 0.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(-cp.sum(x)), [cap, floor]),
        variables={"x": x},
        constraints={"cap": cap, "floor": floor},
    )

    linear = Analyzer(handle.linear_representation())
    row = linear.constraints().set_index("name").loc["cap"]
    assert bool(row["binding"]) is True
    assert np.isnan(row["dual"])

    details = linear.dual_details()
    cap_components = details.loc[details["name"] == "cap", "dual"].to_numpy()
    assert cap_components == pytest.approx([-1.0, -1.0])
    # The true marginal of the shared RHS is the sum, not either component: the
    # naive aggregate would have reported a single row's value.
    assert np.nansum(cap_components) == pytest.approx(-2.0)


# --- Native scenarios and grids ---------------------------------------------

def test_native_scenarios_remove_a_constraint_via_rebuild():
    # A cvxpy constraint exposes no DPP-safe RHS parameter, so RemoveConstraint
    # cannot be freed in place; rather than raise, it routes to the rebuild
    # fallback (rebuild the problem without the block and solve). The optimum
    # matches a physical ablation, and a parameter set in the same case still
    # applies to the shared (here inert) parameter.
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x", nonneg=True)
    y = cp.Variable(name="y", nonneg=True)
    cap = cp.Parameter(nonneg=True, name="cap", value=1.5)
    total = x + y <= cap
    x_cap = x <= 1.0
    y_cap = y <= 1.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x + y), [total, x_cap, y_cap]),
        variables={"x": x, "y": y},
        constraints={"total": total, "x_cap": x_cap, "y_cap": y_cap},
        parameters={"cap": cap},
    )

    ablated = (
        Analyzer(handle.basic_representation()).ablate_constraint("total").result.objective_value
    )

    representation = handle.scenario_representation(parameters=["cap"])
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),  # x+y<=1.5 binds -> 1.5
            "remove_total": ScenarioCase((RemoveConstraint("total"),)),  # rebuild -> 2.0
            "remove_and_set": ScenarioCase(
                (RemoveConstraint("total"), SetParameter("cap", 0.5))
            ),  # cap is inert once total is gone -> 2.0
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([1.5, ablated, 2.0])
    assert results["representation_kind"].tolist() == ["cvxpy_scenario"] * 3
    # The rebuilt rows are dropped from the report (not kept as inactive), and the
    # shared parameter is restored to its baseline afterwards.
    assert "dual:total" not in results.columns or np.isnan(results.loc[1, "dual:total"])
    assert representation.parameters["cap"].value == pytest.approx(1.5)


def test_native_scenarios_report_comparisons_and_reuse_the_problem():
    cp = pytest.importorskip("cvxpy")
    production = cp.Variable(name="production", nonneg=True)
    demand = cp.Parameter(nonneg=True, name="demand", value=1.0)
    floor = production >= demand
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(production), [floor, production <= 3.0]),
        variables={"production": production},
        constraints={"demand": floor, "capacity": production <= 3.0},
        parameters={"demand": demand},
    )
    representation = handle.scenario_representation(parameters=["demand"])
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase((SetParameter("demand", 1.0),)),
            "high": ScenarioCase((SetParameter("demand", 2.0),)),
            "infeasible": ScenarioCase((SetParameter("demand", 5.0),)),
        }
    )

    assert representation.certificate.status == "verified"
    assert representation.certificate.source == "cvxpy_handle_registration"
    assert results["objective_value"].tolist()[:2] == pytest.approx([1.0, 2.0])
    assert results.loc[1, "objective_change"] == pytest.approx(1.0)
    assert np.isnan(results.loc[2, "objective_change"])  # infeasible
    assert results["execution_mode"].tolist() == ["native_reuse"] * 3
    assert results["native_reuse_scope"].tolist() == ["cvxpy_problem_object"] * 3
    assert results["cvxpy_is_dpp"].tolist() == [True] * 3
    assert demand.value == pytest.approx(1.0)  # restored to baseline


def test_native_qp_scenarios_change_the_quadratic_objective_via_a_parameter():
    cp = pytest.importorskip("cvxpy")
    baseline = np.array([[2.0, 0.5], [0.5, 2.0]])
    sigma = cp.Parameter((2, 2), PSD=True, name="sigma", value=baseline)
    weights = cp.Variable(2, name="weights", nonneg=True)
    fully_invested = cp.sum(weights) == 1.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(cp.quad_form(weights, sigma)), [fully_invested]),
        variables={"weights": weights},
        constraints={"fully_invested": fully_invested},
        parameters={"sigma": sigma},
        # A parameterized covariance makes quad_form non-DPP, so each scenario
        # re-canonicalizes; acknowledge that rather than warn.
        solver_options={"ignore_dpp": True},
    )
    representation = handle.scenario_representation(parameters=["sigma"])

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase((SetParameter("sigma", baseline),)),
            "variance_surge": ScenarioCase(
                (SetParameter("sigma", np.array([[3.0, 0.5], [0.5, 3.0]])),)
            ),
            "diversifying": ScenarioCase(
                (SetParameter("sigma", np.array([[2.0, -0.5], [-0.5, 2.0]])),)
            ),
        }
    )

    # An equal-weight portfolio is optimal by symmetry; the variance follows the
    # changed covariance, including the off-diagonal in the diversifying case.
    assert results["status"].tolist() == ["optimal"] * 3
    assert results["objective_value"].tolist() == pytest.approx([1.25, 1.75, 0.75], abs=1e-3)
    assert np.allclose(sigma.value, baseline)  # restored to baseline


def test_scenarios_validate_before_solving_and_restore_on_failure(monkeypatch):
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x")
    demand = cp.Parameter(nonneg=True, name="demand", value=1.0)
    floor = x >= demand
    representation = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(x), [floor]),
        variables={"x": x},
        constraints={"floor": floor},
        parameters={"demand": demand},
    ).scenario_representation()
    solve_calls = 0
    original_solve = representation.solve

    def counted_solve(*args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(representation, "solve", counted_solve)
    analyzer = Analyzer(representation)

    with pytest.raises(KeyError, match="Unknown CVXPY parameter"):
        analyzer.run_scenarios({"bad": ScenarioCase((SetParameter("missing", 2.0),))})
    assert solve_calls == 0  # invalid cases rejected before any solve
    with pytest.raises(ValueError):
        analyzer.run_scenarios({"invalid": ScenarioCase((SetParameter("demand", -1.0),))})
    assert demand.value == pytest.approx(1.0)  # restored after the failed assignment


def test_cvxpy_solver_error_becomes_a_row_and_restores_the_parameter():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x")
    demand = cp.Parameter(name="demand", value=1.0)
    floor = x >= demand
    representation = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(x), [floor]),
        variables={"x": x},
        constraints={"floor": floor},
        parameters={"demand": demand},
        solver="NOT_A_REAL_SOLVER",
    ).scenario_representation()

    results = Analyzer(representation).run_scenarios({"failure": ScenarioCase((SetParameter("demand", 2.0),))})

    assert results.loc[0, "status"] == "solver_error"
    assert results.loc[0, "objective_change"] is None
    assert representation.parameters["demand"].value == pytest.approx(1.0)


def test_cvxpy_grid_keeps_unknown_binding_nan_and_restores_parameters():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x")
    demand = cp.Parameter(name="demand", value=1.0)
    floor = x >= demand
    representation = CvxpyProblemHandle(
        cp.Problem(cp.Minimize(x), [floor]),
        variables={"x": x},
        constraints={"floor": floor},
        parameters={"demand": demand},
    ).scenario_representation()

    grid = Analyzer(representation).explore_grid([GridAxis.parameter("demand", [1.0, 2.0])])

    assert grid.dataset["objective_value"].values.tolist() == pytest.approx([1.0, 2.0])
    assert np.isnan(grid.dataset["constraint_binding"].values).all()  # native binding is unknown
    assert demand.value == pytest.approx(1.0)


# --- Honest rejection and explicit selection --------------------------------

@pytest.mark.parametrize("case", ["norm2", "quadratic_objective", "incomplete"])
def test_inspection_rejects_unsupported_structure_but_basic_still_works(case):
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(2, name="x")
    if case == "norm2":
        constraint = cp.norm(x, 2) <= 1.0
        handle = CvxpyProblemHandle(
            cp.Problem(cp.Minimize(cp.sum(x)), [constraint]),
            variables={"x": x},
            constraints={"risk": constraint},
        )
    elif case == "quadratic_objective":
        handle = CvxpyProblemHandle(
            cp.Problem(cp.Minimize(cp.sum_squares(x)), [x >= 1.0]),
            variables={"x": x},
            constraints={"floor": x >= 1.0},
        )
    else:  # a registered constraint set that does not cover every problem constraint
        handle = CvxpyProblemHandle(
            cp.Problem(cp.Maximize(cp.sum(x)), [x >= 0.0, cp.sum(x) <= 2.0]),
            variables={"x": x},
            constraints={"capacity": cp.sum(x) <= 2.0},
        )

    with pytest.raises(UnsupportedCvxpyStructureError):
        handle.linear_representation()
    assert handle.basic_representation().certificate.source == "cvxpy_basic"


def test_handle_requires_an_explicit_representation():
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x")
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x), [x <= 1.0]),
        variables={"x": x},
        constraints={"capacity": x <= 1.0},
    )

    assert not hasattr(handle, "to_representation")
    assert not hasattr(handle, "available_representations")
    with pytest.raises(TypeError, match="Choose an explicit representation"):
        Analyzer(handle)


def test_native_scenarios_solve_a_nonlinear_convex_problem():
    # The scenario representation solves a convex but non-LP/QP (exponential-cone)
    # problem through cvxpy's native solver, mutating a registered parameter.
    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x")
    budget = cp.Parameter(nonneg=True, name="budget", value=10.0)
    constr = cp.exp(x) <= budget
    representation = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x), [constr]),
        variables={"x": x},
        constraints={"budget_constr": constr},
        parameters={"budget": budget},
        solver="CLARABEL",
    ).scenario_representation()

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),  # exp(x) <= 10 -> ln 10 ~ 2.3026
            "tighter": ScenarioCase((SetParameter("budget", 7.389056),)),  # e^2 -> x <= 2
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([2.302585, 2.0], abs=1e-3)
    assert representation.parameters["budget"].value == pytest.approx(10.0)  # restored


def _linear_handle(solver=None):
    cp = pytest.importorskip("cvxpy")
    production = cp.Variable(name="production", nonneg=True)
    demand = cp.Parameter(nonneg=True, name="demand", value=1.0)
    floor = production >= demand
    capacity = production <= 3.0
    return CvxpyProblemHandle(
        cp.Problem(cp.Minimize(production), [floor, capacity]),
        variables={"production": production},
        constraints={"demand": floor, "capacity": capacity},
        parameters={"demand": demand},
        solver=solver,
    )


def test_linear_scenario_warns_on_an_explicit_conic_solver():
    # A linear problem explicitly configured with a conic/interior-point solver is
    # flagged: a dedicated LP solver is faster for repeated scenario solves.
    pytest.importorskip("cvxpy")
    with pytest.warns(UserWarning, match="linear but is configured to solve"):
        _linear_handle(solver="CLARABEL").scenario_representation()


def test_linear_scenario_default_solver_does_not_warn(recwarn):
    # No configured solver means no second-guessing: the user's (non-)choice stands.
    pytest.importorskip("cvxpy")
    representation = _linear_handle(solver=None).scenario_representation()
    assert representation.solver is None
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]


def test_auto_select_solver_picks_highs_for_a_linear_scenario(recwarn):
    cp = pytest.importorskip("cvxpy")
    if "HIGHS" not in cp.installed_solvers():
        pytest.skip("HiGHS is not available to cvxpy")
    representation = _linear_handle(solver=None).scenario_representation(
        auto_select_solver=True
    )
    assert representation.solver == "HIGHS"
    assert not [w for w in recwarn.list if issubclass(w.category, UserWarning)]
    # the auto-selected solver still produces the right answers
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase((SetParameter("demand", 1.0),)),
            "high": ScenarioCase((SetParameter("demand", 2.0),)),
        }
    )
    assert results["objective_value"].tolist() == pytest.approx([1.0, 2.0])


def test_extract_structure_downgrades_a_linear_scenario_to_the_matrix_path():
    # extract_structure=True drops the cvxpy parameter/native-mutation mechanism and
    # routes an extractable LP through the structured matrix scenario path, which takes
    # typed matrix changes (e.g. ChangeRHS) instead of SetParameter.
    from pyoptexplain import ChangeRHS, LinearMatrixScenarioRepresentation

    cp = pytest.importorskip("cvxpy")
    x = cp.Variable(name="x", nonneg=True)
    capacity = x <= 5.0
    handle = CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x), [capacity]),
        variables={"x": x},
        constraints={"capacity": capacity},
    )

    structured = handle.scenario_representation(extract_structure=True)
    assert isinstance(structured, LinearMatrixScenarioRepresentation)

    results = Analyzer(structured).run_scenarios(
        {"base": ScenarioCase(), "tighter": ScenarioCase((ChangeRHS("capacity", delta=-2.0),))}
    )
    assert results["objective_value"].tolist() == pytest.approx([5.0, 3.0])
