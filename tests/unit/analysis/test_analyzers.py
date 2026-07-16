"""The analyzer family: factory dispatch and per-subclass capability gating.

``Analyzer(representation, backend)`` returns a representation-specific subclass
so each representation only exposes the methods it can actually run. These tests
pin the dispatch, the present/absent method matrix per subclass, the shared base
behavior, backend gating, and the two distinct scenario mechanisms: structured
experiments derived by a ``MatrixAnalyzer`` versus native mutation by a
``ScenarioAnalyzer``.
"""

import numpy as np
import pytest

from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    LinearMatrixProblemHandle,
    LinearMatrixScenarioRepresentation,
    QuadraticMatrixProblemHandle,
    QuadraticMatrixScenarioRepresentation,
    RelaxConstraint,
    RelaxIntegrality,
    RemoveConstraint,
    ScenarioCase,
    SetParameter,
)
from pyoptexplain.analysis.analyzer import (
    BasicAnalyzer,
    LinearMatrixAnalyzer,
    MatrixAnalyzer,
    MatrixScenarioAnalyzer,
    QuadraticMatrixAnalyzer,
    ScenarioAnalyzer,
)
from conftest import requires_scip
from pyoptexplain.analysis.workflows.grid import GridAxis
from pyoptexplain.core.blocks import constraint_block
from pyoptexplain.core.results import SolveResult
from pyoptexplain.representations import BasicProblemRepresentation
from pyoptexplain.solvers import HiGHSBackend, OSQPBackend


# --- Representations under test ----------------------------------------------
def _lp():
    # max x  s.t.  x <= 5 (cap), 0 <= x <= 10  -> 5
    return LinearMatrixProblemHandle(
        sense="max", c=[1.0], A_ub=[[1.0]], b_ub=[5.0],
        bounds=[(0.0, 10.0)], variable_names=["x"], inequality_names=["cap"],
    ).linear_representation()


def _milp():
    return LinearMatrixProblemHandle(
        sense="max", c=[1.0], A_ub=[[1.0]], b_ub=[5.5],
        bounds=[(0.0, 10.0)], variable_names=["x"], inequality_names=["cap"],
        variable_types=["integer"],
    ).linear_representation()


def _qp():
    # min x^2 - 4x = (x-2)^2 - 4  -> -4 (continuous; solves via OSQP)
    return QuadraticMatrixProblemHandle(
        sense="min", Q=[[2.0]], c=[-4.0], bounds=[(-10.0, 10.0)], variable_names=["x"],
    ).quadratic_representation()


def _miqp():
    return QuadraticMatrixProblemHandle(
        sense="min", Q=[[2.0]], c=[-4.0], bounds=[(0.0, 10.0)], variable_names=["x"],
        variable_types=["integer"],
    ).quadratic_representation()


def _lp_scenario():
    return LinearMatrixScenarioRepresentation.from_matrix(_lp())


def _milp_scenario():
    return LinearMatrixScenarioRepresentation.from_matrix(_milp())


def _qp_scenario():
    return QuadraticMatrixScenarioRepresentation.from_matrix(_qp())


def _result(objective: float) -> SolveResult:
    return SolveResult(
        status="optimal", success=True, objective_value=objective, primal_solution=None,
        variable_values={}, constraint_activity={}, constraint_rhs={}, constraint_slack={},
        constraint_duals={}, lower_bound_duals={}, upper_bound_duals={}, solver_name="stub",
    )


def _basic(*, with_ablation: bool = False):
    block = constraint_block("cap", None, kind="generic", groups={})
    ablation = None
    if with_ablation:
        ablation = lambda name: BasicProblemRepresentation(
            solve_callback=lambda options=None: _result(10.0), constraint_blocks=[]
        )
    return BasicProblemRepresentation(
        solve_callback=lambda options=None: _result(5.0),
        ablation_callback=ablation,
        constraint_blocks=[block],
    )


class _ScenarioStub:
    """Minimal stand-in routed to ScenarioAnalyzer by representation_kind."""

    representation_kind = "stub_scenario"
    certificate = None
    constraint_blocks = ()

    def solve(self, options=None):
        return _result(0.0)


# --- Method gating matrix ----------------------------------------------------
SHARED = (
    "solve", "result", "summary", "constraints", "variables", "binding_constraints",
    "duals", "dual_details", "constraint_blocks", "constraint_groups",
    "variable_blocks", "variable_groups", "representation_mappings", "capabilities",
    "to_dict", "report", "to_markdown",
)
RUN_EXPERIMENT = ("run_experiment",)  # generic, derives a new rep -> Basic + Matrix
ABLATE = ("ablate_constraint",)  # Basic + Matrix; also Scenario (in-place mutation)
SCENARIOS = ("run_scenarios", "explore_grid")
MATRIX_ONLY = ("relaxation_curve", "perturbation_robustness")
LINEAR_ONLY = (
    "lp_relaxation", "reduced_costs", "basis_status", "rhs_ranges",
    "objective_ranges", "local_stability_diagnostics",
)
QUAD_ONLY = ("qp_relaxation", "quadratic_objective")
ALL_METHODS = (
    SHARED + RUN_EXPERIMENT + ABLATE + SCENARIOS + MATRIX_ONLY + LINEAR_ONLY + QUAD_ONLY
)

# Scenarios live only on the scenario analyzers: the analytical matrix analyzers
# derive structure but no longer run repeated-solve scenarios/grids. A structured
# matrix scenario rep routes to MatrixScenarioAnalyzer (MatrixAnalyzer + scenarios,
# without the class-specific LP/QP sensitivity surfaces).
_EXPECTED_PRESENT = {
    "basic": set(SHARED + RUN_EXPERIMENT + ABLATE),
    "linear": set(SHARED + RUN_EXPERIMENT + ABLATE + MATRIX_ONLY + LINEAR_ONLY),
    "quadratic": set(SHARED + RUN_EXPERIMENT + ABLATE + MATRIX_ONLY + QUAD_ONLY),
    "matrix_scenario": set(SHARED + RUN_EXPERIMENT + ABLATE + SCENARIOS + MATRIX_ONLY),
    "scenario": set(SHARED + SCENARIOS + ABLATE),
}


def _analyzer(kind):
    return {
        "basic": lambda: Analyzer(_basic()),
        "linear": lambda: Analyzer(_lp()),
        "quadratic": lambda: Analyzer(_qp()),
        "matrix_scenario": lambda: Analyzer(_lp_scenario()),
        "scenario": lambda: Analyzer(_ScenarioStub()),
    }[kind]()


# --- Factory dispatch --------------------------------------------------------
@pytest.mark.parametrize(
    "kind, expected_type",
    [
        ("basic", BasicAnalyzer),
        ("linear", LinearMatrixAnalyzer),
        ("quadratic", QuadraticMatrixAnalyzer),
        ("matrix_scenario", MatrixScenarioAnalyzer),
        ("scenario", ScenarioAnalyzer),
    ],
)
def test_factory_returns_the_representation_specific_subclass(kind, expected_type):
    analyzer = _analyzer(kind)
    assert type(analyzer) is expected_type
    assert isinstance(analyzer, Analyzer)


def test_matrix_analyzers_share_the_matrix_base():
    assert isinstance(Analyzer(_lp()), MatrixAnalyzer)
    assert isinstance(Analyzer(_qp()), MatrixAnalyzer)
    assert not isinstance(Analyzer(_basic()), MatrixAnalyzer)


def test_constructing_a_subclass_directly_matches_the_factory():
    assert type(LinearMatrixAnalyzer(_lp())) is type(Analyzer(_lp()))


def test_analyzer_rejects_a_handle():
    with pytest.raises(TypeError, match="Choose an explicit representation"):
        Analyzer(LinearMatrixProblemHandle(sense="max", c=[1.0], bounds=[(0.0, 1.0)], variable_names=["x"]))


# --- Capability gating by method presence ------------------------------------
@pytest.mark.parametrize("kind", ["basic", "linear", "quadratic", "matrix_scenario", "scenario"])
def test_method_presence_matches_the_capability_matrix(kind):
    analyzer = _analyzer(kind)
    present = _EXPECTED_PRESENT[kind]
    for method in ALL_METHODS:
        if method in present:
            assert hasattr(analyzer, method), f"{kind} should expose {method}"
        else:
            assert not hasattr(analyzer, method), f"{kind} should not expose {method}"


# --- Shared base behavior ----------------------------------------------------
@pytest.mark.parametrize("kind", ["basic", "linear", "quadratic"])
def test_shared_solve_and_report_surface_work_on_every_analyzer(kind):
    analyzer = _analyzer(kind)
    assert analyzer.solve().success is True
    assert analyzer.result.objective_value is not None
    assert not analyzer.summary().empty
    assert "capabilities" in analyzer.to_dict()
    assert isinstance(analyzer.to_markdown(), str)


# --- Backend gating ----------------------------------------------------------
def test_matrix_analyzer_resolves_a_default_backend_and_accepts_an_explicit_one():
    assert Analyzer(_lp()).backend.name == "highs"
    assert Analyzer(_lp(), backend=HiGHSBackend()).backend.name == "highs"


@pytest.mark.parametrize("representation", [_basic(), _ScenarioStub()])
def test_basic_and_scenario_reject_a_backend_at_construction(representation):
    with pytest.raises(ValueError, match="only supported for matrix representations"):
        Analyzer(representation, backend=OSQPBackend())


# --- BasicAnalyzer behavior --------------------------------------------------
def test_basic_analyzer_ablates_a_constraint_block():
    analyzer = Analyzer(_basic(with_ablation=True))
    assert analyzer.solve().objective_value == pytest.approx(5.0)
    ablated = analyzer.ablate_constraint("cap")
    assert ablated.result.objective_value == pytest.approx(10.0)


# --- LinearMatrixAnalyzer behavior -------------------------------------------
def test_linear_analyzer_lp_relaxation_and_classical_sensitivity():
    milp = Analyzer(_milp())
    relaxed = milp.lp_relaxation()
    assert isinstance(relaxed, LinearMatrixAnalyzer)
    assert relaxed.representation.certificate.problem_class == "lp"
    assert relaxed.solve().objective_value == pytest.approx(5.5)

    lp = Analyzer(_lp())
    assert not lp.reduced_costs().empty
    assert set(lp.rhs_ranges()["backend"]) == {"highs"}


def test_linear_analyzer_relaxation_curve_and_perturbation_robustness():
    analyzer = Analyzer(_lp())
    curve = analyzer.relaxation_curve("cap", [0.0, 3.0])
    assert [r.result.objective_value for r in curve.results] == pytest.approx([5.0, 8.0])
    robustness = analyzer.perturbation_robustness()
    assert robustness.base_result.objective_value == pytest.approx(5.0)
    assert not robustness.summary().empty


def test_lp_relaxation_requires_a_milp():
    with pytest.raises(ValueError, match="requires a MILP"):
        Analyzer(_lp()).lp_relaxation()


# --- QuadraticMatrixAnalyzer behavior ----------------------------------------
def test_quadratic_analyzer_reports_the_quadratic_objective():
    # Q[0,0]=2 encodes 0.5 x^T Q x = x^2, so the effective objective coefficient is 1.
    assert list(Analyzer(_qp()).quadratic_objective()["effective_coefficient"]) == [1.0]


@requires_scip
def test_quadratic_analyzer_qp_relaxation():
    # Constructing an MIQP analyzer eagerly resolves the default MIQP backend (SCIP).
    relaxed = Analyzer(_miqp()).qp_relaxation()
    assert isinstance(relaxed, QuadraticMatrixAnalyzer)
    assert relaxed.representation.certificate.problem_class == "qp"


# --- Matrix scenarios: structured experiments derive new representations ------
def test_matrix_analyzer_runs_structured_experiment_scenarios():
    analyzer = Analyzer(_lp_scenario())
    results = analyzer.run_scenarios(
        {
            "base": ScenarioCase(),  # x <= 5 -> 5
            "relax": ScenarioCase((RelaxConstraint("cap", 3.0),)),  # x <= 8 -> 8
            "change_rhs": ScenarioCase((ChangeRHS("cap", 3.0),)),  # x <= 8 -> 8
            "remove": ScenarioCase((RemoveConstraint("cap"),)),  # x <= 10 (bound) -> 10
        }
    )
    assert results["objective_value"].tolist() == pytest.approx([5.0, 8.0, 8.0, 10.0])
    # The matrix path derives certified representations and batch-solves them; it
    # never reuses a live native model (contrast with the ScenarioAnalyzer path).
    assert "native_reuse" not in results["execution_mode"].tolist()
    assert set(results["execution_mode"]) <= {"reusable_session", "independent_fallback", "independent"}


def test_matrix_analyzer_scenarios_support_integrality_relaxation():
    results = Analyzer(_milp_scenario()).run_scenarios(
        {"int": ScenarioCase(), "relaxed": ScenarioCase((RelaxIntegrality(),))}
    )
    assert results["objective_value"].tolist() == pytest.approx([5.0, 5.5])


def test_matrix_analyzer_grid_over_a_structured_axis():
    grid = Analyzer(_lp_scenario()).explore_grid([GridAxis.relaxation("cap", [0.0, 3.0])])
    assert grid.dataset["objective_value"].values.tolist() == pytest.approx([5.0, 8.0])


def test_matrix_scenarios_reject_native_only_changes():
    with pytest.raises(ValueError, match="Matrix scenario .* does not support"):
        Analyzer(_lp_scenario()).run_scenarios({"bad": ScenarioCase((SetParameter("p", 1.0),))})


# --- Derivation closure: with_* keeps the structured scenario surface ----------
def _two_var_qp_scenario():
    # min x^2 - 4x + y  s.t.  x + y <= 5 (cap): quadratic only in x, so removing
    # x lowers the derived rep from quadratic to linear.
    rep = QuadraticMatrixProblemHandle(
        sense="min", Q=[[2.0, 0.0], [0.0, 0.0]], c=[-4.0, 1.0],
        A_ub=[[1.0, 1.0]], b_ub=[5.0], bounds=[(-10.0, 10.0), (0.0, 10.0)],
        variable_names=["x", "y"], inequality_names=["cap"],
    ).quadratic_representation()
    return QuadraticMatrixScenarioRepresentation.from_matrix(rep)


_CLOSURE_CASES = {
    # replace-based derivations keep type(self) but historically dropped the
    # scenario maps, which are built only in from_matrix.
    "linear_changed_block_rhs": (
        _lp_scenario, lambda r: r.with_changed_block_rhs("cap", delta=1.0),
        LinearMatrixScenarioRepresentation),
    "linear_relaxed_block": (
        _lp_scenario, lambda r: r.with_relaxed_block("cap", delta=1.0),
        LinearMatrixScenarioRepresentation),
    "linear_objective_coefficient": (
        _lp_scenario, lambda r: r.with_objective_coefficient("x", delta=1.0),
        LinearMatrixScenarioRepresentation),
    "linear_variable_bounds": (
        _lp_scenario, lambda r: r.with_variable_bounds("x", lower=0.0, upper=8.0),
        LinearMatrixScenarioRepresentation),
    "linear_changed_variable_bounds": (
        _lp_scenario, lambda r: r.with_changed_variable_bounds("x", upper_delta=1.0),
        LinearMatrixScenarioRepresentation),
    "milp_relaxed_integrality": (
        _milp_scenario, lambda r: r.with_relaxed_integrality(),
        LinearMatrixScenarioRepresentation),
    # explicit-construction derivations historically downgraded to the plain
    # matrix class, losing the scenario surface entirely.
    "linear_removed_block": (
        _lp_scenario, lambda r: r.with_removed_block("cap"),
        LinearMatrixScenarioRepresentation),
    "quadratic_changed_block_rhs": (
        _two_var_qp_scenario, lambda r: r.with_changed_block_rhs("cap", delta=1.0),
        QuadraticMatrixScenarioRepresentation),
    "quadratic_removed_block": (
        _two_var_qp_scenario, lambda r: r.with_removed_block("cap"),
        QuadraticMatrixScenarioRepresentation),
    "quadratic_to_quadratic_removed_variable": (
        _two_var_qp_scenario, lambda r: r.with_removed_variable("y", value=1.0),
        QuadraticMatrixScenarioRepresentation),
    "quadratic_to_linear_removed_variable": (
        _two_var_qp_scenario, lambda r: r.with_removed_variable("x", value=1.0),
        LinearMatrixScenarioRepresentation),
    # exercises the linear-surrogate round trip (_linear_surrogate/_from_linear).
    "miqp_relaxed_integrality": (
        lambda: QuadraticMatrixScenarioRepresentation.from_matrix(_miqp()),
        lambda r: r.with_relaxed_integrality(),
        QuadraticMatrixScenarioRepresentation),
}


@pytest.mark.parametrize("case", list(_CLOSURE_CASES), ids=list(_CLOSURE_CASES))
def test_scenario_derivation_keeps_the_structured_surface(case):
    fixture, derive, expected_type = _CLOSURE_CASES[case]
    derived = derive(fixture())

    # The derived representation stays a structured scenario rep of the right
    # kind (a Q->L derivation lands on the linear scenario sibling, not the
    # plain matrix class).
    assert type(derived) is expected_type

    # The scenario maps survive the derivation, rebuilt lazily rather than
    # dropped. Both accesses would raise AttributeError before the fix.
    assert derived._variable_positions == {
        str(name): index for index, name in enumerate(derived.variable_names)
    }
    assert isinstance(derived._rhs_rows, dict)

    # And they are functionally intact: a right-hand-side change on a surviving
    # block is still lean-eligible (routed through the scenario maps).
    surviving_blocks = {block.name for block in derived.constraint_blocks}
    if "cap" in surviving_blocks:
        assert derived.can_lean([ChangeRHS("cap", 1.0)])


# --- ScenarioAnalyzer: native mutation (contrast with the matrix path) --------
def _cvxpy_scenario():
    cp = pytest.importorskip("cvxpy")
    from pyoptexplain.handles.cvxpy import CvxpyProblemHandle

    x = cp.Variable(name="x")
    budget = cp.Parameter(nonneg=True, name="budget", value=10.0)
    constr = cp.exp(x) <= budget
    return CvxpyProblemHandle(
        cp.Problem(cp.Maximize(x), [constr]),
        variables={"x": x},
        constraints={"budget_constr": constr},
        parameters={"budget": budget},
        solver="CLARABEL",
    ).scenario_representation()


def test_scenario_analyzer_runs_native_scenarios_and_restores_state():
    representation = _cvxpy_scenario()
    analyzer = Analyzer(representation)
    assert isinstance(analyzer, ScenarioAnalyzer)

    results = analyzer.run_scenarios(
        {
            "base": ScenarioCase(),  # exp(x) <= 10 -> ln 10 ~ 2.3026
            "tighter": ScenarioCase((SetParameter("budget", 7.389056),)),  # e^2 -> 2
        }
    )
    assert results["objective_value"].tolist() == pytest.approx([2.302585, 2.0], abs=1e-3)
    assert set(results["execution_mode"]) == {"native_reuse"}  # live model, not derived
    assert representation.parameters["budget"].value == pytest.approx(10.0)  # restored


def test_scenario_analyzer_grid_uses_native_mutation():
    representation = _cvxpy_scenario()
    grid = Analyzer(representation).explore_grid(
        [GridAxis.parameter("budget", [10.0, 7.389056])]
    )
    assert np.allclose(grid.dataset["objective_value"].values, [2.302585, 2.0], atol=1e-3)


def test_scenario_analyzer_rejects_structured_matrix_changes():
    # The native cvxpy path supports parameter changes only, not matrix experiments.
    with pytest.raises(ValueError, match="does not support change type"):
        Analyzer(_cvxpy_scenario()).run_scenarios(
            {"bad": ScenarioCase((RelaxConstraint("budget_constr", 1.0),))}
        )


def test_scenario_ablation_rebuilds_the_problem_when_it_cannot_mutate_in_place():
    # A cvxpy constraint exposes no DPP-safe RHS parameter, so RemoveConstraint
    # routes to the rebuild fallback (rebuild the problem without the block and
    # solve) instead of raising. Removing the only constraint leaves max x
    # unbounded, matching a physical ablation of the block. Rebuilding to a
    # trivial LP under the fixture's conic solver warns that an LP solver is
    # faster -- expected here, not a regression.
    analyzer = Analyzer(_cvxpy_scenario())
    assert hasattr(analyzer, "ablate_constraint")
    with pytest.warns(UserWarning, match="dedicated LP solver"):
        ablated = analyzer.ablate_constraint("budget_constr")
    assert ablated.result.success is False
    assert ablated.result.status == "unbounded"
