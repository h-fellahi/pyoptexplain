"""MIQP analysis workflow: solve a mixed-integer QP and analyze it.

The MIQP solves on the default SCIP backend with no incumbent duals; integrality
relaxation and ``qp_relaxation`` unlock the QP analysis the MIQP cannot offer,
and OSQP refuses it. SCIP runs independent solves (no reusable sessions). CVXPY
and Gurobi MIQP inspection live in the language workflows.
"""

import pytest

from conftest import requires_scip
from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    QuadraticMatrixProblemHandle,
    QuadraticMatrixScenarioRepresentation,
    RelaxIntegrality,
    ScenarioCase,
)
from pyoptexplain.core.solvers import UnsupportedProblemError
from pyoptexplain.solvers import OSQPBackend

# The MIQP analysis path resolves the default SCIP backend at Analyzer
# construction; skip the whole workflow when PySCIPOpt is not installed.
pytestmark = requires_scip


def _miqp():
    return QuadraticMatrixProblemHandle(
        sense="min",
        Q=[[2.0, 0.0], [0.0, 2.0]],
        c=[-3.0, -4.0],
        variable_types=["integer", "binary"],
        A_ub=[[1.0, 1.0]],
        b_ub=[3.0],
        bounds=[(0.0, None), (None, None)],
        variable_names=["production", "open"],
        inequality_names=["capacity"],
    ).quadratic_representation()


def test_solve_reports_the_integer_optimum_on_the_default_backend():
    analyzer = Analyzer(_miqp())
    result = analyzer.solve()

    assert analyzer.representation.certificate.problem_class == "miqp"
    assert analyzer.representation.variable_types == ["integer", "binary"]
    assert analyzer.representation.bounds[-1] == (0.0, 1.0)  # binary clamped to [0, 1]
    assert result.solver_name == "scip"
    assert result.objective_value == pytest.approx(-5.0)
    assert result.constraint_duals == {}


def test_miqp_capabilities_offer_relaxation_not_direct_qp_duals():
    capabilities = Analyzer(_miqp()).capabilities().set_index("capability")

    assert bool(capabilities.loc["solve_miqp", "effective"])
    assert bool(capabilities.loc["integrality_relaxation", "effective"])
    # the default SCIP backend exposes no duals, on the MIQP or its relaxation
    assert not bool(capabilities.loc["qp_duals", "effective"])


def test_integrality_relaxation_unlocks_qp_analysis():
    analyzer = Analyzer(_miqp())
    partial = analyzer.run_experiment(RelaxIntegrality(("production",)))
    full = analyzer.run_experiment(RelaxIntegrality())
    relaxed = analyzer.qp_relaxation()

    assert partial.representation.certificate.problem_class == "miqp"  # 'open' still binary
    assert partial.representation.variable_types == ["continuous", "binary"]
    assert full.representation.certificate.problem_class == "qp"
    assert full.to_frame().loc[0, "integrality_gap_absolute"] >= 0.0
    assert relaxed.representation.variable_types == ["continuous", "continuous"]
    assert not relaxed.duals().empty  # the QP relaxation has duals the MIQP does not


def test_osqp_refuses_to_solve_the_miqp():
    with pytest.raises(UnsupportedProblemError, match="does not support MIQP"):
        _miqp().solve(backend=OSQPBackend())


def test_experiments_and_scenarios_run_with_independent_solves():
    analyzer = Analyzer(QuadraticMatrixScenarioRepresentation.from_matrix(_miqp()))

    assert analyzer.ablate_constraint("capacity").result.status == "optimal"
    assert len(analyzer.relaxation_curve("capacity", [0.0, 1.0]).results) == 2

    scenarios = analyzer.run_scenarios(
        {
            "base": ScenarioCase(),
            "more_capacity": ScenarioCase((ChangeRHS("capacity", 1.0),)),
            "relaxed": ScenarioCase((RelaxIntegrality(),)),
        }
    ).set_index("scenario")

    assert set(scenarios["execution_mode"]) == {"independent"}  # SCIP has no reusable sessions
    assert scenarios.loc["relaxed", "certificate_source"] == "pyoptexplain_integrality_relaxation"
