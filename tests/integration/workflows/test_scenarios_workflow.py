"""Scenario workflow: run named typed scenarios and read the comparison table.

Each scenario derives from the base, solves, and reports its objective and the
change with experiment provenance and execution mode. Reusable sessions are used
where compatible; failures are surfaced as rows; invalid cases are rejected
before any solve; and only a structure-bearing representation may run scenarios.
CVXPY native scenarios live in the cvxpy language workflow.
"""

import numpy as np
import pytest

from pyoptexplain import (
    Analyzer,
    ChangeObjectiveCoefficient,
    ChangeRHS,
    ChangeVariableBounds,
    ConstraintBlock,
    LinearMatrixProblemHandle,
    LinearMatrixScenarioRepresentation,
    QuadraticMatrixProblemHandle,
    QuadraticMatrixScenarioRepresentation,
    RelaxConstraint,
    RemoveConstraint,
    RepresentationRef,
    ScaleQuadraticDiagonal,
    ScaleQuadraticObjective,
    ScenarioCase,
    SetObjectiveCoefficient,
    SetParameter,
    SetVariableBounds,
)


def _linear_handle():
    return LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0],
        A_ub=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        b_ub=[2.0, 2.0, 3.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["x_limit", "y_limit", "total_limit"],
    )


def test_scenarios_report_objectives_changes_and_execution_modes():
    representation = LinearMatrixScenarioRepresentation.from_matrix(
        _linear_handle().linear_representation()
    )
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "stress": ScenarioCase((ChangeRHS("total_limit", delta=-1.0),)),
            "relaxed": ScenarioCase((RelaxConstraint("total_limit", delta=1.0),)),
            "ablated": ScenarioCase((RemoveConstraint("total_limit"),)),
            "multi_change": ScenarioCase(
                (ChangeRHS("x_limit", delta=-1.0), RelaxConstraint("total_limit", delta=1.0))
            ),
        }
    )

    assert results["scenario"].tolist() == ["base", "stress", "relaxed", "ablated", "multi_change"]
    assert results["objective_value"].tolist() == pytest.approx([3.0, 2.0, 4.0, 4.0, 3.0])
    assert results["objective_change"].tolist() == pytest.approx([0.0, -1.0, 1.0, 1.0, 0.0])
    # Every change here edits only a bound-type vector on an inequality block, so
    # all cases take the lean path: a right-hand-side shift, an inequality
    # relaxation, an inequality removal (the rows are freed in place rather than
    # dropped), and the two combined. They share the single base certificate built
    # at extraction, so they record no transformation and keep the base source.
    assert results["transformation_count"].tolist() == [0, 0, 0, 0, 0]
    assert (results["certificate_source"] == "native_arrays").all()
    assert results.loc[4, "scenario_changes"][1]["operation"] == "relax_block"
    # Inequality removal frees rows in place, preserving every dimension, so the
    # reusable session stays compatible and is reused for all cases.
    assert results["execution_mode"].tolist() == ["reusable_session"] * 5


def test_matrix_scenarios_support_objective_and_bound_changes():
    handle = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[3.0],
        bounds=[(0.0, 2.0), (0.0, 2.0)],
        variable_names=["x", "y"],
        inequality_names=["total_limit"],
    )

    representation = LinearMatrixScenarioRepresentation.from_matrix(handle.linear_representation())
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "obj_set": ScenarioCase((SetObjectiveCoefficient("x", 2.0),)),
            "obj_change": ScenarioCase((ChangeObjectiveCoefficient("y", 1.0),)),
            "bound_set": ScenarioCase((SetVariableBounds("x", lower=0.0, upper=0.5),)),
            "bound_change": ScenarioCase((ChangeVariableBounds("y", upper_delta=-1.5),)),
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([3.0, 5.0, 5.0, 2.5, 2.5])
    assert results["objective_change"].tolist() == pytest.approx([0.0, 2.0, 2.0, -0.5, -0.5])
    # Bound changes edit only the bounds vector, so they take the lean path (no
    # transformation); objective-coefficient changes edit ``c`` and fall back to
    # the full derivation that rebuilds the certificate.
    assert results["transformation_count"].tolist() == [0, 1, 1, 0, 0]
    assert results.loc[1, "certificate_source"] == "pyoptexplain_experiment"
    assert results.loc[3, "certificate_source"] == "native_arrays"
    assert results.loc[1, "scenario_changes"][0]["operation"] == "set_objective_coefficient"
    assert results.loc[4, "scenario_changes"][0]["operation"] == "change_variable_bounds"


def test_matrix_qp_scenarios_change_objective_and_preserve_curvature():
    handle = QuadraticMatrixProblemHandle(
        sense="min",
        Q=[[2.0, 0.0], [0.0, 2.0]],
        c=[-2.0, -4.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[100.0],
        bounds=[(0.0, 5.0), (0.0, 5.0)],
        variable_names=["x", "y"],
        inequality_names=["budget"],
    )

    representation = QuadraticMatrixScenarioRepresentation.from_matrix(handle.quadratic_representation())
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "obj_change": ScenarioCase((ChangeObjectiveCoefficient("x", -2.0),)),
            "bound_set": ScenarioCase((SetVariableBounds("y", lower=0.0, upper=1.0),)),
        }
    )

    assert results["objective_value"].tolist() == pytest.approx([-5.0, -8.0, -4.0], abs=1e-2)
    assert results["representation_kind"].tolist() == ["quadratic_matrix_scenario"] * 3


def test_matrix_qp_scenarios_scale_the_quadratic_objective_and_diagonal():
    handle = QuadraticMatrixProblemHandle(
        sense="min",
        Q=[[2.0, 0.0], [0.0, 2.0]],
        c=[-2.0, -4.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[100.0],
        bounds=[(0.0, 5.0), (0.0, 5.0)],
        variable_names=["x", "y"],
        inequality_names=["budget"],
    )

    representation = QuadraticMatrixScenarioRepresentation.from_matrix(handle.quadratic_representation())
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "scale_all": ScenarioCase((ScaleQuadraticObjective(2.0),)),
            "scale_diagonal": ScenarioCase((ScaleQuadraticDiagonal(2.0),)),
        }
    )

    # Q is diagonal here, so scaling the whole matrix and only the diagonal agree.
    assert results["objective_value"].tolist() == pytest.approx([-5.0, -2.5, -2.5], abs=1e-2)
    assert results["representation_kind"].tolist() == ["quadratic_matrix_scenario"] * 3
    assert results["transformation_count"].tolist() == [0, 1, 1]
    assert results.loc[1, "scenario_changes"][0]["operation"] == "scale_quadratic_objective"
    assert results.loc[2, "scenario_changes"][0]["operation"] == "scale_quadratic_diagonal"


def _mixed_handle():
    """A program with one inequality block and one equality block."""
    return LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0],
        A_ub=[[1.0, 0.0]],
        b_ub=[2.0],
        A_eq=[[1.0, 1.0]],
        b_eq=[3.0],
        bounds=[(0.0, 2.0), (0.0, 2.0)],
        variable_names=["x", "y"],
        inequality_names=["x_limit"],
        equality_names=["balance"],
    )


def test_inequality_removal_deactivates_in_place_and_matches_ablation():
    base = _linear_handle().linear_representation()
    # Ablation truth: physically drop the row and solve the smaller program.
    ablated = base.with_removed_block("total_limit")
    ablated_objective = ablated.solve().objective_value

    representation = LinearMatrixScenarioRepresentation.from_matrix(base)
    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "deactivated": ScenarioCase((RemoveConstraint("total_limit"),)),
        }
    )

    # The deactivated case reaches the same optimum as the ablated program, but on
    # the lean path: the row is freed in place, so the dimension and the reusable
    # session are preserved and no certificate is rebuilt.
    assert results.loc[1, "objective_value"] == pytest.approx(ablated_objective)
    assert results.loc[1, "transformation_count"] == 0
    assert results.loc[1, "execution_mode"] == "reusable_session"
    # Reporting differs from ablation by design: the freed row still appears in the
    # report as inactive, with a zero dual, rather than being dropped entirely.
    assert results.loc[1, "dual:total_limit"] == pytest.approx(0.0)


def test_equality_block_changes_fall_back_to_structural_derivation():
    representation = LinearMatrixScenarioRepresentation.from_matrix(
        _mixed_handle().linear_representation()
    )

    # A right-hand-side shift edits only b_eq and stays lean on either block kind.
    assert representation.can_lean((ChangeRHS("balance", delta=1.0),)) is True
    assert representation.can_lean((ChangeRHS("x_limit", delta=1.0),)) is True
    # Loosening or removing an equality is structural (dimension-changing), so it
    # is not lean-eligible; the same operations on the inequality block are.
    assert representation.can_lean((RelaxConstraint("balance", delta=1.0),)) is False
    assert representation.can_lean((RemoveConstraint("balance"),)) is False
    assert representation.can_lean((RemoveConstraint("x_limit"),)) is True

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "eq_relaxed": ScenarioCase((RelaxConstraint("balance", delta=1.0),)),
            "eq_removed": ScenarioCase((RemoveConstraint("balance"),)),
        }
    )

    # Equality cases fall back to the full derivation that rebuilds the certificate.
    assert results.loc[1, "transformation_count"] >= 1
    assert results.loc[1, "certificate_source"] == "pyoptexplain_experiment"
    assert results.loc[2, "certificate_source"] == "pyoptexplain_experiment"
    # base x+y==3 -> 3; relaxing the balance to x+y<=4 and removing it both let the
    # bound box (x,y<=2) take over, reaching 4.
    assert results["objective_value"].tolist() == pytest.approx([3.0, 4.0, 4.0])


def test_scenario_failures_become_rows_without_an_objective_change():
    representation = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0],
        A_ub=[[1.0]],
        b_ub=[1.0],
        bounds=[(0.0, None)],
        variable_names=["x"],
        inequality_names=["capacity"],
    ).linear_representation()
    representation = LinearMatrixScenarioRepresentation.from_matrix(representation)

    results = Analyzer(representation).run_scenarios(
        {
            "base": ScenarioCase(),
            "infeasible": ScenarioCase((ChangeRHS("capacity", delta=-2.0),)),
            "unbounded": ScenarioCase((RemoveConstraint("capacity"),)),
        }
    )

    assert results["status"].tolist() == ["optimal", "infeasible", "unbounded"]
    assert bool(results.loc[1, "success"]) is False
    assert np.isnan(results.loc[1, "objective_change"])
    assert np.isnan(results.loc[2, "objective_change"])


def test_invalid_scenarios_are_rejected_before_any_solve():
    class NoSolveBackend:
        def solve(self, representation, options=None):
            raise AssertionError("validation must happen before any solve")

    representation = LinearMatrixScenarioRepresentation.from_matrix(
        _linear_handle().linear_representation()
    )
    with pytest.raises(ValueError, match="SetParameter"):
        Analyzer(representation, backend=NoSolveBackend()).run_scenarios(
            {"valid": ScenarioCase(), "invalid": ScenarioCase((SetParameter("demand", 2.0),))}
        )


def test_only_a_structure_bearing_representation_can_run_scenarios():
    handle = _linear_handle()
    linear_caps = Analyzer(handle.linear_representation()).capabilities().set_index("capability")
    basic_caps = Analyzer(handle.basic_representation()).capabilities().set_index("capability")

    assert bool(linear_caps.loc["scenario_analysis", "effective"]) is True
    assert bool(basic_caps.loc["scenario_analysis", "effective"]) is False
    # A basic representation yields a BasicAnalyzer, which does not expose
    # run_scenarios at all (capability gating by method absence).
    assert not hasattr(Analyzer(handle.basic_representation()), "run_scenarios")


def test_asserted_scenarios_keep_asserted_provenance():
    block = ConstraintBlock("constraint:limit", "limit", "linear_inequality")
    asserted = LinearMatrixProblemHandle.from_asserted_arrays(
        sense="max",
        c=[1.0],
        A_ub=[[1.0]],
        b_ub=[2.0],
        bounds=[(0.0, None)],
        variable_names=["x"],
        inequality_names=["limit_row"],
        constraint_blocks=[block],
        block_mappings={block.id: (RepresentationRef(kind="ineq_row", identifier=0),)},
    ).linear_representation()
    asserted = LinearMatrixScenarioRepresentation.from_matrix(asserted)

    results = Analyzer(asserted).run_scenarios(
        {"base": ScenarioCase(), "relaxed": ScenarioCase((RelaxConstraint("limit", delta=1.0),))}
    )

    assert results["certificate_status"].tolist() == ["asserted", "asserted"]
    assert results["objective_value"].tolist() == pytest.approx([2.0, 3.0])
