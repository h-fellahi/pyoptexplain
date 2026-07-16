"""LP analysis workflow: build an LP, then ask the Analyzer for the values.

For the chairs/tables LP we expect a specific optimum, duals, binding set,
capabilities and classical-sensitivity tables; experiments report the expected
objective changes with experiment provenance. Multi-row blocks aggregate their
dual when the components agree, while a block spanning both inequality and
equality rows reports conservatively. The transformation *mechanism* itself is
covered by the representation unit tests.
"""

import numpy as np
import pytest

from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    ConstraintBlock,
    LinearConstraintBlockInput,
    LinearMatrixProblemHandle,
    LinearMatrixRepresentation,
    RelaxConstraint,
    RepresentationCertificate,
    RepresentationRef,
)


def _production():
    return LinearMatrixProblemHandle(
        sense="max",
        c=[40.0, 30.0],
        A_ub=[[2.0, 1.0], [1.0, 2.0]],
        b_ub=[100.0, 80.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["chairs", "tables"],
        inequality_names=["labor", "material"],
        constraint_groups={"resources": ["labor", "material"]},
    ).linear_representation()


def test_solve_reports_the_expected_optimum():
    result = _production().solve()

    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(2200.0)
    assert result.variable_values == pytest.approx({"chairs": 40.0, "tables": 20.0})
    assert result.inequality_slacks == pytest.approx([0.0, 0.0])
    assert result.inequality_duals == pytest.approx([50.0 / 3.0, 20.0 / 3.0])


def test_lp_reports_infeasible_and_unbounded_outcomes():
    infeasible = LinearMatrixProblemHandle(
        sense="min",
        c=[1.0],
        A_ub=[[1.0], [-1.0]],  # x <= 0 and x >= 1
        b_ub=[0.0, -1.0],
        bounds=[(None, None)],
        variable_names=["x"],
        inequality_names=["upper", "lower"],
    ).linear_representation().solve()
    unbounded = LinearMatrixProblemHandle(
        sense="max", c=[1.0], bounds=[(None, None)], variable_names=["x"]
    ).linear_representation().solve()

    assert (infeasible.status, infeasible.success) == ("infeasible", False)
    assert infeasible.objective_value is None
    assert (unbounded.status, unbounded.success) == ("unbounded", False)


def test_analyzer_reports_blocks_duals_and_capabilities():
    analyzer = Analyzer(_production())
    duals = analyzer.duals().set_index("name")
    capabilities = analyzer.capabilities().set_index("capability")

    assert analyzer.summary().loc[0, "certificate_status"] == "verified"
    assert set(analyzer.binding_constraints()["name"]) == {"labor", "material"}
    assert analyzer.variables().set_index("name").loc["chairs", "value"] == pytest.approx(40.0)
    assert duals.loc["labor", "dual"] == pytest.approx(50.0 / 3.0)
    assert duals.loc["labor", "dual_source"] == "linear_matrix_dual"
    assert duals.loc["chairs_lower_bound", "dual_source"] == "linear_matrix_bound_dual"
    for capability in ["solve_lp", "lp_duals", "basis_status", "block_experiments"]:
        assert bool(capabilities.loc[capability, "effective"]) is True


def test_report_and_markdown_expose_the_analysis_sections():
    analyzer = Analyzer(_production())

    report = analyzer.report()
    markdown = analyzer.to_markdown()

    assert {"duals", "dual_details", "constraint_blocks", "representation_mappings", "capabilities"} <= set(report)
    for section in ("## Constraint blocks", "## Dual details", "## Capabilities"):
        assert section in markdown


def test_classical_sensitivity_reports_the_expected_ranges():
    analyzer = Analyzer(_production())

    # both decision variables are basic at the optimum -> zero reduced cost
    reduced = analyzer.reduced_costs().set_index("name")
    assert set(analyzer.reduced_costs()["backend"]) == {"highs"}
    assert reduced.loc["chairs", "reduced_cost"] == pytest.approx(0.0)
    assert reduced.loc["chairs", "basis_status"] == "basic"

    # the binding constraints keep this basis optimal over a known RHS range
    rhs = analyzer.rhs_ranges().set_index("name")
    assert rhs.loc["labor", "range_lower"] == pytest.approx(40.0)
    assert rhs.loc["labor", "range_upper"] == pytest.approx(160.0)
    assert rhs.loc["material", "allowable_decrease"] == pytest.approx(30.0)

    # objective coefficients can move within a known range without changing the basis
    objective = analyzer.objective_ranges().set_index("name")
    assert objective.loc["chairs", "range_lower"] == pytest.approx(15.0)
    assert objective.loc["chairs", "range_upper"] == pytest.approx(60.0)
    assert objective.loc["tables", "allowable_increase"] == pytest.approx(50.0)


def test_experiments_report_expected_outcomes_without_mutating_the_base():
    analyzer = Analyzer(_production())

    relaxed = analyzer.run_experiment(RelaxConstraint("material", delta=10.0))
    changed = analyzer.run_experiment(ChangeRHS("labor", delta=-10.0))
    ablated = analyzer.ablate_constraint("material")
    curve = analyzer.relaxation_curve("material", deltas=[0.0, 10.0])

    assert relaxed.objective_change == pytest.approx(200.0 / 3.0)
    assert changed.result.objective_value == pytest.approx(6100.0 / 3.0)
    assert ablated.result.objective_value == pytest.approx(3000.0)
    assert relaxed.representation.certificate.source == "pyoptexplain_experiment"
    assert relaxed.to_dict()["transformation_count"] == 1
    assert list(curve.to_frame()["delta"]) == [0.0, 10.0]
    assert "transformation_history" not in analyzer.representation.certificate.metadata


def test_chained_experiments_accumulate_transformation_provenance():
    changed = _production().with_changed_block_rhs("labor", delta=1.0)
    relaxed = changed.with_relaxed_block("material", delta=np.array([2.0]))

    history = relaxed.certificate.metadata["transformation_history"]
    assert relaxed.certificate.metadata["origin_certificate_source"] == "native_arrays"
    assert [item["operation"] for item in history] == ["change_rhs", "relax_block"]
    assert Analyzer(relaxed).summary().loc[0, "transformation_count"] == 2


def test_multi_row_block_withholds_its_dual_and_keeps_row_details():
    # An absolute-value inequality |x| <= 3 lowers to two rows sharing one
    # right-hand side. Only one row binds here, but the certificate does not
    # record which row carries the budget, so the block marginal is not a sound
    # scalar: the analyzer withholds it (NaN) and keeps the per-row details.
    representation = LinearMatrixProblemHandle.from_constraints(
        sense="max",
        c=[1.0],
        constraints=[
            LinearConstraintBlockInput(
                "abs_limit", [[1.0], [-1.0]], [3.0, 3.0], kind="absolute_value_inequality"
            )
        ],
        bounds=[(None, None)],
        variable_names=["x"],
    ).linear_representation()
    analyzer = Analyzer(representation)

    constraints = analyzer.constraints()
    assert constraints["name"].tolist() == ["abs_limit"]
    assert np.isnan(constraints.loc[0, "dual"])  # multi-row block -> no sound scalar
    assert len(analyzer.dual_details()) == 2  # one detail row per canonical row


def test_block_mapped_to_both_row_kinds_reports_nan_not_a_guess():
    """A user block whose components are different kinds has no honest scalar.

    The ``coupled`` block deliberately maps to one inequality row AND one equality
    row, so there is no single lhs/rhs/dual to report for the block as a whole.
    The analyzer reports NaN rather than inventing a value, and refuses to change
    the block's RHS.
    """
    coupled = ConstraintBlock(id="constraint:coupled", name="coupled", kind="mixed_linear_block")
    representation = LinearMatrixRepresentation(
        sense="max",
        c=np.array([1.0, 1.0]),
        A_ub=np.array([[1.0, 0.0]]),  # x <= 3        (inequality row 0)
        b_ub=np.array([3.0]),
        A_eq=np.array([[1.0, 1.0]]),  # x + y == 3    (equality row 0)
        b_eq=np.array([3.0]),
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["x_limit"],
        equality_names=["sum"],
        constraint_blocks=[coupled],
        certificate=RepresentationCertificate(
            representation_kind="linear_matrix",
            problem_class="lp",
            status="verified",
            source="manual_mapping",
            # one user block, two components of different kinds
            block_mappings={
                coupled.id: (
                    RepresentationRef(kind="ineq_row", identifier=0),
                    RepresentationRef(kind="eq_row", identifier=0),
                )
            },
            capabilities=("solve_lp", "lp_duals", "block_report", "block_experiments"),
        ),
    )

    row = Analyzer(representation).constraints().set_index("name").loc["coupled"]
    assert np.isnan(row["lhs"]) and np.isnan(row["rhs"]) and np.isnan(row["dual"])
    with pytest.raises(ValueError, match="exclusively to inequality rows or exclusively to equality rows"):
        representation.with_changed_block_rhs("coupled", delta=1.0)
