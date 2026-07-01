"""Unit tests for ``LinearMatrixProblemHandle``.

The direct matrix handle builds an LP/MILP representation from normalized arrays:
``linear_representation`` is verified; ``from_asserted_arrays`` unlocks the same
capabilities from a user claim; ``from_constraints`` names multi-row blocks and
groups; convenience constructors fill in the defaults. Validation runs when the
representation is requested.
"""

import pytest

from pyoptexplain import Analyzer
from pyoptexplain.analysis.experiments import RelaxConstraint
from pyoptexplain.core import ConstraintBlock, RepresentationRef
from pyoptexplain.handles import LinearConstraintBlockInput, LinearMatrixProblemHandle


def test_direct_lp_build():
    handle = LinearMatrixProblemHandle(
        sense="max",
        c=[40.0, 30.0],
        A_ub=[[2.0, 1.0], [1.0, 2.0]],
        b_ub=[100.0, 80.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["chairs", "tables"],
        inequality_names=["labor", "material"],
    )

    representation = handle.linear_representation()

    assert Analyzer(representation).representation is representation
    assert representation.certificate.status == "verified"
    assert representation.certificate.source == "native_arrays"
    assert handle.basic_representation().certificate.status == "unknown"
    assert handle.solve().objective_value == pytest.approx(2200.0)
    assert not hasattr(handle, "default_representation")
    assert not hasattr(handle, "to_representation")
    assert not hasattr(handle, "available_representations")
    with pytest.raises(TypeError, match="Choose an explicit representation"):
        Analyzer(handle)


def test_direct_validation_deferred_to_representation():
    handle = LinearMatrixProblemHandle(
        sense="min",
        c=[1.0, 2.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[1.0, 2.0],
    )

    with pytest.raises(ValueError, match="A_ub rows must match b_ub length"):
        handle.linear_representation()


def test_from_asserted_arrays():
    block = ConstraintBlock(
        id="constraint:l1_limit",
        name="l1_limit",
        kind="l1_norm_limit",
    )
    refs = tuple(
        RepresentationRef(kind="ineq_row", identifier=index)
        for index in range(3)
    )
    handle = LinearMatrixProblemHandle.from_asserted_arrays(
        sense="max",
        c=[1.0, 0.0],
        A_ub=[[1.0, -1.0], [-1.0, -1.0], [0.0, 1.0]],
        b_ub=[0.0, 0.0, 2.0],
        bounds=[(None, None), (0.0, None)],
        variable_names=["x", "u"],
        inequality_names=["x_minus_u", "neg_x_minus_u", "u_budget"],
        constraint_blocks=[block],
        block_mappings={block.id: refs},
    )
    analyzer = Analyzer(handle.linear_representation())

    assert analyzer.representation.certificate.status == "asserted"
    assert analyzer.representation.certificate.source == "asserted_arrays"
    assert analyzer.representation.certificate.allows("solve_lp") is True
    assert analyzer.solve().objective_value == pytest.approx(2.0)
    relaxed = analyzer.run_experiment(
        RelaxConstraint("l1_limit", delta=[0.0, 0.0, 1.0])
    )
    assert relaxed.result.objective_value == pytest.approx(3.0)
    assert relaxed.representation.certificate.status == "asserted"
    assert relaxed.representation.certificate.source == "pyoptexplain_experiment"


def test_asserted_arrays_reject_bad_mapping():
    block = ConstraintBlock(
        id="constraint:capacity",
        name="capacity",
        kind="linear_inequality",
    )
    handle = LinearMatrixProblemHandle.from_asserted_arrays(
        sense="max",
        c=[1.0],
        A_ub=[[1.0]],
        b_ub=[2.0],
        variable_names=["x"],
        inequality_names=["capacity_row"],
        constraint_blocks=[block],
        block_mappings={
            block.id: (RepresentationRef(kind="ineq_row", identifier=99),),
        },
    )

    with pytest.raises(ValueError, match="out of range"):
        handle.linear_representation()


def test_from_constraints():
    handle = LinearMatrixProblemHandle.from_constraints(
        sense="max",
        c=[2.0, 1.0],
        constraints=[
            LinearConstraintBlockInput(
                name="capacity",
                coefficients=[1.0, 1.0],
                rhs=4.0,
            ),
            LinearConstraintBlockInput(
                name="absolute_balance_limit",
                coefficients=[[1.0, -1.0], [-1.0, 1.0]],
                rhs=[1.0, 1.0],
                kind="absolute_value_inequality",
            ),
            LinearConstraintBlockInput(
                name="balance",
                coefficients=[1.0, -1.0],
                rhs=0.0,
                sense="==",
            ),
        ],
        constraint_groups={
            "resources": ["capacity"],
            "policy": ["absolute_balance_limit", "balance"],
        },
        variable_names=["x", "y"],
    )
    representation = handle.linear_representation()

    refs = representation.certificate.refs_for("constraint:absolute_balance_limit")
    assert [ref.identifier for ref in refs] == [1, 2]
    assert representation.block("capacity").group == "resources"
    assert representation.block("absolute_balance_limit").group == "policy"
    assert representation.certificate.source == "linear_constraint_inputs"


def test_constraint_groups_reject_unknown_and_overlapping():
    kwargs = dict(
        sense="max",
        c=[1.0],
        A_ub=[[1.0]],
        b_ub=[1.0],
        inequality_names=["capacity"],
    )
    with pytest.raises(ValueError, match="unknown names"):
        LinearMatrixProblemHandle(
            **kwargs,
            constraint_groups={"bad": ["missing"]},
        ).linear_representation()
    with pytest.raises(ValueError, match="belongs to both group"):
        LinearMatrixProblemHandle(
            **kwargs,
            constraint_groups={"one": ["capacity"], "two": ["capacity"]},
        ).linear_representation()


def test_variable_domain_validation_and_lp_default():
    assert LinearMatrixProblemHandle(sense="min", c=[1.0]).linear_representation().variable_types == ["continuous"]
    with pytest.raises(ValueError, match="unsupported value"):
        LinearMatrixProblemHandle(
            sense="min", c=[1.0], variable_types=["semicontinuous"]
        ).linear_representation()
    with pytest.raises(ValueError, match="length"):
        LinearMatrixProblemHandle(
            sense="min", c=[1.0], variable_types=["integer", "binary"]
        ).linear_representation()


def test_feasibility_and_standard_form():
    feasibility = LinearMatrixProblemHandle.feasibility(
        n_variables=2,
        A_ub=[[1.0, 1.0]],
        b_ub=[3.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
    ).linear_representation()
    standard_form = LinearMatrixProblemHandle.standard_form(
        c=[1.0, 2.0],
        A_eq=[[1.0, 1.0]],
        b_eq=[1.0],
        variable_names=["x", "y"],
    ).linear_representation()

    assert feasibility.c == pytest.approx([0.0, 0.0])
    assert feasibility.solve().objective_value == pytest.approx(0.0)
    assert standard_form.bounds == [(0.0, None), (0.0, None)]
    assert list(standard_form.equality_names) == ["eq0"]
