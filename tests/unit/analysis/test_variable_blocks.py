"""Unit tests for variable blocks and groups on representations.

The variable-block vocabulary itself (factory, id convention, lookup) is tested
in ``core/test_blocks``. Here we check that variable blocks and groups thread
from the handles into the matrix representations (one block per column,
validated), survive transformations, and surface through the analyzer reports.
"""

import pytest

from pyoptexplain import Analyzer, LinearMatrixProblemHandle, QuadraticMatrixProblemHandle
from pyoptexplain.core.blocks import variable_block


def _linear_handle(*, variable_groups=None):
    return LinearMatrixProblemHandle(
        sense="max",
        c=[40.0, 30.0],
        A_ub=[[2.0, 1.0], [1.0, 2.0]],
        b_ub=[100.0, 80.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["chairs", "tables"],
        inequality_names=["labor", "material"],
        variable_groups=variable_groups,
    )


def test_default_variable_blocks_are_one_per_column():
    blocks = _linear_handle().linear_representation().variable_blocks
    assert [block.name for block in blocks] == ["chairs", "tables"]
    assert [block.id for block in blocks] == ["variable:chairs", "variable:tables"]
    assert all(block.group is None for block in blocks)


def test_variable_groups_thread_into_blocks():
    representation = _linear_handle(
        variable_groups={"furniture": ["chairs", "tables"]}
    ).linear_representation()

    assert representation.variable_groups == {"furniture": ["chairs", "tables"]}
    assert {block.name: block.group for block in representation.variable_blocks} == {
        "chairs": "furniture",
        "tables": "furniture",
    }


def test_variable_groups_reject_unknown_names_and_double_membership():
    with pytest.raises(ValueError, match="variable groups reference unknown names"):
        _linear_handle(variable_groups={"g": ["chairs", "ghost"]}).linear_representation()
    with pytest.raises(ValueError, match="belongs to both group"):
        _linear_handle(variable_groups={"a": ["chairs"], "b": ["chairs"]}).linear_representation()


def test_explicit_variable_blocks_must_match_columns_in_order():
    base = _linear_handle().linear_representation()
    with pytest.raises(ValueError, match="one per variable, in column order"):
        type(base)(
            sense=base.sense,
            c=base.c,
            A_ub=base.A_ub,
            b_ub=base.b_ub,
            bounds=base.bounds,
            variable_names=base.variable_names,
            inequality_names=base.inequality_names,
            equality_names=base.equality_names,
            constraint_blocks=base.constraint_blocks,
            certificate=base.certificate,
            variable_blocks=[variable_block("tables", groups={})],
        )


def test_transformations_preserve_variable_blocks_and_groups():
    representation = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0],
        variable_types=["integer", "continuous"],
        A_ub=[[1.0, 1.0]],
        b_ub=[5.0],
        bounds=[(0.0, 4.0), (0.0, None)],
        variable_names=["k", "x"],
        inequality_names=["cap"],
        variable_groups={"all": ["k", "x"]},
    ).linear_representation()

    assert representation.with_relaxed_integrality().variable_groups == {"all": ["k", "x"]}
    assert [block.name for block in representation.with_removed_block("cap").variable_blocks] == ["k", "x"]


def test_analyzer_reports_variable_blocks_and_groups():
    analyzer = Analyzer(
        _linear_handle(variable_groups={"furniture": ["chairs", "tables"]}).linear_representation()
    )

    blocks = analyzer.variable_blocks()
    assert list(blocks.columns) == ["block_id", "name", "block_kind", "group"]
    assert blocks["name"].tolist() == ["chairs", "tables"]

    groups = analyzer.variable_groups()
    assert groups.loc[0, "group"] == "furniture"
    assert groups.loc[0, "members"] == ["chairs", "tables"]
    assert int(groups.loc[0, "size"]) == 2


def test_quadratic_representation_carries_variable_groups():
    representation = QuadraticMatrixProblemHandle(
        sense="min",
        Q=[[2.0, 0.0], [0.0, 2.0]],
        c=[0.0, 0.0],
        A_ub=[[-1.0, -1.0]],
        b_ub=[-1.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["demand"],
        variable_groups={"all": ["x", "y"]},
    ).quadratic_representation()

    assert representation.variable_groups == {"all": ["x", "y"]}
