"""Unit tests for the user-level block vocabulary (``core/blocks.py``).

Blocks are the practitioner-facing reporting/experiment units. This module's
job: coerce its fields, build ids through the ``constraint:``/``variable:``
conventions, resolve a block's group, and look blocks up by name.
"""

import pytest

from pyoptexplain.core.blocks import (
    ConstraintBlock,
    VariableBlock,
    block_by_name,
    constraint_block,
    group_for,
    variable_block,
    variable_block_by_name,
)


def test_constraint_block_coerces_fields_and_copies_metadata():
    metadata = {"role": "capacity"}
    block = ConstraintBlock(id=1, name=2, kind="linear_inequality", metadata=metadata)

    assert (block.id, block.name, block.kind) == ("1", "2", "linear_inequality")
    assert block.group is None
    # metadata is defensively copied, not aliased to the caller's dict
    metadata["role"] = "mutated"
    assert block.metadata == {"role": "capacity"}


def test_constraint_block_factory_uses_id_convention_and_group_lookup():
    block = constraint_block(
        "labor",
        native_object=None,
        kind="linear_inequality",
        groups={"resources": ["labor", "material"]},
    )

    assert block.id == "constraint:labor"
    assert block.name == "labor"
    assert block.kind == "linear_inequality"
    assert block.group == "resources"


def test_variable_block_factory_defaults_kind_and_uses_variable_id_convention():
    block = variable_block("chairs", groups={"furniture": ["chairs"]})

    assert isinstance(block, VariableBlock)
    assert block.id == "variable:chairs"
    assert block.name == "chairs"
    assert block.kind == "decision_variable"
    assert block.group == "furniture"


def test_group_for_returns_the_owning_group_or_none():
    groups = {"a": ["x", "y"], "b": ["z"]}
    assert group_for("y", groups) == "a"
    assert group_for("z", groups) == "b"
    assert group_for("missing", groups) is None


def test_block_by_name_finds_the_unique_match():
    blocks = [
        ConstraintBlock(id="constraint:a", name="a", kind="k"),
        ConstraintBlock(id="constraint:b", name="b", kind="k"),
    ]
    assert block_by_name(blocks, "b").id == "constraint:b"


def test_block_by_name_rejects_missing_and_ambiguous_names():
    blocks = [
        ConstraintBlock(id="constraint:a", name="dup", kind="k"),
        ConstraintBlock(id="constraint:b", name="dup", kind="k"),
    ]
    with pytest.raises(KeyError, match="Unknown constraint block 'missing'"):
        block_by_name(blocks, "missing")
    with pytest.raises(KeyError, match="ambiguous"):
        block_by_name(blocks, "dup")


def test_variable_block_by_name_uses_variable_wording_on_errors():
    blocks = [variable_block("a", groups={}), variable_block("b", groups={})]
    assert variable_block_by_name(blocks, "a").id == "variable:a"
    with pytest.raises(KeyError, match="Unknown variable block 'missing'"):
        variable_block_by_name(blocks, "missing")
