"""Unit tests for typed experiment semantics via ``Analyzer.run_experiment``.

Each experiment derives a new representation and compares its solve with the
base. We check the user-facing semantics: the change is applied correctly, the
derived certificate records the experiment provenance, structure is conserved
(or intentionally changed, as with integrality relaxation), the base
representation is not mutated, and the derived solve is correct. The underlying
``with_*`` mechanism is tested in the representation files.
"""

import pytest

from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    LinearConstraintBlockInput,
    LinearMatrixProblemHandle,
    RelaxConstraint,
    RelaxIntegrality,
    RemoveConstraint,
    RemoveConstraintGroup,
    RemoveVariable,
    RemoveVariableGroup,
)


def _chairs_tables(*, with_groups=False):
    kwargs = dict(
        sense="max",
        c=[40.0, 30.0],
        A_ub=[[2.0, 1.0], [1.0, 2.0]],
        b_ub=[100.0, 80.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["chairs", "tables"],
        inequality_names=["labor", "material"],
    )
    if with_groups:
        kwargs["constraint_groups"] = {"caps": ["labor", "material"]}
    return LinearMatrixProblemHandle(**kwargs).linear_representation()


def test_remove_constraint_drops_the_block_conserves_structure_and_base():
    base = _chairs_tables()
    analyzer = Analyzer(base)
    result = analyzer.run_experiment(RemoveConstraint("labor"))

    # the labor block is gone and the optimum moves (labor was binding)
    assert "labor" not in {block.name for block in result.representation.constraint_blocks}
    assert analyzer.solve().objective_value == pytest.approx(2200.0)
    assert result.result.objective_value == pytest.approx(3200.0)
    # provenance recorded, problem class conserved
    assert result.representation.certificate.source == "pyoptexplain_experiment"
    assert result.representation.certificate.problem_class == "lp"
    # the base representation is untouched
    assert base.n_inequality_constraints == 2


def test_relax_constraint_loosens_the_rhs_without_touching_the_base():
    base = _chairs_tables()
    result = Analyzer(base).run_experiment(RelaxConstraint("material", delta=20.0))

    assert result.representation.b_ub.tolist() == pytest.approx([100.0, 100.0])
    assert result.representation.certificate.source == "pyoptexplain_experiment"
    assert base.b_ub.tolist() == pytest.approx([100.0, 80.0])


def test_relax_equality_constraint_replaces_it_with_two_bands():
    base = LinearMatrixProblemHandle.from_constraints(
        sense="min",
        c=[1.0, 0.0],
        constraints=[LinearConstraintBlockInput("balance", [1.0, -1.0], 0.0, sense="==")],
        bounds=[(None, None), (None, None)],
        variable_names=["x", "y"],
    ).linear_representation()

    relaxed = Analyzer(base).run_experiment(RelaxConstraint("balance", delta=0.5)).representation

    # the equality x - y == 0 becomes the band |x - y| <= 0.5 (two inequality rows)
    assert relaxed.A_eq is None
    assert relaxed.n_inequality_constraints == 2
    assert relaxed.b_ub.tolist() == pytest.approx([0.5, 0.5])
    assert relaxed.certificate.source == "pyoptexplain_experiment"
    # the base representation still has its equality row
    assert base.A_eq is not None and base.n_equality_constraints == 1


def test_change_rhs_updates_the_constraint_without_touching_the_base():
    base = _chairs_tables()
    result = Analyzer(base).run_experiment(ChangeRHS("labor", 20.0))

    assert result.representation.b_ub.tolist() == pytest.approx([120.0, 80.0])
    assert base.b_ub.tolist() == pytest.approx([100.0, 80.0])


def test_relax_integrality_intentionally_changes_structure_to_lp():
    milp = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0],
        variable_types=["integer"],
        A_ub=[[1.0]],
        b_ub=[3.5],
        bounds=[(0.0, None)],
        variable_names=["k"],
        inequality_names=["cap"],
    ).linear_representation()

    result = Analyzer(milp).run_experiment(RelaxIntegrality())

    assert milp.certificate.problem_class == "milp"
    assert result.representation.certificate.problem_class == "lp"
    assert result.result.objective_value == pytest.approx(3.5)  # relaxed exceeds the integer optimum


def test_remove_constraint_group_removes_every_member():
    result = Analyzer(_chairs_tables(with_groups=True)).run_experiment(RemoveConstraintGroup("caps"))

    names = {block.name for block in result.representation.constraint_blocks}
    assert "labor" not in names and "material" not in names
    assert result.experiment.target_type == "constraint_group"


def test_remove_variable_folds_the_variable_out():
    result = Analyzer(_chairs_tables()).run_experiment(RemoveVariable("tables", value=10.0))

    assert result.result.objective_value == pytest.approx(2100.0)
    assert result.experiment.target_type == "variable_block"
    assert result.to_dict()["variable_name"] == "tables"


def test_remove_variable_group_folds_every_member_out():
    handle = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0, 1.0],
        A_ub=[[1.0, 1.0, 1.0]],
        b_ub=[10.0],
        bounds=[(0.0, None), (0.0, None), (0.0, None)],
        variable_names=["x", "y", "z"],
        inequality_names=["cap"],
        variable_groups={"pair": ["x", "y"]},
    )

    result = Analyzer(handle.linear_representation()).run_experiment(
        RemoveVariableGroup("pair", {"x": 1.0, "y": 2.0})
    )

    # max z + 3 s.t. z <= 7 -> 10
    assert result.result.objective_value == pytest.approx(10.0)
    assert result.experiment.target_type == "variable_group"
