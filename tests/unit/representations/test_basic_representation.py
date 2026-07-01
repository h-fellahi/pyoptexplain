"""Unit tests for ``BasicProblemRepresentation``.

The basic representation is the unknown-structure observation surface: it solves
and reports whatever the native path exposes, makes no LP/QP/conic claim, and —
because grouping and ablation are structure-independent — supports constraint
grouping and block/group ablation at parity with the matrix representations.

These tests cover the representation *mechanism* (``with_removed_block`` /
``with_removed_constraint_group``). The user-facing experiment *semantics*
(certificate conservation, base-representation immutability, solve correctness)
are covered in ``tests/unit/analysis/test_experiments.py``.
"""

import pytest

from pyoptexplain.analysis.analyzer import Analyzer
from pyoptexplain.core import ConstraintBlock, SolveResult
from pyoptexplain.representations import BasicProblemRepresentation


def basic_result():
    """A single-constraint optimal observation used by the report assertions."""
    return SolveResult(
        status="optimal",
        success=True,
        objective_value=12.0,
        primal_solution=None,
        variable_values={"x": 2.0, "y": 5.0},
        constraint_activity={"capacity": 7.0},
        constraint_rhs={"capacity": 7.0},
        constraint_slack={"capacity": 0.0},
        constraint_duals={"capacity": 1.5},
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name="custom-solver",
        message="solved by custom object",
    )


def _chainable_rep(active, groups=None):
    """A synthetic basic rep whose ablation composes over the reduced model.

    ``active`` is an ordered tuple of constraint names; each ablation returns a
    rep over the *remaining* names with its own ablation callback. This mirrors
    how the native handles re-install an ablation callback over the already
    reduced model, which is what lets grouped ablation stack member by member.
    The objective is simply the number of live constraints, so a removal is
    observable.
    """
    groups = {str(g): [str(n) for n in members] for g, members in (groups or {}).items()}
    active = tuple(active)

    def solve(options=None):
        return SolveResult(
            status="optimal",
            success=True,
            objective_value=float(len(active)),
            primal_solution=None,
            variable_values={},
            constraint_activity={name: 1.0 for name in active},
            constraint_rhs={name: 1.0 for name in active},
            constraint_slack={name: 0.0 for name in active},
            constraint_duals={name: 1.0 for name in active},
            lower_bound_duals={},
            upper_bound_duals={},
            solver_name="synthetic",
        )

    def ablate(name):
        remaining = tuple(n for n in active if n != name)
        remaining_groups = {
            group: [m for m in members if m != name]
            for group, members in groups.items()
        }
        return _chainable_rep(remaining, remaining_groups)

    blocks = [
        ConstraintBlock(
            id=f"constraint:{name}",
            name=name,
            kind="native_constraint",
            group=next((g for g, members in groups.items() if name in members), None),
        )
        for name in active
    ]
    return BasicProblemRepresentation(
        solve_callback=solve,
        ablation_callback=ablate,
        constraint_blocks=blocks,
        constraint_groups=groups,
    )


# --- Identity and certificate -----------------------------------------------

def test_basic_representation_creates_unknown_certificate():
    block = ConstraintBlock(id="constraint:capacity", name="capacity", kind="native_constraint")
    representation = BasicProblemRepresentation(
        solve_callback=basic_result,
        constraint_blocks=[block],
    )

    assert representation.representation_kind == "basic_representation"
    assert representation.certificate.status == "unknown"
    assert representation.certificate.problem_class == "unknown"
    assert representation.certificate.block_mappings == {}
    assert representation.certificate.allows("solve") is True
    assert representation.certificate.allows("solve_lp") is False


def test_basic_representation_wrapping_object_has_unknown_certificate():
    class NativeModel:
        def solve(self):
            return basic_result()

    native_model = NativeModel()
    representation = BasicProblemRepresentation.from_object(native_model)

    assert not hasattr(native_model, "certificate")
    assert representation.solve().objective_value == pytest.approx(12.0)
    assert representation.certificate.status == "unknown"


# --- Basic observations report (the canonical assertion set) ----------------

def test_analyzer_reports_basic_problem_observations_without_mappings():
    block = ConstraintBlock(id="constraint:capacity", name="capacity", kind="native_constraint")
    analyzer = Analyzer(
        BasicProblemRepresentation(solve_callback=basic_result, constraint_blocks=[block])
    )

    summary = analyzer.summary()
    constraints = analyzer.constraints()
    variables = analyzer.variables()
    mappings = analyzer.representation_mappings()
    capabilities = analyzer.capabilities().set_index("capability")
    report = analyzer.report()

    assert summary.loc[0, "representation_kind"] == "basic_representation"
    assert summary.loc[0, "certificate_status"] == "unknown"
    assert summary.loc[0, "objective_value"] == pytest.approx(12.0)
    assert constraints["name"].tolist() == ["capacity"]
    assert bool(constraints.loc[0, "binding"]) is True
    assert constraints.loc[0, "dual"] == pytest.approx(1.5)
    assert set(variables["name"]) == {"x", "y"}
    assert variables["at_lower_bound"].isna().all()
    assert variables["at_upper_bound"].isna().all()
    assert mappings.empty
    assert bool(capabilities.loc["solve", "effective"]) is True
    assert bool(capabilities.loc["solve_lp", "effective"]) is False
    assert bool(capabilities.loc["lp_duals", "effective"]) is False
    assert report["constraint_blocks"][0]["block_id"] == "constraint:capacity"
    assert report["representation_mappings"] == []
    assert "capabilities" in report


def test_binding_classification_tolerates_tiny_nonzero_slack():
    block = ConstraintBlock(id="constraint:capacity", name="capacity", kind="native_constraint")
    result = SolveResult(
        status="optimal",
        success=True,
        objective_value=0.0,
        primal_solution=None,
        variable_values={},
        constraint_activity={"capacity": 1500.0 - 1e-6},
        constraint_rhs={"capacity": 1500.0},
        constraint_slack={"capacity": 1e-6},
        constraint_duals={"capacity": 0.2},
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name="custom-solver",
    )

    row = Analyzer(
        BasicProblemRepresentation(solve_callback=lambda: result, constraint_blocks=[block])
    ).constraints().iloc[0]

    assert bool(row["binding"]) is True


# --- Grouping and ablation mechanism ----------------------------------------

def test_basic_representation_normalizes_constraint_groups():
    representation = _chainable_rep(("c1", "c2"), groups={"caps": ["c1", "c2"]})
    assert representation.constraint_groups == {"caps": ["c1", "c2"]}
    assert {block.name: block.group for block in representation.constraint_blocks} == {
        "c1": "caps",
        "c2": "caps",
    }


def test_with_removed_block_drops_one_constraint_without_mutating_base():
    base = _chainable_rep(("c1", "c2"))
    derived = base.with_removed_block("c1")

    assert [block.name for block in derived.constraint_blocks] == ["c2"]
    assert derived.solve().objective_value == pytest.approx(1.0)
    # the base representation is untouched
    assert [block.name for block in base.constraint_blocks] == ["c1", "c2"]
    assert base.solve().objective_value == pytest.approx(2.0)


def test_with_removed_block_requires_an_ablation_callback():
    representation = BasicProblemRepresentation(solve_callback=basic_result)
    with pytest.raises(ValueError, match="does not support block ablation"):
        representation.with_removed_block("capacity")


def test_with_removed_constraint_group_removes_every_member():
    base = _chainable_rep(("c1", "c2", "c3"), groups={"caps": ["c1", "c2"]})
    derived = base.with_removed_constraint_group("caps")

    assert [block.name for block in derived.constraint_blocks] == ["c3"]
    # both members gone -> objective dropped by two; base stays at three
    assert derived.solve().objective_value == pytest.approx(1.0)
    assert base.solve().objective_value == pytest.approx(3.0)


def test_with_removed_constraint_group_rejects_unknown_group():
    representation = _chainable_rep(("c1",), groups={"caps": ["c1"]})
    with pytest.raises(KeyError, match="Unknown constraint group"):
        representation.with_removed_constraint_group("missing")


def test_analyzer_reports_constraint_groups():
    analyzer = Analyzer(_chainable_rep(("c1", "c2"), groups={"caps": ["c1", "c2"]}))

    groups = analyzer.constraint_groups()
    assert groups.loc[0, "group"] == "caps"
    assert groups.loc[0, "members"] == ["c1", "c2"]
    assert int(groups.loc[0, "size"]) == 2
