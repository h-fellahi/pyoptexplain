"""Unit tests for ``LinearMatrixRepresentation``.

Two concerns: construction (normalized arrays + blocks + a validated
certificate, rejecting bad data and bad mappings) and the transformation
*mechanism* the experiments build on (``with_removed_block``,
``with_changed_block_rhs``, ``with_relaxed_block`` for inequalities and
equalities, ``with_relaxed_integrality``, ``with_removed_variable``,
``with_removed_constraint_group``, ``with_removed_variable_group``). Experiment
*semantics* via ``Analyzer.run_experiment`` live in ``analysis/test_experiments``.
"""

import numpy as np
import pytest
from scipy import sparse

from pyoptexplain import LinearMatrixProblemHandle, LinearConstraintBlockInput
from pyoptexplain.core import ConstraintBlock, RepresentationCertificate, RepresentationRef
from pyoptexplain.representations import LinearMatrixRepresentation
from pyoptexplain.solvers.highs import HiGHSBackend


def _one_row_certificate(block, *, status="verified"):
    return RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="lp",
        status=status,
        source="manual_mapping",
        block_mappings={block.id: (RepresentationRef(kind="ineq_row", identifier=0),)},
        capabilities=("solve_lp", "lp_duals", "block_report"),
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


# --- Construction and validation --------------------------------------------

def test_constructor_requires_normalized_arrays_blocks_and_certificate():
    block = ConstraintBlock(id="constraint:capacity", name="capacity", kind="linear_inequality")
    common = dict(
        sense="max",
        A_ub=np.array([[1.0]]),
        b_ub=np.array([1.0]),
        bounds=[(None, None)],
        variable_names=["x"],
        inequality_names=["capacity_row"],
        equality_names=[],
    )

    with pytest.raises(ValueError, match="c must be a normalized numpy array"):
        LinearMatrixRepresentation(c=[1.0], constraint_blocks=[block], certificate=_one_row_certificate(block), **common)
    with pytest.raises(ValueError, match="requires constraint_blocks"):
        LinearMatrixRepresentation(c=np.array([1.0]), certificate=_one_row_certificate(block), **common)
    with pytest.raises(ValueError, match="requires a certificate"):
        LinearMatrixRepresentation(c=np.array([1.0]), constraint_blocks=[block], **common)


@pytest.mark.parametrize(
    "override, match",
    [
        ({"c": np.array([[1.0]])}, "c must be one-dimensional"),
        ({"A_ub": np.array([[1.0]]), "b_ub": np.array([1.0, 2.0])}, "A_ub rows must match b_ub length"),
        ({"bounds": [(0.0, None), (0.0, None)]}, "bounds must have length 1"),
        ({"variable_names": ["x", "x"]}, "variable_names must have length 1"),
        ({"bounds": [(2.0, 1.0)]}, "lower bound greater"),
    ],
)
def test_constructor_rejects_invalid_normalized_data(override, match):
    block = ConstraintBlock(id="constraint:capacity", name="capacity", kind="linear_inequality")
    data = dict(
        sense="min",
        c=np.array([1.0]),
        A_ub=np.array([[1.0]]),
        b_ub=np.array([1.0]),
        bounds=[(0.0, None)],
        variable_names=["x"],
        inequality_names=["capacity_row"],
        equality_names=[],
        constraint_blocks=[block],
        certificate=_one_row_certificate(block),
    )
    data.update(override)
    with pytest.raises(ValueError, match=match):
        LinearMatrixRepresentation(**data)


def test_certificate_with_out_of_range_ref_is_rejected():
    block = ConstraintBlock(id="constraint:limit", name="limit", kind="linear_inequality")
    certificate = RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="lp",
        status="verified",
        source="manual_mapping",
        block_mappings={block.id: (RepresentationRef(kind="ineq_row", identifier=99),)},
        capabilities=("solve_lp", "block_report"),
    )
    with pytest.raises(ValueError, match="out of range"):
        LinearMatrixRepresentation(
            sense="max",
            c=np.array([1.0]),
            A_ub=np.array([[1.0]]),
            b_ub=np.array([1.0]),
            bounds=[(None, None)],
            variable_names=["x"],
            inequality_names=["limit_row"],
            equality_names=[],
            constraint_blocks=[block],
            certificate=certificate,
        )


def test_asserted_certificate_unlocks_solving():
    block = ConstraintBlock(id="constraint:cap", name="cap", kind="linear_inequality")
    representation = LinearMatrixRepresentation(
        sense="max",
        c=np.array([1.0]),
        A_ub=np.array([[1.0]]),
        b_ub=np.array([1.0]),
        bounds=[(0.0, None)],
        variable_names=["x"],
        inequality_names=["cap"],
        equality_names=[],
        constraint_blocks=[block],
        certificate=_one_row_certificate(block, status="asserted"),
    )

    assert HiGHSBackend().supports(representation).supported is True
    assert representation.certificate.allows("solve_lp") is True
    assert HiGHSBackend().solve(representation).objective_value == pytest.approx(1.0)


def test_multi_row_block_mapping_is_preserved():
    block = ConstraintBlock(
        id="constraint:abs_limit", name="abs_limit", kind="linear_inequality", group="risk"
    )
    certificate = RepresentationCertificate(
        representation_kind="linear_matrix",
        problem_class="lp",
        status="verified",
        source="manual_mapping",
        block_mappings={
            block.id: (
                RepresentationRef(kind="ineq_row", identifier=0),
                RepresentationRef(kind="ineq_row", identifier=1),
            )
        },
        capabilities=("solve_lp", "lp_duals", "block_report"),
    )
    representation = LinearMatrixRepresentation(
        sense="max",
        c=np.array([1.0]),
        A_ub=np.array([[1.0], [-1.0]]),
        b_ub=np.array([3.0, 3.0]),
        bounds=[(None, None)],
        variable_names=["position"],
        inequality_names=["upper_row", "lower_row"],
        equality_names=[],
        constraint_blocks=[block],
        certificate=certificate,
    )

    assert [ref.identifier for ref in representation.certificate.refs_for("constraint:abs_limit")] == [0, 1]


# --- Transformation mechanism -----------------------------------------------

def test_with_removed_block():
    derived = _chairs_tables().with_removed_block("labor")
    names = {block.name for block in derived.constraint_blocks}

    assert "labor" not in names and "material" in names
    assert derived.n_inequality_constraints == 1
    assert derived.certificate.refs_for("constraint:material")[0].identifier == 0


def test_with_changed_block_rhs_sets_and_shifts():
    base = _chairs_tables()
    assert base.with_changed_block_rhs("labor", value=120.0).b_ub.tolist() == pytest.approx([120.0, 80.0])
    assert base.with_changed_block_rhs("labor", delta=10.0).b_ub.tolist() == pytest.approx([110.0, 80.0])


def test_with_relaxed_inequality_block_loosens_its_rhs():
    relaxed = _chairs_tables().with_relaxed_block("material", delta=20.0)
    assert relaxed.b_ub.tolist() == pytest.approx([100.0, 100.0])


def test_with_relaxed_equality_block_becomes_two_inequalities():
    representation = LinearMatrixProblemHandle.from_constraints(
        sense="min",
        c=[1.0, 0.0],
        constraints=[LinearConstraintBlockInput("balance", [1.0, -1.0], 0.0, sense="==")],
        bounds=[(None, None), (None, None)],
        variable_names=["x", "y"],
    ).linear_representation()

    relaxed = representation.with_relaxed_block("balance", delta=0.5)

    assert relaxed.A_eq is None
    assert relaxed.n_inequality_constraints == 2
    assert relaxed.b_ub.tolist() == pytest.approx([0.5, 0.5])


def test_with_relaxed_integrality_drops_milp_to_lp():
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

    relaxed = milp.with_relaxed_integrality()

    assert relaxed.certificate.problem_class == "lp"
    assert relaxed.variable_types == ["continuous"]


def test_with_removed_variable_folds_into_objective_constant_and_rhs():
    derived = _chairs_tables().with_removed_variable("tables", value=10.0)

    assert derived.variable_names == ["chairs"]
    # labor: 2c + t <= 100 -> 2c <= 90 ; material: c + 2t <= 80 -> c <= 60
    assert derived.b_ub.tolist() == pytest.approx([90.0, 60.0])
    assert derived.objective_constant == pytest.approx(300.0)  # absorbs 30 * 10
    assert derived.solve().objective_value == pytest.approx(2100.0)


def test_with_removed_variable_rejects_final_variable_and_out_of_bounds():
    base = _chairs_tables()
    with pytest.raises(ValueError, match="below its lower bound"):
        base.with_removed_variable("tables", value=-5.0)

    single = LinearMatrixProblemHandle(
        sense="max", c=[1.0], A_ub=[[1.0]], b_ub=[5.0], bounds=[(0.0, None)],
        variable_names=["x"], inequality_names=["cap"],
    ).linear_representation()
    with pytest.raises(ValueError, match="final variable is not supported"):
        single.with_removed_variable("x", value=1.0)


def test_with_removed_variable_drops_bound_blocks_and_reindexes():
    representation = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[5.0],
        bounds=[(0.0, 4.0), (0.0, None)],
        variable_names=["k", "x"],
        inequality_names=["cap"],
    ).linear_representation()

    derived = representation.with_removed_variable("k", value=3.0)
    block_ids = {block.id for block in derived.constraint_blocks}

    assert "bound:k:lower" not in block_ids and "bound:k:upper" not in block_ids
    assert "bound:x:lower" in block_ids
    assert derived.certificate.refs_for("bound:x:lower")[0].metadata["variable_index"] == 0


def test_with_removed_constraint_group():
    derived = _chairs_tables(with_groups=True).with_removed_constraint_group("caps")
    names = {block.name for block in derived.constraint_blocks}

    assert "labor" not in names and "material" not in names
    assert derived.n_inequality_constraints == 0
    with pytest.raises(KeyError, match="Unknown constraint group"):
        _chairs_tables(with_groups=True).with_removed_constraint_group("missing")


def test_with_removed_variable_group_requires_every_member():
    base = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0, 1.0],
        A_ub=[[1.0, 1.0, 1.0]],
        b_ub=[10.0],
        bounds=[(0.0, None), (0.0, None), (0.0, None)],
        variable_names=["x", "y", "z"],
        inequality_names=["cap"],
        variable_groups={"pair": ["x", "y"]},
    ).linear_representation()

    with pytest.raises(ValueError, match="value for every member exactly"):
        base.with_removed_variable_group("pair", {"x": 1.0})

    derived = base.with_removed_variable_group("pair", {"x": 1.0, "y": 2.0})
    assert derived.variable_names == ["z"]
    assert derived.b_ub.tolist() == pytest.approx([7.0])  # cap: z <= 10 - 1 - 2


def _abs_block_rep():
    # 'risk' is an absolute-value limit -> one block mapped to two inequality rows
    return LinearMatrixProblemHandle.from_constraints(
        sense="max",
        c=[1.0, 0.0],
        constraints=[
            LinearConstraintBlockInput("capacity", [1.0, 1.0], 4.0),
            LinearConstraintBlockInput(
                "risk", [[1.0, -1.0], [-1.0, 1.0]], [1.0, 1.0], kind="absolute_value_inequality"
            ),
        ],
        variable_names=["x", "y"],
    ).linear_representation()


def test_with_changed_block_rhs_on_a_multi_row_block_broadcasts_and_validates():
    base = _abs_block_rep()
    assert base.with_changed_block_rhs("risk", delta=0.5).b_ub.tolist() == pytest.approx([4.0, 1.5, 1.5])
    assert base.with_changed_block_rhs("risk", delta=[0.5, 0.25]).b_ub.tolist() == pytest.approx([4.0, 1.5, 1.25])
    with pytest.raises(ValueError, match="scalar or a vector with length 2"):
        base.with_changed_block_rhs("risk", delta=[0.1, 0.2, 0.3])


def test_with_changed_block_rhs_updates_equality_rows():
    eq = LinearMatrixProblemHandle.from_constraints(
        sense="max",
        c=[1.0, 0.0],
        constraints=[LinearConstraintBlockInput("balance", [[1.0, 1.0], [1.0, -1.0]], [4.0, 1.0], sense="==")],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
    ).linear_representation()

    assert eq.with_changed_block_rhs("balance", delta=[0.5, -0.25]).b_eq.tolist() == pytest.approx([4.5, 0.75])
    with pytest.raises(ValueError, match="nonnegative"):
        eq.with_relaxed_block("balance", delta=-0.1)


def _perturbation_rep(*, sparse_matrix=False):
    matrix = [[1.0, 1.0], [1.0, 0.0]]
    return LinearMatrixProblemHandle(
        sense="max",
        c=[2.0, 1.0],
        A_ub=sparse.csr_matrix(matrix) if sparse_matrix else matrix,
        b_ub=[4.0, 2.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["total", "x_limit"],
    ).linear_representation()


def test_with_perturbed_parameter_family_defaults_support_and_custom_direction():
    rep = _perturbation_rep()
    # absolute LHS perturbation defaults to the nonzero support; a custom direction adds structure
    assert rep.with_perturbed_parameter_family("inequality_lhs", mode="absolute", delta=0.5).A_ub.tolist() == [
        [1.5, 1.5],
        [1.5, 0.0],
    ]
    assert rep.with_perturbed_parameter_family(
        "inequality_lhs", mode="absolute", delta=0.5, direction=np.ones((2, 2))
    ).A_ub.tolist() == [[1.5, 1.5], [1.5, 0.5]]
    assert rep.with_perturbed_parameter_family(
        "objective", mode="relative", delta=0.1, direction=[1.0, -1.0]
    ).c.tolist() == pytest.approx([2.2, 0.9])


def test_with_perturbed_parameter_family_preserves_sparse_storage():
    rep = _perturbation_rep(sparse_matrix=True)
    assert sparse.isspmatrix_csr(
        rep.with_perturbed_parameter_family("inequality_lhs", mode="relative", delta=0.01).A_ub
    )
    assert sparse.isspmatrix_csr(
        rep.with_perturbed_parameter_family("inequality_lhs", mode="absolute", delta=0.1).A_ub
    )
    # a custom dense direction densifies the absolute perturbation
    assert isinstance(
        rep.with_perturbed_parameter_family(
            "inequality_lhs", mode="absolute", delta=0.1, direction=np.ones((2, 2))
        ).A_ub,
        np.ndarray,
    )
