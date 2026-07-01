"""Unit tests for ``QuadraticMatrixRepresentation`` derivation mechanism.

Construction/validation lives in the handle test; workflow behavior (scenarios,
robustness, reusable sessions) belongs to the integration suite. Here we cover
the representation's own derivation: quadratic-objective perturbation and the
guards that keep QP-only analysis honest.
"""

import numpy as np
import pytest
from scipy import sparse

from pyoptexplain import (
    Analyzer,
    LinearMatrixProblemHandle,
    QuadraticMatrixProblemHandle,
    QuadraticMatrixRepresentation,
)
from pyoptexplain.core.solvers import UnsupportedProblemError
from pyoptexplain.representations import LinearMatrixRepresentation
from pyoptexplain.solvers import HiGHSBackend


def _correlated_qp():
    return QuadraticMatrixProblemHandle(
        sense="min",
        Q=[[1.0, 0.9], [0.9, 1.0]],
        c=[-1.0, -1.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[100.0],
        bounds=[(0.0, 10.0), (0.0, 10.0)],
        variable_names=["a", "b"],
        inequality_names=["cap"],
    )


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix, dtype=float)


def test_scaling_the_whole_quadratic_objective_records_experiment_provenance():
    rep = _correlated_qp().quadratic_representation()
    scaled = rep.with_scaled_quadratic_objective(3.0)

    assert np.allclose(_dense(scaled.Q), 3.0 * np.array([[1.0, 0.9], [0.9, 1.0]]))
    assert scaled.certificate.source == "pyoptexplain_experiment"
    history = scaled.certificate.metadata["transformation_history"]
    assert history[-1]["operation"] == "scale_quadratic_objective"
    assert history[-1]["parameters"]["factor"] == pytest.approx(3.0)


def test_scaling_the_whole_quadratic_objective_rejects_nonpositive_factors():
    rep = _correlated_qp().quadratic_representation()
    with pytest.raises(ValueError, match="must be positive"):
        rep.with_scaled_quadratic_objective(0.0)
    with pytest.raises(ValueError, match="must be positive"):
        rep.with_scaled_quadratic_objective(-1.0)


def test_diagonal_scaling_preserves_off_diagonal_and_reports_psd_bound():
    rep = _correlated_qp().quadratic_representation()

    assert rep.psd_safe_diagonal_scale_lower_bound() == pytest.approx(0.9)
    surged = rep.with_scaled_quadratic_diagonal(2.0)
    assert np.allclose(_dense(surged.Q), [[2.0, 0.9], [0.9, 2.0]])
    history = surged.certificate.metadata["transformation_history"]
    assert history[-1]["operation"] == "scale_quadratic_diagonal"


def test_diagonal_scaling_below_the_safe_bound_is_rejected_with_guidance():
    rep = _correlated_qp().quadratic_representation()
    with pytest.raises(ValueError, match="lowest factor that preserves it"):
        rep.with_scaled_quadratic_diagonal(0.5)


def _direct_qp(*, sparse_q=False):
    Q = [[2.0, 0.0], [0.0, 2.0]]
    return QuadraticMatrixProblemHandle(
        sense="min",
        Q=sparse.csr_matrix(Q) if sparse_q else Q,
        c=[-2.0, -4.0],
        A_ub=[[1.0, 1.0]],
        b_ub=[2.5],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["capacity"],
        objective_constant=3.0,
    ).quadratic_representation()


def test_quadratic_objective_perturbation_validates_symmetry_and_curvature():
    representation = _direct_qp(sparse_q=True)

    relative = representation.with_perturbed_parameter_family(
        "quadratic_objective", mode="relative", delta=0.5
    )
    absolute = representation.with_perturbed_parameter_family(
        "quadratic_objective", mode="absolute", delta=0.5, direction=sparse.eye(2, format="csr")
    )

    assert sparse.isspmatrix_csr(relative.Q)
    assert relative.Q.toarray() == pytest.approx(np.asarray([[3.0, 0.0], [0.0, 3.0]]))
    assert absolute.Q.toarray() == pytest.approx(np.asarray([[2.5, 0.0], [0.0, 2.5]]))
    assert relative.certificate.source == "pyoptexplain_perturbation"
    assert relative.certificate.metadata["origin_certificate_source"] == "native_quadratic_arrays"
    with pytest.raises(ValueError, match="must be symmetric"):
        representation.with_perturbed_parameter_family(
            "quadratic_objective", mode="absolute", delta=0.5, direction=[[0.0, 1.0], [0.0, 0.0]]
        )


def test_nonquadratic_perturbations_match_the_lp_transformations():
    qp = _direct_qp()
    lp = LinearMatrixProblemHandle(
        sense=qp.sense,
        c=qp.c,
        A_ub=qp.A_ub,
        b_ub=qp.b_ub,
        bounds=qp.bounds,
        variable_names=qp.variable_names,
        inequality_names=qp.inequality_names,
    ).linear_representation()
    cases = (
        ("objective", "c", "relative", [1.0, -1.0]),
        ("inequality_rhs", "b_ub", "absolute", [-1.0]),
        ("inequality_lhs", "A_ub", "absolute", [[-1.0, 1.0]]),
    )

    for target, attribute, mode, direction in cases:
        qp_perturbed = qp.with_perturbed_parameter_family(target, mode=mode, delta=0.25, direction=direction)
        lp_perturbed = lp.with_perturbed_parameter_family(target, mode=mode, delta=0.25, direction=direction)
        assert np.asarray(getattr(qp_perturbed, attribute)) == pytest.approx(
            np.asarray(getattr(lp_perturbed, attribute))
        )


def test_qp_rejects_lp_only_analysis_and_lp_backends():
    analyzer = Analyzer(_direct_qp())

    # LP-only analysis is gated by absence: a QuadraticMatrixAnalyzer does not
    # expose classical LP sensitivity or LP relaxation at all.
    assert not hasattr(analyzer, "reduced_costs")
    assert not hasattr(analyzer, "local_stability_diagnostics")
    assert not hasattr(analyzer, "lp_relaxation")
    with pytest.raises(UnsupportedProblemError):
        _direct_qp().solve(backend=HiGHSBackend())


# --- Variable removal (problem class may change) ----------------------------

def _diagonal_qp():
    # minimize x^2 + y  s.t.  x + y >= 3 ; curvature only on x.
    return QuadraticMatrixProblemHandle(
        sense="min",
        Q=[[2.0, 0.0], [0.0, 0.0]],
        c=[0.0, 1.0],
        A_ub=[[-1.0, -1.0]],
        b_ub=[-3.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["demand"],
    ).quadratic_representation()


def test_with_removed_variable_keeps_qp_when_curvature_remains():
    derived = _diagonal_qp().with_removed_variable("y", value=1.0)

    assert isinstance(derived, QuadraticMatrixRepresentation)
    assert derived.certificate.problem_class == "qp"
    # min x^2 + 1 s.t. x >= 2 -> 5
    assert derived.solve().objective_value == pytest.approx(5.0, abs=1e-4)


def test_with_removed_variable_drops_qp_to_lp_when_curvature_vanishes():
    derived = _diagonal_qp().with_removed_variable("x", value=2.0)

    assert isinstance(derived, LinearMatrixRepresentation)
    assert derived.certificate.problem_class == "lp"
    assert derived.objective_constant == pytest.approx(4.0)
    # min y + 4 s.t. y >= 1 -> 5
    assert derived.solve().objective_value == pytest.approx(5.0, abs=1e-4)
