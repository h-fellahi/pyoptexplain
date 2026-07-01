"""Unit tests for ``SolveResult`` and ``UnsupportedFeature`` (``core/results.py``).

``SolveResult`` is the name-keyed normalized result shared across backends. Its
job: default to unsuccessful, summarize to a dict, and expose ordered array
views derived from the metadata name lists (returning ``None`` when names or
values are missing). ``UnsupportedFeature`` is the explicit not-available marker.
"""

import numpy as np
import pytest

from pyoptexplain.core.results import SolveResult, UnsupportedFeature


def _result(**overrides):
    base = dict(
        status="optimal",
        objective_value=1.0,
        primal_solution=None,
        variable_values={},
        constraint_activity={},
        constraint_rhs={},
        constraint_slack={},
        constraint_duals={},
        lower_bound_duals={},
        upper_bound_duals={},
        solver_name="test",
    )
    base.update(overrides)
    return SolveResult(**base)


def test_solve_result_defaults_to_unsuccessful_and_summarizes_to_dict():
    result = _result()
    assert result.success is False
    summary = result.to_dict()
    assert summary["status"] == "optimal"
    assert summary["solver_name"] == "test"
    assert {"status", "success", "objective_value", "solver_name"} <= set(summary)


def test_primal_aliases_expose_x_and_raw():
    primal = np.array([1.0, 2.0])
    result = _result(primal_solution=primal, raw_result={"foo": 1})
    assert result.x is primal
    assert result.raw == {"foo": 1}


def test_ordered_inequality_views_follow_metadata_names():
    result = _result(
        constraint_slack={"cap": 0.5, "limit": 0.0},
        constraint_duals={"cap": 1.0, "limit": 2.0},
        metadata={"inequality_names": ["cap", "limit"]},
    )
    assert result.inequality_slacks == pytest.approx([0.5, 0.0])
    assert result.inequality_duals == pytest.approx([1.0, 2.0])


def test_ordered_views_are_none_when_names_or_values_are_missing():
    assert _result().inequality_slacks is None
    partial = _result(
        constraint_slack={"cap": 0.5},
        metadata={"inequality_names": ["cap", "limit"]},
    )
    assert partial.inequality_slacks is None


def test_equality_residuals_are_activity_minus_rhs():
    result = _result(
        constraint_activity={"fix": 2.0},
        constraint_rhs={"fix": 1.5},
        metadata={"equality_names": ["fix"]},
    )
    assert result.equality_residuals == pytest.approx([0.5])


def test_unsupported_feature_is_explicitly_unsupported():
    feature = UnsupportedFeature(feature="reduced_costs", reason="QP backend")
    assert feature.supported is False
    summary = feature.to_dict()
    assert summary["feature"] == "reduced_costs"
    assert summary["supported"] is False
