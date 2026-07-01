"""Unit tests for the typed scenario-change vocabulary (``core/changes.py``).

Each typed change is a frozen value object that only knows how to ``describe``
itself in a JSON-friendly way; ``ScenarioCase`` bundles changes and validates
that every member implements the protocol. No solving happens here.
"""

import numpy as np
import pytest

from pyoptexplain.core.changes import (
    ChangeObjectiveCoefficient,
    ChangeVariableBounds,
    ScenarioCase,
    ScenarioChange,
    SetObjectiveCoefficient,
    SetParameter,
    SetVariableBounds,
)


def test_set_parameter_describe_is_json_friendly():
    described = SetParameter("demand", np.array([1.0, 2.0])).describe()
    assert described == {
        "operation": "set_parameter",
        "parameter_name": "demand",
        "value": [1.0, 2.0],
    }


def test_objective_and_bound_changes_describe_their_operation():
    assert SetObjectiveCoefficient("x", 3.0).describe()["operation"] == (
        "set_objective_coefficient"
    )
    assert ChangeObjectiveCoefficient("x", 1.0).describe()["operation"] == (
        "change_objective_coefficient"
    )
    assert SetVariableBounds("x", 0.0, 5.0).describe()["operation"] == (
        "set_variable_bounds"
    )
    assert ChangeVariableBounds("x", lower_delta=1.0, upper_delta=-2.0).describe() == {
        "operation": "change_variable_bounds",
        "variable_name": "x",
        "lower_delta": 1.0,
        "upper_delta": -2.0,
    }


def test_typed_changes_satisfy_the_scenario_change_protocol():
    assert isinstance(SetParameter("x", 1.0), ScenarioChange)


def test_scenario_case_collects_descriptions_in_order():
    case = ScenarioCase((SetParameter("a", 1.0), ChangeObjectiveCoefficient("x", 2.0)))
    operations = [described["operation"] for described in case.descriptions()]
    assert operations == ["set_parameter", "change_objective_coefficient"]


def test_scenario_case_rejects_a_change_without_describe():
    with pytest.raises(TypeError, match="must implement ScenarioChange.describe"):
        ScenarioCase((object(),))
