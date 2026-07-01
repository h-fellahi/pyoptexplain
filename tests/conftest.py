"""Shared pytest fixtures and optional-solver skip markers.

The ``requires_*`` markers gate tests that need an optional solver package.
They previously lived as byte-identical copies in many individual test
modules; consolidating them here removes that duplication. ``tests`` is on
``pythonpath`` (see ``pyproject.toml``) so any test module under
``tests/unit`` or ``tests/integration`` can ``from conftest import ...``.

cvxpy and pyomo tests use ``pytest.importorskip(...)`` inline instead, because
they need the imported module object, not just a skip condition.
"""

from __future__ import annotations

import importlib.util

import pytest


def _requires(module: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        importlib.util.find_spec(module) is None,
        reason=f"{module} is not installed",
    )


requires_highspy = _requires("highspy")
requires_gurobi = _requires("gurobipy")
requires_cplex = _requires("cplex")
requires_docplex = _requires("docplex")
requires_scip = _requires("pyscipopt")
requires_ortools = _requires("ortools")
