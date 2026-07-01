"""The same problem, three modeling languages, one answer.

cvxpy, Pyomo and Gurobi all express ``min x+y s.t. abs(x)<=1, y>=0``. Whatever
the language, the basic representation observes the native optimum and the
verified linear representation reconstructs it with ``abs_constr`` mapped to
several rows. Per-language inspection details live in each handle's own test.
"""

import pytest

from conftest import requires_docplex, requires_gurobi, requires_ortools
from fixtures.cross_language import (
    BLOCK_NAMES,
    OPTIMUM,
    cplex_lp_handle,
    cvxpy_lp_handle,
    gurobi_lp_handle,
    ortools_lp_handle,
    pyomo_lp_handle,
)
from pyoptexplain import Analyzer

LP_HANDLES = [
    pytest.param(cvxpy_lp_handle, id="cvxpy"),
    pytest.param(pyomo_lp_handle, id="pyomo"),
    pytest.param(gurobi_lp_handle, id="gurobi", marks=requires_gurobi),
    pytest.param(ortools_lp_handle, id="ortools", marks=requires_ortools),
    pytest.param(cplex_lp_handle, id="cplex", marks=requires_docplex),
]


@pytest.mark.parametrize("build_handle", LP_HANDLES)
def test_basic_representation_observes_the_native_optimum(build_handle):
    analyzer = Analyzer(build_handle().basic_representation())
    result = analyzer.solve()

    assert analyzer.summary().loc[0, "certificate_status"] == "unknown"
    assert result.objective_value == pytest.approx(OPTIMUM["objective"])
    assert result.variable_values["x"] == pytest.approx(OPTIMUM["x"])
    assert result.variable_values["y"] == pytest.approx(OPTIMUM["y"], abs=1e-9)
    assert set(analyzer.constraint_blocks()["name"]) == BLOCK_NAMES


@pytest.mark.parametrize("build_handle", LP_HANDLES)
def test_linear_representation_reconstructs_the_optimum_with_multi_row_abs(build_handle):
    representation = build_handle().linear_representation()
    analyzer = Analyzer(representation)

    assert representation.certificate.status == "verified"
    assert analyzer.summary().loc[0, "problem_class"] == "lp"
    assert analyzer.solve().objective_value == pytest.approx(OPTIMUM["objective"])

    abs_refs = representation.certificate.refs_for("constraint:abs_constr")
    assert len(abs_refs) >= 2
    assert all(ref.kind == "ineq_row" for ref in abs_refs)
