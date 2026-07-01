"""Cross-backend conformance: backends that support a class agree on its answer.

Every installed backend that claims a problem class returns the same optimum (and
the same duals where it reports them) for the canonical fixtures. Per-backend
behavior is covered in each backend's own file; this is just the agreement check.
"""

import pytest

from conftest import requires_cplex, requires_gurobi, requires_scip
from fixtures.matrix_problems import LP, MILP, QP, lp, milp, qp
from pyoptexplain.solvers import HiGHSBackend, OSQPBackend


def _gurobi():
    from pyoptexplain.solvers import GurobiBackend

    return GurobiBackend()


def _cplex():
    from pyoptexplain.solvers import CPLEXBackend

    return CPLEXBackend()


def _scip():
    from pyoptexplain.solvers import SCIPBackend

    return SCIPBackend()


_LP_DUAL_BACKENDS = [
    pytest.param(HiGHSBackend, id="highs"),
    pytest.param(_gurobi, id="gurobi", marks=requires_gurobi),
    pytest.param(_cplex, id="cplex", marks=requires_cplex),
]
_MILP_BACKENDS = _LP_DUAL_BACKENDS + [pytest.param(_scip, id="scip", marks=requires_scip)]
_QP_BACKENDS = [
    pytest.param(OSQPBackend, id="osqp"),
    pytest.param(_gurobi, id="gurobi", marks=requires_gurobi),
    pytest.param(_cplex, id="cplex", marks=requires_cplex),
    pytest.param(_scip, id="scip", marks=requires_scip),
]


@pytest.mark.parametrize("backend", _LP_DUAL_BACKENDS)
def test_lp_backends_agree_on_optimum_and_duals(backend):
    result = lp().solve(backend=backend())

    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(LP["objective"])
    assert result.constraint_duals["labor"] == pytest.approx(LP["labor_dual"])


@pytest.mark.parametrize("backend", _MILP_BACKENDS)
def test_milp_backends_agree_on_the_optimum(backend):
    result = milp().solve(backend=backend())

    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(MILP["objective"], abs=1e-5)


@pytest.mark.parametrize("backend", _QP_BACKENDS)
def test_qp_backends_agree_on_the_optimum(backend):
    result = qp().solve(backend=backend())

    assert result.status == "optimal"
    assert result.objective_value == pytest.approx(QP["objective"], abs=1e-5)
