"""Grid exploration workflow: a Cartesian product of scenario axes.

``explore_grid`` runs every combination of the axis coordinates and returns an
xarray-backed result with expected objective values, observed (not exact)
regimes, exact 2D slices and projections, and pairwise data. Native-model grid
restoration is covered in the language workflows.
"""

from collections import OrderedDict

import numpy as np
import pytest
import xarray as xr

from pyoptexplain import (
    Analyzer,
    ChangeRHS,
    GridAxis,
    LinearMatrixProblemHandle,
    LinearMatrixScenarioRepresentation,
    RelaxConstraint,
    RemoveConstraint,
    ScenarioCase,
)


def _representation():
    handle = LinearMatrixProblemHandle(
        sense="max",
        c=[1.0, 1.0],
        A_ub=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        b_ub=[2.0, 2.0, 3.0],
        bounds=[(0.0, None), (0.0, None)],
        variable_names=["x", "y"],
        inequality_names=["x_limit", "y_limit", "total_limit"],
    )
    return LinearMatrixScenarioRepresentation.from_matrix(handle.linear_representation())


def test_grid_executes_the_cartesian_product_into_an_xarray_dataset():
    grid = Analyzer(_representation()).explore_grid(
        [
            GridAxis.relaxation("x_limit", [0.0, 1.0], name="x_relax"),
            GridAxis.relaxation("total_limit", [0.0, 1.0], name="total_relax"),
        ]
    )

    assert isinstance(grid.dataset, xr.Dataset)
    assert grid.axis_names == ("x_relax", "total_relax")
    np.testing.assert_allclose(grid.dataset["objective_value"].values, [[3.0, 4.0], [3.0, 4.0]])
    np.testing.assert_allclose(grid.dataset["objective_change"].values, [[0.0, 1.0], [0.0, 1.0]])
    assert grid.summary().shape[0] == 4
    assert grid.regimes()["case_count"].sum() == 4
    assert "not simplex bases" in grid.dataset.attrs["regime_warning"]  # observed, not exact


def test_grid_axes_allow_correlated_changes_and_convenience_constructors():
    correlated = GridAxis(
        "joint",
        OrderedDict(
            [
                (0, ScenarioCase((RelaxConstraint("x_limit", 0.0), ChangeRHS("total_limit", 0.0)))),
                (1, ScenarioCase((RelaxConstraint("x_limit", 1.0), ChangeRHS("total_limit", 1.0)))),
            ]
        ),
    )

    grid = Analyzer(_representation()).explore_grid([correlated])

    assert grid.dataset["objective_value"].values.tolist() == pytest.approx([3.0, 4.0])
    assert GridAxis.parameter("demand", [1, 2]).coordinates == (1, 2)
    assert GridAxis.rhs_change("total_limit", [-1, 0]).coordinates == (-1, 0)


def test_grid_keeps_baseline_blocks_when_a_case_removes_one():
    axis = GridAxis(
        "ablation",
        OrderedDict(
            [
                ("base", ScenarioCase()),
                ("removed", ScenarioCase((RemoveConstraint("total_limit"),))),
            ]
        ),
    )

    grid = Analyzer(_representation()).explore_grid([axis])

    assert "total_limit" in grid.dataset.coords["constraint_block"]
    removed_binding = grid.dataset["constraint_binding"].sel(ablation="removed", constraint_block="total_limit")
    assert np.isnan(removed_binding)
    assert "total_limit" in grid.regimes().iloc[1]["unknown_binding_blocks"]


def test_grid_validates_size_axis_conflicts_and_supported_changes():
    analyzer = Analyzer(_representation())

    with pytest.raises(ValueError, match="exceeding max_cases"):
        analyzer.explore_grid(
            [GridAxis.relaxation("x_limit", range(3), name="a"), GridAxis.relaxation("total_limit", range(3), name="b")],
            max_cases=8,
        )
    with pytest.raises(ValueError, match="both modify"):
        analyzer.explore_grid(
            [GridAxis.relaxation("total_limit", [0, 1], name="a"), GridAxis.rhs_change("total_limit", [0, 1], name="b")]
        )
    with pytest.raises(ValueError, match="does not support change type"):
        analyzer.explore_grid([GridAxis.parameter("demand", [1, 2])])
    with pytest.raises(ValueError, match="at least one GridAxis"):
        analyzer.explore_grid([])


def test_grid_supports_exact_slices_projections_regime_counts_and_pairwise():
    grid = Analyzer(_representation()).explore_grid(
        [
            GridAxis.relaxation("x_limit", [0.0, 1.0], name="x_relax"),
            GridAxis.relaxation("y_limit", [0.0, 1.0], name="y_relax"),
            GridAxis.relaxation("total_limit", [0.0, 1.0], name="total_relax"),
        ]
    )

    assert grid.slice_2d("x_relax", "total_relax", at={"y_relax": 0.0})["objective_value"].dims == (
        "x_relax",
        "total_relax",
    )
    for reduction in ("mean", "min", "max", "median"):
        assert grid.project_2d("x_relax", "total_relax", reduce=reduction).dims == ("x_relax", "total_relax")
    counts = grid.regime_count_2d("x_relax", "total_relax")
    assert np.all(counts.values >= 1)
    assert len(grid.pairwise()) == 3
    assert "regime_id" in grid.pairwise(at={"x_relax": 0.0, "y_relax": 0.0, "total_relax": 0.0})[("x_relax", "y_relax")]

    with pytest.raises(ValueError, match="requires coordinates"):
        grid.slice_2d("x_relax", "total_relax", at={})
    with pytest.raises(ValueError, match="reduce must be"):
        grid.project_2d("x_relax", "total_relax", reduce="sum")


def test_grid_regimes_record_known_discrete_assignments():
    representation = LinearMatrixProblemHandle(
        sense="max",
        c=[2.0, 1.0],
        A_ub=[[1.0, 0.0], [1.0, 1.0]],
        b_ub=[1.0, 1.0],
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        variable_names=["x", "y"],
        variable_types=["binary", "binary"],
        inequality_names=["x_limit", "budget"],
    ).linear_representation()
    representation = LinearMatrixScenarioRepresentation.from_matrix(representation)

    grid = Analyzer(representation).explore_grid([GridAxis.rhs_change("x_limit", [0.0, -1.0])])

    assert grid.regimes()["discrete_assignment"].tolist() == [{"x": 1.0, "y": 0.0}, {"x": 0.0, "y": 1.0}]


def test_matrix_grid_reuses_a_supported_backend_session():
    from pyoptexplain.solvers.highs import HiGHSBackend

    grid = Analyzer(_representation(), backend=HiGHSBackend()).explore_grid(
        [GridAxis.relaxation("total_limit", [0.0, 0.5, 1.0])]
    )

    assert grid.dataset["session_reused"].values.all()
    assert set(grid.dataset["execution_mode"].values) == {"reusable_session"}


def test_grid_pairwise_plot_returns_a_matplotlib_figure():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = Analyzer(_representation()).explore_grid(
        [
            GridAxis.relaxation("x_limit", [0.0, 1.0], name="x_relax"),
            GridAxis.relaxation("total_limit", [0.0, 1.0], name="total_relax"),
        ]
    )

    figure = grid.plot_pairwise()
    assert figure.axes
    plt.close(figure)
