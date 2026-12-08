"""Tests for dataset_config.py, bev_grid.py and tokens.py."""
import numpy as np

from ptw_risk.common.dataset_config import (fine_class_of_blueprint, load_action_names, load_bev_map,
                                            load_categories)
from ptw_risk.common.geometry.bev_grid import cell_centres, grid_from_ranges, metric_to_cell
from ptw_risk.common.tokens import sample_token


def test_blueprint_rules():
    cfg = load_categories()
    assert fine_class_of_blueprint("vehicle.vespa.zx125", cfg) == "scooter"
    assert fine_class_of_blueprint("vehicle.audi.tt", cfg) == "car"
    assert fine_class_of_blueprint("walker.pedestrian.0001", cfg) == "pedestrian"
    assert fine_class_of_blueprint("static.prop.cone", cfg) is None


def test_bev_grid_shape_and_cells():
    cfg = load_bev_map()
    grid = grid_from_ranges(cfg.x_range_m, cfg.y_range_m, cfg.resolution_m)
    assert grid.shape == (400, 200)
    rows, cols, inside = metric_to_cell(grid, np.array([[29.99, 14.99], [0.0, 0.0], [40.0, 0.0]]))
    assert (rows[0], cols[0]) == (0, 0) and (rows[1], cols[1]) == (200, 100) and not inside[2]
    centres = cell_centres(grid)
    r, c, _ = metric_to_cell(grid, centres[123, 45][None])
    assert (r[0], c[0]) == (123, 45)


def test_tokens_and_actions():
    assert sample_token("s", 3) == sample_token("s", 3) != sample_token("s", 4)
    assert load_action_names()[0] == "moving"
    assert load_splits_ok()


def load_splits_ok():
    from ptw_risk.common.dataset_config import load_splits
    return load_splits().val_fraction > 0
