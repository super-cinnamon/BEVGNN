"""depth_bins.py, map_layout.py, box_codec.py, img_metas.py."""
import torch

from ptw_risk.perception.box_codec import official_to_ours, ours_to_official
from ptw_risk.perception.config_schema import load_qwen_drive_config
from ptw_risk.perception.depth_bins import bin_values_m, depth_meaning, frustum_grid, num_bins
from ptw_risk.perception.img_metas import prompt_content
from ptw_risk.perception.map_layout import (official_probs_to_ours, official_to_ours_class_order,
                                            our_labels_to_official, swap_raster_layout)


def test_official_frustum_size():
    cfg = load_qwen_drive_config().depth
    assert num_bins(cfg) == 118 and bin_values_m(cfg)[0] == 1.0 and bin_values_m(cfg)[-1] == 59.5
    assert frustum_grid(896, 512, cfg).shape == (56, 32, 118, 3)
    assert depth_meaning("pinhole") == "forward_depth" and depth_meaning("equirect") == "range"


def test_swap_layout_cell_mapping_and_involution():
    off = torch.arange(3 * 5).reshape(3, 5)  # [Y = 3 rows, X = 5 cols], ascending
    ours = swap_raster_layout(off)
    assert ours.shape == (5, 3)
    # ours[r, c] = off[Y - 1 - c, X - 1 - r]
    assert ours[0, 0] == off[2, 4] and ours[4, 2] == off[0, 0] and ours[1, 0] == off[2, 3]
    assert torch.equal(swap_raster_layout(ours), off)


def test_map_class_order_round_trip():
    cfg = load_qwen_drive_config()
    ours = ["driveable", "road_line", "road_edge", "crosswalk", "walkway", "background"]
    index = official_to_ours_class_order(cfg.official_map_classes, ours, cfg.map_class_to_ours)
    assert index == [1, 2, 3, 4, 5, 0]
    probs = torch.zeros(6, 2, 4)
    probs[1] = 1.0  # official driveable_surface everywhere
    assert torch.all(official_probs_to_ours(probs, index)[0] == 1.0)
    labels = torch.full((4, 2), 0)
    labels[0, 0] = -1
    official = our_labels_to_official(labels, index, -1)
    assert official.shape == (2, 4) and (official == 1).sum() == 7 and (official == -1).sum() == 1


def test_box_codec_round_trip_and_wl_swap():
    ours = torch.tensor([[10.0, -2.0, 0.8, 0.9, 2.1, 1.5, 0.6, 0.8, 3.0, -1.0]])
    code = ours_to_official(ours)
    assert torch.isclose(code[0, 2].exp(), torch.tensor(2.1))  # official w = our length
    assert torch.allclose(official_to_ours(code), ours, atol=1e-6)


def test_prompt_content():
    assert prompt_content(["F"], ["<FRONT VIEW>"]) == [{"text": "<FRONT VIEW>"}, {"image": "F"}]
