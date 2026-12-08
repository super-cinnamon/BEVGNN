"""Tests for camera_output.py."""
import numpy as np

from ptw_risk.common.io.image_io import read_image
from ptw_risk.common.io.mask_io import read_instance_png
from ptw_risk.generation.camera_output import (decode_instance_bgra, instance_path, remap_instance_ids, rgb_path,
                                               write_camera_frame)


def make_bgra():
    bgra = np.zeros((2, 3, 4), np.uint8)
    bgra[0, 0] = [1, 44, 12, 255]  # B=1, G=44 -> id 300, R=12 tag
    bgra[1, 2] = [0, 7, 4, 255]  # id 7, tag 4
    return bgra


def test_decode_and_remap():
    tag, actor_id = decode_instance_bgra(make_bgra())
    assert tag[0, 0] == 12 and actor_id[0, 0] == 300 and actor_id[1, 2] == 7
    remapped = remap_instance_ids(actor_id, {300: 5})
    assert remapped[0, 0] == 5 and remapped[1, 2] == 0  # unmatched id -> 0


def test_write_frames(tmp_path):
    bgra = make_bgra()
    write_camera_frame(tmp_path, "CUBE_F", "instance", 3, bgra, {300: 5, 7: 9}, 95)
    tag, actor_id = read_instance_png(instance_path(tmp_path, "CUBE_F", 3))
    assert actor_id[0, 0] == 5 and actor_id[1, 2] == 9 and tag[1, 2] == 4
    write_camera_frame(tmp_path, "CUBE_F", "rgb", 3, np.full((4, 4, 4), 200, np.uint8), None, 95)
    assert read_image(rgb_path(tmp_path, "CUBE_F", 3)).shape == (4, 4, 3)
    assert rgb_path(tmp_path, "CUBE_F", 3).name == "000003.jpg"
