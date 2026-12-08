"""Channel naming from face direction (spec §6.2 fix) and calibrations."""
import numpy as np
import pytest

from ptw_risk.export.channels import face_calibrations, name_channel
from ptw_risk.export.config_schema import load_export_config
from tests.export.synthetic_raw import scene_meta


def test_name_channel():
    cfg = load_export_config()
    assert name_channel(np.pi / 2, 0.0, cfg) == "CUBE_L"
    assert name_channel(-np.pi / 2, 0.0, cfg) == "CUBE_R"
    assert name_channel(0.0, np.pi / 2, cfg) == "CUBE_U"
    with pytest.raises(ValueError):
        name_channel(np.pi / 4, 0.0, cfg)


def test_mislabelled_faces_are_renamed():
    cfg = load_export_config()
    meta = scene_meta("s", "Town03", "ClearNoon")
    # Generator bug: "L" and "R" swapped. CARLA yaw +90 points right.
    meta["rig"]["faces"]["L"], meta["rig"]["faces"]["R"] = meta["rig"]["faces"]["R"], meta["rig"]["faces"]["L"]
    names = {c.raw_face: c.channel for c in face_calibrations(meta, cfg)}
    assert names["L"] == "CUBE_R" and names["R"] == "CUBE_L"


def test_left_face_optical_axis_points_left():
    cfg = load_export_config()
    calib = next(c for c in face_calibrations(scene_meta("s", "T", "W"), cfg) if c.channel == "CUBE_L")
    assert np.allclose(calib.pose_ego_from_body[:3, 0], [0, 1, 0], atol=1e-9)
    assert np.isclose(calib.K[0, 0], 4.0)  # 8 px, 90 deg -> f = 4
