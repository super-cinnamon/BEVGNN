"""Tests for the ffmpeg command builder of export_equirect.py."""
import dataclasses
from pathlib import Path

import numpy as np

from ptw_risk.real_data.config_schema import load_real_data_config
from ptw_risk.real_data.export_equirect import build_ffmpeg_command, build_video_filter, frame_times_s, jpeg_quality_to_qscale


def test_qscale():
    assert jpeg_quality_to_qscale(100) == 2 and jpeg_quality_to_qscale(0) == 31 and jpeg_quality_to_qscale(95) == 3


def test_filter_equirect_and_eac():
    cfg = load_real_data_config()
    cfg = dataclasses.replace(cfg, input_projection="equirect", yaw_offset_deg=0.0, sample_rate_hz=10.0,
                              equirect_width_px=2346, equirect_height_px=1173)
    assert build_video_filter(cfg) == "[0:v:0]null,fps=10.0,scale=2346:1173[out]"
    eac = dataclasses.replace(cfg, input_projection="gopro_eac", yaw_offset_deg=90.0)
    assert build_video_filter(eac) == (cfg.gopro_eac_filter + ",v360=input=e:output=e:yaw=90.0,fps=10.0,"
                                       "scale=2346:1173[out]")


def test_command():
    cfg = load_real_data_config()
    command = build_ffmpeg_command(Path("in.mp4"), Path("out"), cfg)
    assert command[0] == cfg.ffmpeg_bin and command[command.index("-i") + 1] == "in.mp4"
    assert command[-1] == str(Path("out") / "%06d.jpg") and "-start_number" in command
    assert np.allclose(frame_times_s(3, 10.0), [0.0, 0.1, 0.2])
