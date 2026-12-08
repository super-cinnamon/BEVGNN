"""Tests for the GPMF parser of telemetry.py on synthetic bytes."""
import dataclasses
import struct

import numpy as np

from ptw_risk.real_data.config_schema import load_real_data_config
from ptw_risk.real_data.telemetry import collect_payloads, parse_klv, read_telemetry, remap_axes


def klv(key: str, type_char: str, size: int, repeat: int, payload: bytes) -> bytes:
    """Encode one KLV item with 4-byte padding."""
    header = key.encode() + type_char.encode("latin-1") + bytes([size]) + struct.pack(">H", repeat)
    padding = (-len(payload)) % 4
    return header + payload + b"\x00" * padding


def nested(key: str, children: bytes) -> bytes:
    """Nested item: GPMF stores the total length as size=1 x repeat=len (fits test sizes)."""
    return klv(key, "\x00", 1, len(children), children)


def gps_stream(stmp_us: int) -> bytes:
    scal = klv("SCAL", "l", 4, 5, struct.pack(">5l", 10_000_000, 10_000_000, 1000, 1000, 100))
    stmp = klv("STMP", "J", 8, 1, struct.pack(">Q", stmp_us))
    samples = struct.pack(">5l", 488_000_000, 23_000_000, 35_000, 5_000, 510) * 2
    return nested("STRM", stmp + scal + klv("GPS5", "l", 20, 2, samples))


def imu_stream() -> bytes:
    scal = klv("SCAL", "s", 2, 1, struct.pack(">h", 100))
    accl = klv("ACCL", "s", 6, 2, struct.pack(">3h", 981, 10, -20) * 2)
    gyro = klv("GYRO", "s", 6, 2, struct.pack(">3h", 1, 2, 3) * 2)
    return nested("STRM", scal + accl) + nested("STRM", scal + gyro)


def test_parse_padding_and_strings():
    data = klv("DVNM", "c", 1, 5, b"Hello") + klv("TSMP", "L", 4, 1, struct.pack(">L", 7))
    items = parse_klv(data)
    assert items[0].value == "Hello" and items[1].value[0, 0] == 7


def test_scaled_gps_and_imu(tmp_path):
    data = nested("DEVC", gps_stream(0) + imu_stream()) + nested("DEVC", gps_stream(1_000_000))
    (tmp_path / "t.gpmf").write_bytes(data)
    cfg = dataclasses.replace(load_real_data_config(), accl_axes=["0", "1", "2"], gyro_axes=["0", "1", "2"])
    gps, imu = read_telemetry(tmp_path / "t.gpmf", cfg)
    assert np.allclose(gps[["lat_deg", "lon_deg", "alt_m", "speed2d_mps", "speed3d_mps"]].iloc[0], [48.8, 2.3, 35.0, 5.0, 5.1])
    # Two payloads of two samples, STMP 0 and 1 s -> times 0, 0.5, 1.0, 1.5.
    assert np.allclose(gps["t_s"], [0.0, 0.5, 1.0, 1.5])
    assert np.allclose(imu.iloc[0][["acc_x_mps2", "acc_y_mps2", "acc_z_mps2"]], [9.81, 0.1, -0.2])
    assert np.allclose(imu.iloc[0][["gyro_x_rps", "gyro_y_rps", "gyro_z_rps"]], [0.01, 0.02, 0.03])
    assert len(collect_payloads(parse_klv(data))) == 4


def test_remap_axes():
    samples = np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(remap_axes(samples, ["2", "-0", "1"]), [[3.0, -1.0, 2.0]])
