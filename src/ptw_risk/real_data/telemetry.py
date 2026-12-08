"""
telemetry.py

Extracts GPS and IMU from the GoPro GPMF metadata stream (spec §18).

GPMF is a KLV format: each item has a 4-byte ASCII key, a 1-byte type character, a 1-byte
structure size and a 2-byte big-endian repeat count; the payload (size * repeat bytes) is
padded to a multiple of 4. Type 0 means "nested items". Inside each DEVC / STRM, SCAL holds
the divisor(s) of the following data, STMP the payload start time in microseconds.
Reference: github.com/gopro/gpmf-parser (README, "KLV Design").

Inputs : raw GPMF bytes (extracted with ffmpeg), RealDataConfig
Outputs: GPS DataFrame [t_s, lat_deg, lon_deg, alt_m, speed2d_mps, speed3d_mps],
         IMU DataFrame [t_s, acc_*_mps2, gyro_*_rps] in body axes (x fwd, y left, z up)
Used by: real_data/ingest.py, real_data/ego_pose.py
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.real_data.config_schema import RealDataConfig

log = get_logger(__name__)

HEADER_BYTES = 8
ALIGN_BYTES = 4
NESTED_TYPE = "\x00"
# GPMF type character -> NumPy big-endian dtype.
TYPE_DTYPES = {"b": ">i1", "B": ">u1", "s": ">i2", "S": ">u2", "l": ">i4", "L": ">u4",
               "f": ">f4", "d": ">f8", "j": ">i8", "J": ">u8"}
STRING_TYPES = ("c", "U")
SENSOR_KEYS = ("GPS5", "ACCL", "GYRO")
GPS_COLUMNS = ["lat_deg", "lon_deg", "alt_m", "speed2d_mps", "speed3d_mps"]


@dataclass
class Klv:
    """One parsed GPMF item: scalar/array value, string, or nested children."""

    key: str
    type_char: str
    size: int
    repeat: int
    value: Any = None
    children: list["Klv"] = field(default_factory=list)


@dataclass
class SensorPayload:
    """Samples of one sensor in one payload: [n, d] scaled values and the payload start time."""

    key: str
    samples: np.ndarray
    stmp_us: Optional[int]


def padded_length(n_bytes: int) -> int:
    """Payload length rounded up to the 4-byte alignment."""
    return (n_bytes + ALIGN_BYTES - 1) // ALIGN_BYTES * ALIGN_BYTES


def decode_value(type_char: str, size: int, repeat: int, payload: bytes) -> Any:
    """
    Decode a non-nested payload.

    Returns:
        str for string types, otherwise an array [repeat, size / itemsize].
    """
    if type_char in STRING_TYPES:
        return payload.split(b"\x00")[0].decode("latin-1")
    if type_char not in TYPE_DTYPES:
        return payload  # unsupported types (e.g. fixed point 'q') are kept raw
    dtype = np.dtype(TYPE_DTYPES[type_char])
    values = np.frombuffer(payload, dtype=dtype).astype(np.float64)
    return values.reshape(repeat, size // dtype.itemsize)


def parse_klv(data: bytes, start: int = 0, end: Optional[int] = None) -> list[Klv]:
    """
    Parse a sequence of KLV items in data[start:end] (recursively for nested items).

    Args:
        data:  raw GPMF bytes.
        start: first byte.
        end:   one past the last byte (default: len(data)).
    """
    end = len(data) if end is None else end
    items, offset = [], start
    while offset + HEADER_BYTES <= end:
        key = data[offset:offset + 4].decode("latin-1")
        type_char = chr(data[offset + 4])
        size, repeat = data[offset + 5], struct.unpack(">H", data[offset + 6:offset + 8])[0]
        body_start, body_len = offset + HEADER_BYTES, size * repeat
        item = Klv(key, type_char, size, repeat)
        if type_char == NESTED_TYPE:
            item.children = parse_klv(data, body_start, body_start + body_len)
        else:
            item.value = decode_value(type_char, size, repeat, data[body_start:body_start + body_len])
        items.append(item)
        offset = body_start + padded_length(body_len)
    return items


def apply_scale(samples: np.ndarray, scal: Optional[np.ndarray]) -> np.ndarray:
    """Divide samples [n, d] by SCAL (one value for all columns, or one per column)."""
    if scal is None:
        return samples
    divisor = scal.reshape(-1)
    return samples / (divisor if divisor.size == samples.shape[1] else divisor[0])


def stream_payloads(stream: Klv) -> list[SensorPayload]:
    """Sensor payloads of one STRM item (SCAL and STMP apply to the data that follows them)."""
    scal, stmp, payloads = None, None, []
    for child in stream.children:
        if child.key == "SCAL":
            scal = child.value
        elif child.key == "STMP":
            stmp = int(child.value.reshape(-1)[0])
        elif child.key in SENSOR_KEYS and isinstance(child.value, np.ndarray):
            payloads.append(SensorPayload(child.key, apply_scale(child.value, scal), stmp))
    return payloads


def collect_payloads(items: list[Klv]) -> list[SensorPayload]:
    """Every sensor payload under DEVC / STRM items, in file order."""
    payloads = []
    for item in items:
        if item.key == "STRM":
            payloads.extend(stream_payloads(item))
        elif item.children:
            payloads.extend(collect_payloads(item.children))
    return payloads


def payload_times_s(payloads: list[SensorPayload], payload_duration_s: float) -> list[np.ndarray]:
    """
    Sample times of each payload of ONE sensor, seconds since the first payload.

    Samples are evenly spread over the payload; the payload start comes from STMP when
    present, else from its index times `payload_duration_s`. The duration of a payload is
    the gap to the next payload start (the configured duration for the last one).
    """
    starts = [p.stmp_us / 1e6 if p.stmp_us is not None else i * payload_duration_s for i, p in enumerate(payloads)]
    starts = np.asarray(starts) - (starts[0] if starts else 0.0)
    times = []
    for i, payload in enumerate(payloads):
        duration = starts[i + 1] - starts[i] if i + 1 < len(payloads) else payload_duration_s
        times.append(starts[i] + np.arange(len(payload.samples)) / len(payload.samples) * duration)
    return times


def sensor_series(payloads: list[SensorPayload], key: str, payload_duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(t_s [N], samples [N, d]) of one sensor, concatenated over payloads."""
    own = [p for p in payloads if p.key == key]
    if not own:
        return np.zeros(0), np.zeros((0, 0))
    times = payload_times_s(own, payload_duration_s)
    return np.concatenate(times), np.concatenate([p.samples for p in own])


def remap_axes(samples: np.ndarray, axes: list[str]) -> np.ndarray:
    """
    Reorder / flip columns: axes[i] = "k" or "-k" gives output column i from input column k.

    Example:
        axes ["2", "-0", "1"] -> out = [in_2, -in_0, in_1].
    """
    columns = [(-1.0 if a.startswith("-") else 1.0) * samples[:, int(a.lstrip("-"))] for a in axes]
    return np.stack(columns, axis=1)


def gps_table(payloads: list[SensorPayload], cfg: RealDataConfig) -> pd.DataFrame:
    """GPS5 samples as a DataFrame (t_s + GPS_COLUMNS)."""
    t_s, samples = sensor_series(payloads, "GPS5", cfg.gpmf_payload_duration_s)
    df = pd.DataFrame(samples.reshape(-1, len(GPS_COLUMNS)), columns=GPS_COLUMNS)
    df.insert(0, "t_s", t_s)
    return df


def imu_table(payloads: list[SensorPayload], cfg: RealDataConfig) -> pd.DataFrame:
    """ACCL + GYRO samples in body axes, gyro interpolated onto the accelerometer times."""
    t_acc, acc = sensor_series(payloads, "ACCL", cfg.gpmf_payload_duration_s)
    t_gyr, gyr = sensor_series(payloads, "GYRO", cfg.gpmf_payload_duration_s)
    columns = {"t_s": t_acc}
    if len(t_acc):
        acc = remap_axes(acc, cfg.accl_axes)
    if len(t_gyr):
        gyr = remap_axes(gyr, cfg.gyro_axes)
    for i, axis in enumerate("xyz"):
        columns[f"acc_{axis}_mps2"] = acc[:, i] if len(t_acc) else np.zeros(0)
    for i, axis in enumerate("xyz"):
        columns[f"gyro_{axis}_rps"] = np.interp(t_acc, t_gyr, gyr[:, i]) if len(t_gyr) else np.zeros(len(t_acc))
    return pd.DataFrame(columns)


def build_gpmf_extract_command(video_path: Path, out_path: Path, cfg: RealDataConfig) -> list[str]:
    """ffmpeg command copying the GPMF track to a raw binary file."""
    return [cfg.ffmpeg_bin, "-hide_banner", "-y", "-i", str(video_path), "-codec", "copy",
            "-map", f"0:{cfg.gpmf_stream_index}", "-f", "rawvideo", str(out_path)]


def read_telemetry(gpmf_path: Path, cfg: RealDataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse a raw GPMF file into (gps, imu) DataFrames."""
    payloads = collect_payloads(parse_klv(Path(gpmf_path).read_bytes()))
    gps, imu = gps_table(payloads, cfg), imu_table(payloads, cfg)
    log.info("telemetry: %d GPS samples, %d IMU samples", len(gps), len(imu))
    return gps, imu
