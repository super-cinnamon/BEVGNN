"""
xodr_geometry.py

Samples OpenDRIVE reference lines (plan view) at a fixed step: position and heading in the
global frame for each sampled s.

Approximations (documented, spec §6.4): spirals are integrated numerically with a fine
step; `poly3` uses u ≈ ds (exact only for small slopes).

Inputs : Road / Geometry (xodr_parse.py), sampling step (metres)
Outputs: s [N] (m), xy [N, 2] (m, global), heading [N] (rad)
Used by: xodr_lanes.py, map_layers.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.export.bev_maps.xodr_parse import Geometry, Road

EPS_CURVATURE = 1e-12
SPIRAL_SUBSTEPS = 20   # integration steps per output sample


def line_local(ds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Straight line: (u, v, heading) at distances ds [N] along the geometry."""
    return ds, np.zeros_like(ds), np.zeros_like(ds)


def arc_local(ds: np.ndarray, curvature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Circular arc of constant curvature (1/m); positive curvature turns left."""
    if abs(curvature) < EPS_CURVATURE:
        return line_local(ds)
    heading = curvature * ds
    return np.sin(heading) / curvature, (1.0 - np.cos(heading)) / curvature, heading


def spiral_local(ds: np.ndarray, k_start: float, k_end: float, length_m: float) -> tuple[np.ndarray, ...]:
    """Clothoid with linear curvature from k_start to k_end, integrated numerically."""
    fine = np.linspace(0.0, length_m, max(2, len(ds) * SPIRAL_SUBSTEPS))
    heading_fine = k_start * fine + 0.5 * (k_end - k_start) / max(length_m, EPS_CURVATURE) * fine ** 2
    step = np.diff(fine)
    mid_heading = 0.5 * (heading_fine[1:] + heading_fine[:-1])
    u_fine = np.concatenate([[0.0], np.cumsum(np.cos(mid_heading) * step)])
    v_fine = np.concatenate([[0.0], np.cumsum(np.sin(mid_heading) * step)])
    return np.interp(ds, fine, u_fine), np.interp(ds, fine, v_fine), np.interp(ds, fine, heading_fine)


def poly3_local(ds: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic v(u) with u ≈ ds (approximation)."""
    u = ds
    v = p["a"] + p["b"] * u + p["c"] * u ** 2 + p["d"] * u ** 3
    dv = p["b"] + 2 * p["c"] * u + 3 * p["d"] * u ** 2
    return u, v, np.arctan(dv)


def param_poly3_local(ds: np.ndarray, p: dict, length_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parametric cubic u(p), v(p); p in [0, 1] when pRange is 'normalized', else p = ds."""
    par = ds / length_m if p.get("pRange", "normalized") == "normalized" else ds
    u = p["aU"] + p["bU"] * par + p["cU"] * par ** 2 + p["dU"] * par ** 3
    v = p["aV"] + p["bV"] * par + p["cV"] * par ** 2 + p["dV"] * par ** 3
    du = p["bU"] + 2 * p["cU"] * par + 3 * p["dU"] * par ** 2
    dv = p["bV"] + 2 * p["cV"] * par + 3 * p["dV"] * par ** 2
    return u, v, np.arctan2(dv, du)


def geometry_local(geom: Geometry, ds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch on the geometry kind; returns local (u, v, heading) at ds [N]."""
    p = geom.params
    if geom.kind == "arc":
        return arc_local(ds, float(p["curvature"]))
    if geom.kind == "spiral":
        return spiral_local(ds, float(p["curvStart"]), float(p["curvEnd"]), geom.length)
    if geom.kind == "poly3":
        return poly3_local(ds, p)
    if geom.kind == "paramPoly3":
        return param_poly3_local(ds, p, geom.length)
    return line_local(ds)


def sample_geometry(geom: Geometry, ds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Global xy [N, 2] and heading [N] of one geometry at local distances ds [N]."""
    u, v, local_heading = geometry_local(geom, ds)
    c, s = np.cos(geom.hdg), np.sin(geom.hdg)
    xy = np.stack([geom.x + c * u - s * v, geom.y + s * u + c * v], axis=1)
    return xy, geom.hdg + local_heading


def evaluate_reference(road: Road, s_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Reference-line pose at arbitrary s values.

    Args:
        road: parsed road.
        s_m:  [N] positions along the road, metres.

    Returns:
        xy [N, 2] (global, metres), heading [N] (radians).
    """
    starts = np.array([g.s for g in road.geometries])
    index = np.clip(np.searchsorted(starts, s_m, side="right") - 1, 0, len(starts) - 1)
    xy, heading = np.zeros((len(s_m), 2)), np.zeros(len(s_m))
    for gi in np.unique(index):
        mask = index == gi
        geom = road.geometries[gi]
        xy[mask], heading[mask] = sample_geometry(geom, s_m[mask] - geom.s)
    return xy, heading


def sample_s(s_start: float, s_end: float, step_m: float) -> np.ndarray:
    """Sample positions from s_start to s_end inclusive with about `step_m` spacing."""
    count = max(2, int(np.ceil((s_end - s_start) / step_m)) + 1)
    return np.linspace(s_start, s_end, count)
