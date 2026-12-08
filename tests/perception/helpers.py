"""Shared fixtures for perception tests: a ViewDef-like object and toy official-shaped models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ptw_risk.common.geometry.frames import camera_pose_in_ego
from ptw_risk.common.geometry.pinhole import intrinsics_from_fov


@dataclass
class FakeView:
    """Same attributes as formats/virtual_sensors.ViewDef."""

    camera_model: str
    yaw_rad: float
    pitch_rad: float
    hfov_rad: float
    width_px: int
    height_px: int

    def intrinsics(self):
        if self.camera_model != "pinhole":
            return None
        return intrinsics_from_fov(self.width_px, self.height_px, self.hfov_rad)

    def pose_ego_from_cambody(self, rig_xyz_m):
        return camera_pose_in_ego(rig_xyz_m, self.yaw_rad, self.pitch_rad)


class ToyHead(nn.Module):
    """Mimics the official BEVFormerHead attribute layout used by the wrapper."""

    def __init__(self, embed: int = 8, num_classes: int = 7, layers: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cls_out_channels = num_classes
        cls = nn.Sequential(nn.Linear(embed, embed), nn.LayerNorm(embed), nn.ReLU(), nn.Linear(embed, num_classes))
        reg = nn.Sequential(nn.Linear(embed, embed), nn.ReLU(), nn.Linear(embed, 10))
        self.cls_branches = nn.ModuleList([cls] + [nn.Sequential(*[m for m in _copy(cls)]) for _ in range(layers - 1)])
        self.reg_branches = nn.ModuleList([reg for _ in range(layers)])


def _copy(module: nn.Module) -> nn.Module:
    import copy

    return copy.deepcopy(module)


class ToyBevModeling(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = ToyHead()


class ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bev_modeling = ToyBevModeling()


def toy_rng_points(n: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    pts = np.stack([rng.uniform(2, 40, n), rng.uniform(-20, 20, n), rng.uniform(-1, 3, n)], axis=1)
    return torch.as_tensor(pts, dtype=torch.float32)
