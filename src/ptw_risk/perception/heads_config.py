"""
heads_config.py

Disables the occupancy branch of the official head (we have no occupancy labels, spec
§10.2) and keeps detection and BEV map. The official forward always calls the occupancy
decoder; we swap the configured modules for a cheap stub and freeze nothing else.

Inputs : official model, wrapper config
Outputs: the model, modified in place
Used by: load_model.py, train_stage1.py
"""
from __future__ import annotations

from torch import Tensor, nn

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.perception.config_schema import QwenDriveConfig
from ptw_risk.perception.module_paths import resolve_attr, set_attr

log = get_logger(__name__)


class OccupancyStub(nn.Module):
    """
    Stand-in for an occupancy module: returns an empty 5D tensor of the input's batch size,
    so the official `.permute(0, 4, 3, 2, 1)` and the next stub still work.
    """

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, ...] -> [B, 0, 1, 1, 1] (or [B, 0] passthrough for the prediction head)."""
        if x.dim() == 5 and x.shape[1] == 0:
            return x
        return x.new_zeros((x.shape[0], 0, 1, 1, 1))


def disable_occupancy(model: nn.Module, cfg: QwenDriveConfig) -> list[str]:
    """
    Replace every configured occupancy module with OccupancyStub.

    Args:
        model: QwenDrivePerception (or a module with the configured paths).
        cfg:   wrapper config (`occupancy_modules`).

    Returns:
        Paths that were replaced (missing paths are logged and skipped).
    """
    replaced = []
    for path in cfg.occupancy_modules:
        try:
            resolve_attr(model, path)
        except AttributeError:
            log.warning("occupancy module %s not found; left as is", path)
            continue
        set_attr(model, path, OccupancyStub())
        replaced.append(path)
    log.info("occupancy disabled: %s", replaced)
    return replaced


def occupancy_disabled(model: nn.Module, cfg: QwenDriveConfig) -> bool:
    """True when every configured occupancy module is a stub."""
    return all(isinstance(resolve_attr(model, p), OccupancyStub) for p in cfg.occupancy_modules)


def count_parameters(module: nn.Module) -> int:
    """Total number of parameters (used to report what the stub removed)."""
    return sum(p.numel() for p in module.parameters())

