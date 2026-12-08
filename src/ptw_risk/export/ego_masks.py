"""
ego_masks.py

Ego masks per cube face (spec §6.4, §19): pixels whose instance id equals the ego actor
id, split by semantic tag into ego_rider (rider tag) and ego_vehicle (everything else).
Values from export.yaml ego_mask_values (0 none, 1 ego_vehicle, 2 ego_rider).

VERIFY (spec §22): the instance id in the CARLA instance PNG equals the actor id, and the
rider pixels of a motorcycle carry the Rider tag with the motorcycle's instance id.

Inputs : semantic tag [H, W] uint8, instance id [H, W] int, ego actor id, config
Outputs: ego mask [H, W] uint8
Used by: face_files.py; audit/ego.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.export.config_schema import EgoMaskValues


def ego_mask(semantic_tag: np.ndarray, instance_id: np.ndarray, ego_actor_id: int, rider_tag: int,
             values: EgoMaskValues) -> np.ndarray:
    """
    Ego mask of one face.

    Args:
        semantic_tag: [H, W] uint8 CARLA semantic tag.
        instance_id:  [H, W] int instance id.
        ego_actor_id: CARLA id of the ego actor.
        rider_tag:    semantic tag of riders (config: export.semantic_tags.rider).
        values:       mask values.

    Returns:
        [H, W] uint8 mask.
    """
    is_ego = instance_id == ego_actor_id
    mask = np.full(instance_id.shape, values.none, dtype=np.uint8)
    mask[is_ego] = values.ego_vehicle
    mask[is_ego & (semantic_tag == rider_tag)] = values.ego_rider
    return mask
