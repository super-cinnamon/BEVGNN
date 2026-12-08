"""
instance.py

`instance` table (spec §6.2): one instance per actor with its CARLA actor id and an
`is_ego` flag. The ego gives two instances, ego.motorcycle and ego.rider (the rider is
part of the ego actor in CARLA); ego instances have no annotations.

Inputs : SceneContext, annotation rows of the scene
Outputs: list of instance rows
Used by: export_dataset.py
"""
from __future__ import annotations

from ptw_risk.common.schemas import EGO_CATEGORIES
from ptw_risk.export.nuscenes_tables.table_io import EMPTY_TOKEN, category_token, ego_rider_instance_token
from ptw_risk.export.scene_context import SceneContext


def instance_row(token: str, category: str, actor_id: int, is_ego: bool, annotations: list[dict]) -> dict:
    """One instance row; annotations are this instance's rows in time order."""
    return {"token": token, "category_token": category_token(category), "category_name": category,
            "nbr_annotations": len(annotations),
            "first_annotation_token": annotations[0]["token"] if annotations else EMPTY_TOKEN,
            "last_annotation_token": annotations[-1]["token"] if annotations else EMPTY_TOKEN,
            "actor_id": int(actor_id), "is_ego": is_ego}


def build_instance_rows(ctx: SceneContext, annotation_rows: list[dict]) -> list[dict]:
    """Instance rows of one scene (agents + the two ego instances)."""
    by_instance: dict[str, list[dict]] = {}
    for ann in annotation_rows:
        by_instance.setdefault(ann["instance_token"], []).append(ann)
    agents = ctx.agent_state.drop_duplicates("instance_token")
    rows = [instance_row(r.instance_token, r.category, r.actor_id, bool(r.is_ego), by_instance.get(r.instance_token, []))
            for r in agents.itertuples(index=False)]
    rows.append(instance_row(ego_rider_instance_token(ctx.scene_name, ctx.ego_actor_id), EGO_CATEGORIES[1],
                             ctx.ego_actor_id, True, []))
    return rows
