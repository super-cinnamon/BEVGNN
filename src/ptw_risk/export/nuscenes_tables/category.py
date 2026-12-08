"""
category.py

`category` table (spec §6.2): the fine classes of configs/dataset/categories.yaml plus
the ego categories (ego.motorcycle, ego.rider).

Inputs : CategoriesConfig
Outputs: list of category rows
Used by: export_dataset.py
"""
from __future__ import annotations

from ptw_risk.common.dataset_config import CategoriesConfig
from ptw_risk.common.schemas import EGO_CATEGORIES
from ptw_risk.export.nuscenes_tables.table_io import category_token


def build_category_rows(categories: CategoriesConfig) -> list[dict]:
    """One row per fine class, then the ego categories."""
    rows = [{"token": category_token(c.name), "name": c.name, "description": f"qwen: {c.qwen_class}",
             "index": i} for i, c in enumerate(categories.fine_classes)]
    rows += [{"token": category_token(name), "name": name, "description": "ego (self), never a target",
              "index": -1} for name in EGO_CATEGORIES]
    return rows
