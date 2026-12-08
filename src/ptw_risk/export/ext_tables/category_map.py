"""
category_map.py

Builds and writes the `category_map` extension table (spec §6.3): fine class ->
Qwen-Drive class -> COCO id, straight from configs/dataset/categories.yaml.

Inputs : CategoriesConfig
Outputs: CATEGORY_MAP_COLUMNS DataFrame; ext/category_map/all.parquet
Used by: export_dataset.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.dataset_config import CategoriesConfig
from ptw_risk.common.schemas import CATEGORY_MAP_COLUMNS
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "category_map"
PARTITION = "all"


def build_category_map(categories: CategoriesConfig) -> pd.DataFrame:
    """One row per fine class, in class-index order."""
    rows = [{"fine_class": c.name, "qwen_class": c.qwen_class, "coco_id": c.coco_id} for c in categories.fine_classes]
    return pd.DataFrame(rows, columns=CATEGORY_MAP_COLUMNS)


def write_category_map(df: pd.DataFrame, data_root: Path) -> Path:
    """Write ext/category_map/all.parquet (dataset-wide, not per scene)."""
    return write_ext_table(df, CATEGORY_MAP_COLUMNS, data_root, TABLE, PARTITION)
