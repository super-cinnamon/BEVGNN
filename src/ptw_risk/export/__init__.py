"""
export

Task `export` (spec §6): converts raw per-scene generator output (common/raw_format.py,
CARLA left-handed) into the dataset: nuScenes-style JSON tables (v2.0/), Parquet extension
tables (ext/), images, instance and ego masks, BEV map rasters, GT MOT tracks, manifest
and splits.
"""
