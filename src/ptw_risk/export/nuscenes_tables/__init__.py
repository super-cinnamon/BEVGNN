"""
nuscenes_tables

Builders of the nuScenes-compatible JSON tables (spec §6.2), one file per table, written
to <data_root>/<version_dir>/<table>.json. Field names follow the nuScenes devkit schema;
extra fields (town, weather, is_keyframe, actor_id, is_ego, velocity, ...) are appended.
"""
