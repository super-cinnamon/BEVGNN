"""
ext_tables

Writers of the Parquet extension tables (spec §6.3), one file per table. Each table is
partitioned by scene: <data_root>/ext/<table>/<scene_name>.parquet.
"""
