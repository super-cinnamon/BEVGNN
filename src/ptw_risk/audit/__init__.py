"""
audit

Task `audit` (spec §8): validates an exported dataset. One file per check group
(inventory, integrity, coordinates, cube, identity, classes, motion, map, labels, lean,
formats, splits, ego). Each check returns a CheckResult; the runner writes table.md,
results.json and evidence images.
"""
