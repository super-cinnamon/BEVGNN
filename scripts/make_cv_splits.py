"""
make_cv_splits.py

K-fold cross-validation splits over the train + val scenes of a dataset, the test scenes kept
aside. Scenes are dealt to folds per scenario type (shuffled with a seed, round-robin with a
running fold pointer), so every fold gets a similar mix of scenario types and size.

Fold k: val = the scenes of fold k, train = the other folds, test = the fixed test scenes.

Inputs : <data_root>/splits.json, <data_root>/scenario_types.json (optional: one type otherwise)
Outputs: <data_root>/<out_dir>/fold<k>.json ({"train", "val", "test"}, same keys as splits.json)
         and <out_dir>/folds.json ({scene: fold})
Usage  : python scripts/make_cv_splits.py --folds 5 --out-dir cv5 [--seed 0]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ptw_risk.common.config import load_paths
from ptw_risk.export.file_layout import SPLITS_FILE


def assign_folds(scenes: list[str], types: dict[str, str], folds: int, seed: int) -> dict[str, int]:
    """Scene -> fold index, stratified by scenario type."""
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[str]] = defaultdict(list)
    for scene in sorted(scenes):
        by_type[types.get(scene, "unknown")].append(scene)
    out, pointer = {}, 0
    for kind in sorted(by_type, key=lambda k: (-len(by_type[k]), k)):
        group = list(by_type[kind])
        rng.shuffle(group)
        for scene in group:
            out[scene] = pointer % folds
            pointer += 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out-dir", default=None, help="sub-folder of data_root (default cv<folds>)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(load_paths().data_root)
    splits = json.loads((root / SPLITS_FILE).read_text())
    types_file = root / "scenario_types.json"
    types = json.loads(types_file.read_text()) if types_file.exists() else {}
    pool = sorted(splits["train"] + splits["val"])
    fold_of = assign_folds(pool, types, args.folds, args.seed)

    out_dir = root / (args.out_dir or f"cv{args.folds}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "folds.json").write_text(json.dumps(fold_of, indent=1, sort_keys=True))
    for k in range(args.folds):
        fold = {"train": [s for s in pool if fold_of[s] != k], "val": [s for s in pool if fold_of[s] == k],
                "test": sorted(splits["test"])}
        (out_dir / f"fold{k}.json").write_text(json.dumps(fold, indent=1))
        mix = defaultdict(int)
        for scene in fold["val"]:
            mix[types.get(scene, "unknown")] += 1
        print(f"fold {k}: train {len(fold['train'])}, val {len(fold['val'])}, test {len(fold['test'])} | "
              + ", ".join(f"{t} {n}" for t, n in sorted(mix.items())))
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
