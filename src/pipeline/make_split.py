"""Create the signer-disjoint split and save it to data/splits/split_seed<seed>.json.

    python -m src.pipeline.make_split --seed 42
"""
from __future__ import annotations

import argparse
import json

from src.config import SPLITS_DIR
from src.data import splits
from src.data.manifest import load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Signer-disjoint split")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_manifest()
    split = splits.build(rows, args.seed)
    splits.verify(split, rows)
    splits.report(split)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLITS_DIR / f"split_seed{args.seed}.json"
    with open(path, "w") as fh:
        json.dump(split, fh, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
