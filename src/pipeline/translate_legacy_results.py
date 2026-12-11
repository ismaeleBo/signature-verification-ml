"""Convert the historical result CSVs to English column names and values.

Renames tracked files with `git mv` (see `src.legacy.FILES`) and rewrites the
header and text cells of every CSV in `results/`; numbers are copied verbatim.
Local models and caches are renamed too, if present. Run once.

    python -m src.pipeline.translate_legacy_results [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np

from src.config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR
from src.legacy import CACHES, FILES, MODELS, RESNET_VARIANTS, translate_rows

ROOT = Path(__file__).resolve().parents[2]


def rename_tracked(dry_run: bool) -> None:
    for old, new in FILES.items():
        if (ROOT / old).exists():
            print(f"git mv {old} {new}")
            if not dry_run:
                subprocess.run(["git", "mv", old, new], cwd=ROOT, check=True)


def translate_csv(path: Path, dry_run: bool) -> None:
    with open(path, newline="") as fh:
        header, *rows = list(csv.reader(fh))
    header, rows = translate_rows(header, rows)
    if dry_run:
        print(f"{path.name}: {header}")
        return
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def rename_local(dry_run: bool) -> None:
    pairs = [(MODELS_DIR / f"{old}{ext}", MODELS_DIR / f"{new}{ext}")
             for old, new in MODELS.items() for ext in (".joblib", ".pt")]
    pairs += [(PROCESSED_DIR / old, PROCESSED_DIR / new) for old, new in CACHES.items()]
    for old, new in pairs:
        if old.exists() and not new.exists():
            print(f"mv {old} {new}")
            if not dry_run:
                old.rename(new)


def translate_resnet_cache(dry_run: bool) -> None:
    """Rename the variant keys of the ResNet embedding cache; arrays are unchanged."""
    path = PROCESSED_DIR / "resnet.npz"
    if not path.exists():
        return
    with np.load(path) as cache:
        arrays = {k: cache[k] for k in cache.files}
    renamed = {RESNET_VARIANTS.get(k, k): v for k, v in arrays.items()}
    if renamed.keys() != arrays.keys():
        print(f"{path}: keys {sorted(arrays)} -> {sorted(renamed)}")
        if not dry_run:
            np.savez_compressed(path, **renamed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rename_tracked(args.dry_run)
    for path in sorted(RESULTS_DIR.glob("*.csv")):
        translate_csv(path, args.dry_run)
    rename_local(args.dry_run)
    translate_resnet_cache(args.dry_run)


if __name__ == "__main__":
    main()
