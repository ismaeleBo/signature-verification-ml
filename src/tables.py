"""Reading, writing and printing result tables."""
from __future__ import annotations

import csv
from pathlib import Path


def write_csv(rows: list[dict], path: Path, fieldnames: list[str] | None = None,
              ignore_extra: bool = False) -> None:
    """Write `rows`; without `fieldnames` the columns are the union of the keys, in order."""
    keys = fieldnames or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys,
                                extrasaction="ignore" if ignore_extra else "raise")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}  ({len(rows)} rows)")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def print_validation_table(rows: list[dict]) -> None:
    """EER per condition and combined AUC, one row per model and aggregation."""
    header = (f"{'model':34s} {'agg':5s} {'comb':>6s} {'clean':>7s} {'skill':>6s} "
              f"{'dens.m':>8s} {'AUC':>6s}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['model'][:34]:34s} {r['aggregation']:5s} {r['EER_combined']:6.3f} "
              f"{r['EER_clean']:7.3f} {r['EER_skilled']:6.3f} "
              f"{r['EER_density_matched']:8.3f} {r['AUC_combined']:6.3f}")


def print_rows(rows: list[dict], keys: tuple[str, ...]) -> None:
    """Fixed-width table: first column left-aligned, the others right-aligned."""
    widths = [30] + [11] * (len(keys) - 1)
    header = " ".join(f"{key[:width]:>{width}s}" if i else f"{key:<{width}s}"
                      for i, (key, width) in enumerate(zip(keys, widths)))
    print(header)
    print("-" * len(header))
    for r in rows:
        cells = []
        for i, (key, width) in enumerate(zip(keys, widths)):
            value = r.get(key, "")
            if i == 0:
                cells.append(f"{str(value):<{width}s}")
            elif isinstance(value, float):
                cells.append(f"{value:>{width}.4f}")
            else:
                cells.append(f"{str(value):>{width}s}")
        print(" ".join(cells))
