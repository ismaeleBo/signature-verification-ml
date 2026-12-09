"""Lettura, scrittura e stampa delle tabelle di risultati."""
from __future__ import annotations

import csv
from pathlib import Path


def write_csv(rows: list[dict], path: Path, fieldnames: list[str] | None = None,
              ignore_extra: bool = False) -> None:
    """Scrive `rows`; senza `fieldnames` le colonne sono l'unione delle chiavi, in ordine."""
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
    """EER per condizione e AUC combinata, una riga per modello e aggregazione."""
    header = (f"{'model':34s} {'agg':5s} {'comb':>6s} {'clean':>7s} {'skill':>6s} "
              f"{'dens.m':>8s} {'AUC':>6s}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['modello'][:34]:34s} {r['aggregazione']:5s} {r['EER_combinata']:6.3f} "
              f"{r['EER_pulita']:7.3f} {r['EER_abili']:6.3f} "
              f"{r['EER_densita_appaiata']:8.3f} {r['AUC_combinata']:6.3f}")


def print_rows(rows: list[dict], keys: tuple[str, ...]) -> None:
    """Tabella a colonne fisse: la prima a sinistra, le altre a destra."""
    widths = [30] + [11] * (len(keys) - 1)
    header = " ".join(f"{k[:w]:>{w}s}" if i else f"{k:<{w}s}"
                      for i, (k, w) in enumerate(zip(keys, widths)))
    print(header)
    print("-" * len(header))
    for r in rows:
        cells = []
        for i, (k, w) in enumerate(zip(keys, widths)):
            value = r.get(k, "")
            if i == 0:
                cells.append(f"{str(value):<{w}s}")
            elif isinstance(value, float):
                cells.append(f"{value:>{w}.4f}")
            else:
                cells.append(f"{str(value):>{w}s}")
        print(" ".join(cells))
