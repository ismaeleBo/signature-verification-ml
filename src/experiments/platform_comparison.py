"""The same siamese network on two machines (Mac with MPS, RTX 3070 with CUDA): how much the numbers move.

Reads the phase5-* and phase5-cuda-* files of both attempts and compares
checks, chosen epoch, dead channels and EER, with a paired bootstrap on the
same 737 decisions. Trains nothing.

    python -m src.experiments.platform_comparison
"""
from __future__ import annotations

import sys

import numpy as np

from src.config import RESULTS_DIR
from src.evaluation.bootstrap import bootstrap_eer_diff, outcome
from src.evaluation.metrics import condition_masks, eer
from src.experiments.siamese_cnn import file_prefix
from src.tables import read_csv, write_csv

PLATFORMS = {"mac": "mps", "3070": "cuda"}
SCORE_COLUMNS = ("cnn_mean", "cnn_max", "initial_mean", "initial_max")


def file_name(platform_name: str, attempt: int, kind: str) -> str:
    return f"{file_prefix(PLATFORMS[platform_name], attempt)}{kind}.csv"


def missing_files(kinds=("curves", "scores", "dead-channels")) -> list[str]:
    """Files the comparison needs; checks and environment are informative only."""
    expected = [file_name(p, t, k) for p in PLATFORMS for t in (1, 2) for k in kinds]
    return [f for f in expected if not (RESULTS_DIR / f).exists()]


def read_if_present(name: str) -> list[dict]:
    if (RESULTS_DIR / name).exists():
        return read_csv(RESULTS_DIR / name)
    return [{"check": "MISSING FILE", "key": "MISSING FILE", "value": name}]


def check_alignment(mac: list[dict], cuda: list[dict]) -> None:
    """Both machines must have evaluated the same decisions, with the same features."""
    keys = ("decision", "query", "claimed_signer", "kind", "label")
    if len(mac) != len(cuda) or any(tuple(a[k] for k in keys) != tuple(b[k] for k in keys)
                                    for a, b in zip(mac, cuda)):
        raise ValueError("the two platforms did not evaluate the same decisions")
    if any(a["ink_gap"] != b["ink_gap"] for a, b in zip(mac, cuda)):
        raise ValueError("different ink gap: features differ between machines; copy features.npz from the Mac")


def compare_scores(mac: list[dict], cuda: list[dict], attempt: int) -> list[dict]:
    check_alignment(mac, cuda)
    labels = np.array([int(r["label"]) for r in mac])
    kinds = np.array([r["kind"] for r in mac], dtype=object)
    gap = np.array([float(r["ink_gap"]) for r in mac])
    groups = np.array([int(r["claimed_signer"]) for r in mac])
    rows = []
    for column in SCORE_COLUMNS:
        mac_scores = np.array([float(r[column]) for r in mac])
        cuda_scores = np.array([float(r[column]) for r in cuda])
        max_difference = float(np.abs(mac_scores - cuda_scores).max())
        rank_correlation = float(np.corrcoef(np.argsort(np.argsort(mac_scores)),
                                             np.argsort(np.argsort(cuda_scores)))[0, 1])
        for condition, mask in condition_masks(kinds, gap).items():
            b = bootstrap_eer_diff(cuda_scores, mac_scores, labels, groups, mask)
            rows.append({
                "attempt": attempt, "score": column, "condition": condition,
                "EER_mac": round(eer(mac_scores[mask], labels[mask])[0], 4), "EER_3070": b["EER"],
                "diff_3070_minus_mac": b["diff"], "ci95_low": b["diff_ic95"][0], "ci95_high": b["diff_ic95"][1],
                "outcome": outcome(b["diff_ic95"], "3070 lower", "mac lower"),
                "identical_scores": bool(np.array_equal(mac_scores, cuda_scores)),
                "max_score_difference": float(f"{max_difference:.3g}"),
                "rank_correlation": round(rank_correlation, 4),
            })
    return rows


def chosen_epoch(curve: list[dict]) -> int:
    selection = [r for r in curve if r["run"] == "A selection"]
    return int(min(selection, key=lambda r: float(r["loss_selection"]))["epoch"])


def print_side_by_side(title: str, mac: list[dict], cuda: list[dict], key: str, value: str) -> None:
    print(f"\n{title}")
    mac_values = {r[key]: r[value] for r in mac}
    cuda_values = {r[key]: r[value] for r in cuda}
    for k in dict.fromkeys(list(mac_values) + list(cuda_values)):
        print(f"  {k[:62]:62s} {str(mac_values.get(k, '—'))[:24]:>24s}  "
              f"{str(cuda_values.get(k, '—'))[:24]:>24s}")


def main() -> None:
    missing = missing_files()
    if missing:
        print("Missing files from one of the platforms:")
        for f in missing:
            print(f"  results/{f}")
        print("Each machine writes them with `python -m src.experiments.siamese_cnn --checks` and "
              "`python -m src.experiments.siamese_cnn`, with and without `--attempt 1`.")
        sys.exit(1)
    for f in missing_files(("checks", "environment")):
        print(f"WARNING: results/{f} is missing; the comparison of the numbers still runs")

    rows = []
    for attempt in (2, 1):
        print_side_by_side(f"attempt {attempt}: environment{' ' * 44}mac{' ' * 22}3070",
                           read_if_present(file_name("mac", attempt, "environment")),
                           read_if_present(file_name("3070", attempt, "environment")), "key", "value")
        print_side_by_side(f"attempt {attempt}: checks", read_if_present(file_name("mac", attempt, "checks")),
                           read_if_present(file_name("3070", attempt, "checks")), "check", "value")
        mac_curve = read_csv(RESULTS_DIR / file_name("mac", attempt, "curves"))
        cuda_curve = read_csv(RESULTS_DIR / file_name("3070", attempt, "curves"))
        print(f"  chosen epoch: mac {chosen_epoch(mac_curve)}, 3070 {chosen_epoch(cuda_curve)}")
        mac_dead = {(r["network"], r["layer"]): r["never_active"]
                    for r in read_csv(RESULTS_DIR / file_name("mac", attempt, "dead-channels"))}
        cuda_dead = {(r["network"], r["layer"]): r["never_active"]
                     for r in read_csv(RESULTS_DIR / file_name("3070", attempt, "dead-channels"))}
        print("  never-active channels (net, layer): " + "; ".join(
            f"{k[0]} {k[1]}: {mac_dead[k]} vs {cuda_dead.get(k, '—')}" for k in mac_dead))
        attempt_rows = compare_scores(read_csv(RESULTS_DIR / file_name("mac", attempt, "scores")),
                                      read_csv(RESULTS_DIR / file_name("3070", attempt, "scores")), attempt)
        attempt_rows = [{**r, "epoch_mac": chosen_epoch(mac_curve), "epoch_3070": chosen_epoch(cuda_curve)}
                        for r in attempt_rows]
        for r in attempt_rows:
            print(f"  {r['score']:15s} {r['condition']:16s} mac {r['EER_mac']:.4f}  "
                  f"3070 {r['EER_3070']:.4f}  diff {r['diff_3070_minus_mac']:+.4f} "
                  f"[{r['ci95_low']:+.4f}; {r['ci95_high']:+.4f}]  {r['outcome']}")
        rows += attempt_rows
    write_csv(rows, RESULTS_DIR / "platform-comparison.csv")


if __name__ == "__main__":
    main()
