"""Baselines without learning: a distance between two images and a threshold chosen on validation.

Three distances (MAD, IoU, ink gap) on the binary and gray variants, three
aggregations. Evaluated on the test set.

    python -m src.experiments.threshold_baselines
"""
from __future__ import annotations

import numpy as np

from src.config import MEDIA_DIR, PROCESSED_DIR, RESULTS_DIR
from src.data.pairs import eval_decisions
from src.data.splits import load_split
from src.evaluation.metrics import (kinds_of, labels_of, pick_threshold, print_threshold_report,
                                    score_decisions, threshold_report)
from src.evaluation.plots import plot_far_frr
from src.tables import write_csv


def load_unit_images(variant: str) -> np.ndarray:
    """float32 images in [0, 1]; `variant` is 'bin' or 'gray'."""
    return np.load(PROCESSED_DIR / f"images_{variant}.npy").astype(np.float32) / 255.0


def make_scorers(images: np.ndarray) -> dict:
    """Pair scores, high = similar: distances are negated."""
    flat = images.reshape(len(images), -1)
    ink = flat.mean(axis=1)

    def mad(left: int, right: int) -> float:
        return -float(np.abs(flat[left] - flat[right]).mean())

    def iou(left: int, right: int) -> float:
        left_mask, right_mask = flat[left] > 0.5, flat[right] > 0.5
        union = np.logical_or(left_mask, right_mask).sum()
        return float(np.logical_and(left_mask, right_mask).sum() / union) if union else 0.0

    def ink_gap(left: int, right: int) -> float:
        return -float(abs(ink[left] - ink[right]))

    return {"mad": mad, "iou": iou, "ink": ink_gap}


def main() -> None:
    split = load_split()
    val = eval_decisions(split, "val", seed=42)
    test = eval_decisions(split, "test", seed=42)
    val_labels, test_labels, test_kinds = labels_of(val), labels_of(test), kinds_of(test)

    binary = np.load(PROCESSED_DIR / "images_bin.npy").astype(np.float32) / 255.0
    ink = binary.reshape(len(binary), -1).mean(axis=1)
    test_gap = np.array([np.mean([abs(ink[d.query] - ink[r]) for r in d.references]) for d in test])
    print(f"validation: {len(val)} decisions   test: {len(test)} decisions")

    rows, best = [], None
    for variant in ("bin", "gray"):
        for distance, scorer in make_scorers(load_unit_images(variant)).items():
            if distance == "iou" and variant == "gray":
                continue                          # IoU only makes sense on binary images
            for aggregate in ("mean", "max", "min"):
                name = f"{distance} su {variant} ({aggregate})"
                val_scores = score_decisions(val, scorer, aggregate)
                test_scores = score_decisions(test, scorer, aggregate)
                report = threshold_report(name, val_scores, val_labels, test_scores, test_labels,
                                          test_kinds, aggregate=aggregate, test_density_gap=test_gap)
                rows.append({"model": f"{distance}_{variant}", "aggregation": aggregate,
                             "threshold": report["threshold"],
                             **{f"{metric}_{condition}": report["conditions"][condition][metric]
                                for condition in ("combined", "skilled", "clean", "density_matched")
                                for metric in ("accuracy", "f1", "FAR", "FRR", "EER", "AUC")}})
                combined = report["conditions"]["combined"]["EER"]
                if best is None or combined < best[0]:
                    best = (combined, name, report, val_scores, test_scores)

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "phase3-baseline.csv")

    print(f"\n{'model':16s} {'agg':6s} {'EER comb':>9s} {'EER skill':>10s} "
          f"{'EER random':>12s} {'AUC comb':>9s} {'EER dens.m':>14s}")
    for r in sorted(rows, key=lambda row: row["EER_combined"]):
        print(f"{r['model']:16s} {r['aggregation']:6s} {r['EER_combined']:9.3f} "
              f"{r['EER_skilled']:10.3f} {r['EER_clean']:12.3f} "
              f"{r['AUC_combined']:9.3f} {r['EER_density_matched']:14.3f}")

    _, name, report, val_scores, test_scores = best
    print_threshold_report(report)
    MEDIA_DIR.mkdir(exist_ok=True)
    threshold = pick_threshold(val_scores, val_labels)
    plot_far_frr(test_scores, test_labels, threshold, f"Baseline migliore: {name}",
                 MEDIA_DIR / "phase3-far-frr.png")
    print(f"wrote {MEDIA_DIR / 'phase3-far-frr.png'}")


if __name__ == "__main__":
    main()
