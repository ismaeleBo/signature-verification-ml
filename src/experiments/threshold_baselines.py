"""Baseline senza apprendimento: distanza fra due immagini e soglia scelta su validation.

Tre distanze (MAD, IoU, divario di inchiostro) sulle varianti binaria e grigia,
tre aggregazioni. Valutazione sul test: sono i numeri gia' pubblicati della Fase 3.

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
    """Immagini float32 in [0, 1]; `variant` e' 'bin' o 'gray'."""
    return np.load(PROCESSED_DIR / f"images_{variant}.npy").astype(np.float32) / 255.0


def make_scorers(images: np.ndarray) -> dict:
    """Punteggi di coppia, alto = simile: le distanze sono negate."""
    flat = images.reshape(len(images), -1)
    ink = flat.mean(axis=1)

    def mad(a: int, b: int) -> float:
        return -float(np.abs(flat[a] - flat[b]).mean())

    def iou(a: int, b: int) -> float:
        x, y = flat[a] > 0.5, flat[b] > 0.5
        union = np.logical_or(x, y).sum()
        return float(np.logical_and(x, y).sum() / union) if union else 0.0

    def ink_gap(a: int, b: int) -> float:
        return -float(abs(ink[a] - ink[b]))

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
                continue                          # IoU ha senso solo sulle binarie
            for aggregate in ("mean", "max", "min"):
                name = f"{distance} su {variant} ({aggregate})"
                val_scores = score_decisions(val, scorer, aggregate)
                test_scores = score_decisions(test, scorer, aggregate)
                report = threshold_report(name, val_scores, val_labels, test_scores, test_labels,
                                          test_kinds, aggregate=aggregate, test_density_gap=test_gap)
                rows.append({"modello": f"{distance}_{variant}", "aggregazione": aggregate,
                             "soglia": report["soglia"],
                             **{f"{k}_{c}": report["condizioni"][c][k]
                                for c in ("combinata", "solo_abili", "solo_casuali", "densita_appaiata")
                                for k in ("accuracy", "f1", "FAR", "FRR", "EER", "AUC")}})
                combined = report["condizioni"]["combinata"]["EER"]
                if best is None or combined < best[0]:
                    best = (combined, name, report, val_scores, test_scores)

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "fase3-baseline.csv")

    print(f"\n{'model':16s} {'agg':6s} {'EER comb':>9s} {'EER skill':>10s} "
          f"{'EER random':>12s} {'AUC comb':>9s} {'EER dens.m':>14s}")
    for r in sorted(rows, key=lambda x: x["EER_combinata"]):
        print(f"{r['modello']:16s} {r['aggregazione']:6s} {r['EER_combinata']:9.3f} "
              f"{r['EER_solo_abili']:10.3f} {r['EER_solo_casuali']:12.3f} "
              f"{r['AUC_combinata']:9.3f} {r['EER_densita_appaiata']:14.3f}")

    _, name, report, val_scores, test_scores = best
    print_threshold_report(report)
    MEDIA_DIR.mkdir(exist_ok=True)
    threshold = pick_threshold(val_scores, val_labels)
    plot_far_frr(test_scores, test_labels, threshold, f"Baseline migliore: {name}",
                 MEDIA_DIR / "fase3-far-frr.png")
    print(f"wrote {MEDIA_DIR / 'fase3-far-frr.png'}")


if __name__ == "__main__":
    main()
