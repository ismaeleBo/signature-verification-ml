"""Decision scores, thresholds, FAR/FRR/EER, AUC and metrics at a fixed threshold.

Convention: a high score means "same hand"; distances must be negated.
The operating threshold is chosen on validation only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.pairs import DIFF, POSITIVE, RANDOM, SAME, SKILLED

AGGREGATIONS = {
    "mean": np.mean,      # mean over the references
    "max": np.max,        # one very similar reference is enough
    "min": np.min,        # every reference must be similar
    "median": np.median,
}

VALIDATION_CONDITIONS = ("combined", "clean", "skilled", "density_matched")


def score_decisions(decisions, pair_score, aggregate: str = "mean") -> np.ndarray:
    """Aggregate `pair_score(query, reference)` over the references of each decision."""
    aggregator = AGGREGATIONS[aggregate]
    return np.array([aggregator([pair_score(d.query, r) for r in d.references])
                     for d in decisions], dtype=np.float64)


def aggregate_rows(pair_scores: np.ndarray, n_references: int, aggregate: str) -> np.ndarray:
    """Pair scores in decision order -> one score per decision."""
    aggregator = AGGREGATIONS[aggregate]
    return np.array([aggregator(row) for row in pair_scores.reshape(-1, n_references)])


def labels_of(decisions) -> np.ndarray:
    return np.array([d.label for d in decisions], dtype=int)


def kinds_of(decisions) -> np.ndarray:
    return np.array([d.kind for d in decisions], dtype=object)


def condition_masks(kinds: np.ndarray, density_gap: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Evaluation subsets.

    combined: everything. clean: positives against random negatives, i.e. only
    genuine signatures, all from the same scanning session. skilled: positives
    against forgeries. density_matched: the third of the decisions with the
    smallest ink gap between query and references.
    """
    positive = kinds == POSITIVE
    masks = {
        "combined": np.ones(len(kinds), dtype=bool),
        "clean": positive | (kinds == RANDOM),
        "skilled": positive | (kinds == SKILLED),
    }
    if density_gap is not None:
        masks["density_matched"] = density_gap <= np.quantile(density_gap, 1 / 3)
    return masks


def far_frr(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    """FAR and FRR at a threshold; accept if score >= threshold."""
    positive, negative = labels == SAME, labels == DIFF
    frr = float((scores[positive] < threshold).mean()) if positive.any() else 0.0
    far = float((scores[negative] >= threshold).mean()) if negative.any() else 0.0
    return far, frr


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Midpoints between adjacent distinct scores, plus one threshold beyond each end.

    Computed in float64: in float32 a midpoint can round onto one of its two scores
    and the 1e-9 margins vanish.
    """
    unique = np.unique(np.asarray(scores, dtype=np.float64))
    if unique.size == 1:
        return np.array([unique[0], unique[0] + 1e-9])
    midpoints = (unique[:-1] + unique[1:]) / 2.0
    return np.concatenate([[unique[0] - 1e-9], midpoints, [unique[-1] + 1e-9]])


def sweep(scores: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """FAR, FRR and HTER as the threshold varies."""
    thresholds = _candidate_thresholds(scores)
    positive = np.sort(scores[labels == SAME])
    negative = np.sort(scores[labels == DIFF])
    # searchsorted counts the scores below the threshold, i.e. the rejected ones
    frr = (np.searchsorted(positive, thresholds) / len(positive) if len(positive)
           else np.zeros(len(thresholds)))
    far = ((len(negative) - np.searchsorted(negative, thresholds)) / len(negative)
           if len(negative) else np.zeros(len(thresholds)))
    return {"threshold": thresholds, "far": far, "frr": frr, "hter": (far + frr) / 2.0}


def pick_threshold(val_scores: np.ndarray, val_labels: np.ndarray) -> float:
    """Threshold minimizing (FAR + FRR) / 2 on validation: both errors weigh the same."""
    curve = sweep(val_scores, val_labels)
    return float(curve["threshold"][int(np.argmin(curve["hter"]))])


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the threshold where it occurs."""
    curve = sweep(scores, labels)
    i = int(np.argmin(np.abs(curve["far"] - curve["frr"])))
    return float((curve["far"][i] + curve["frr"][i]) / 2.0), float(curve["threshold"][i])


def auc_roc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC as the Mann-Whitney statistic, with mid-ranks for ties."""
    positive, negative = scores[labels == SAME], scores[labels == DIFF]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    values = np.concatenate([positive, negative])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    for value in np.unique(values):
        tied = values == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return float((ranks[:positive.size].sum() - positive.size * (positive.size + 1) / 2)
                 / (positive.size * negative.size))


@dataclass
class Metrics:
    n: int
    n_same: int
    n_diff: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    far: float
    frr: float
    hter: float
    tp: int
    fp: int
    tn: int
    fn: int

    def row(self) -> dict:
        return {"n": self.n, "accuracy": round(self.accuracy, 4),
                "precision": round(self.precision, 4), "recall": round(self.recall, 4),
                "f1": round(self.f1, 4), "FAR": round(self.far, 4),
                "FRR": round(self.frr, 4), "HTER": round(self.hter, 4),
                "TP": self.tp, "FP": self.fp, "TN": self.tn, "FN": self.fn}


def metrics_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Metrics:
    predicted = (scores >= threshold).astype(int)
    tp = int(((predicted == SAME) & (labels == SAME)).sum())
    fp = int(((predicted == SAME) & (labels == DIFF)).sum())
    tn = int(((predicted == DIFF) & (labels == DIFF)).sum())
    fn = int(((predicted == DIFF) & (labels == SAME)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far, frr = far_frr(scores, labels, threshold)
    return Metrics(n=len(labels), n_same=int((labels == SAME).sum()),
                   n_diff=int((labels == DIFF).sum()),
                   accuracy=(tp + tn) / len(labels), precision=precision, recall=recall, f1=f1,
                   far=far, frr=frr, hter=(far + frr) / 2, tp=tp, fp=fp, tn=tn, fn=fn)


def threshold_report(name: str, val_scores, val_labels, test_scores, test_labels,
                     test_kinds, aggregate: str = "mean",
                     test_density_gap: np.ndarray | None = None) -> dict:
    """Metrics per condition on the evaluation set, at the threshold chosen on validation."""
    threshold = pick_threshold(val_scores, val_labels)
    out = {"model": name, "aggregation": aggregate, "threshold": round(threshold, 6),
           "conditions": {}}
    masks = condition_masks(test_kinds, test_density_gap)
    for key in VALIDATION_CONDITIONS:
        if key not in masks:
            continue
        mask = masks[key]
        row = metrics_at(test_scores[mask], test_labels[mask], threshold).row()
        row["EER"] = round(eer(test_scores[mask], test_labels[mask])[0], 4)
        row["AUC"] = round(auc_roc(test_scores[mask], test_labels[mask]), 4)
        out["conditions"][key] = row
    return out


def print_threshold_report(report: dict) -> None:
    print(f"\n{'=' * 78}\n{report['model']}  (aggregation: {report['aggregation']}, "
          f"threshold from validation: {report['threshold']})\n{'=' * 78}")
    header = (f"{'condition':16s} {'n':>5s} {'acc':>7s} {'F1':>7s} {'FAR':>7s} "
              f"{'FRR':>7s} {'EER':>7s} {'AUC':>7s}")
    print(header)
    print("-" * len(header))
    for condition, r in report["conditions"].items():
        print(f"{condition:16s} {r['n']:5d} {r['accuracy']:7.3f} {r['f1']:7.3f} "
              f"{r['FAR']:7.3f} {r['FRR']:7.3f} {r['EER']:7.3f} {r['AUC']:7.3f}")
    r = report["conditions"]["combined"]
    print("\nconfusion matrix (combined, chosen threshold):")
    print("                  predicted SAME  predicted DIFF")
    print(f"  actual SAME     {r['TP']:13d}   {r['FN']:13d}")
    print(f"  actual DIFF     {r['FP']:13d}   {r['TN']:13d}")


def validation_report(scores: np.ndarray, labels: np.ndarray, kinds: np.ndarray,
                      density_gap: np.ndarray) -> dict:
    """EER and AUC per condition, without a threshold: compares models on validation."""
    out = {}
    for condition, mask in condition_masks(kinds, density_gap).items():
        out[f"EER_{condition}"] = round(eer(scores[mask], labels[mask])[0], 4)
        out[f"AUC_{condition}"] = round(auc_roc(scores[mask], labels[mask]), 4)
    return out
