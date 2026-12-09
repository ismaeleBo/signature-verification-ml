"""Punteggi per decisione, soglie, FAR/FRR/EER, AUC e metriche a soglia fissata.

Convenzione: un punteggio alto significa "stessa mano"; le distanze vanno negate.
La soglia operativa si sceglie solo su validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAME, DIFF = 1, 0
POSITIVE, SKILLED, RANDOM = "positiva", "negativa_abile", "negativa_casuale"

AGGREGATIONS = {
    "mean": np.mean,      # media dei confronti con i riferimenti
    "max": np.max,        # basta un riferimento molto simile
    "min": np.min,        # devono somigliare tutti
    "median": np.median,
}

# Nomi delle condizioni come compaiono nei CSV di validation.
VALIDATION_CONDITIONS = ("combinata", "pulita", "abili", "densita_appaiata")


def score_decisions(decisions, pair_score, aggregate: str = "mean") -> np.ndarray:
    """Aggrega `pair_score(a, b)` sui riferimenti di ogni decisione."""
    agg = AGGREGATIONS[aggregate]
    return np.array([agg([pair_score(d.query, r) for r in d.references])
                     for d in decisions], dtype=np.float64)


def aggregate_rows(pair_scores: np.ndarray, n_references: int, aggregate: str) -> np.ndarray:
    """Punteggi di coppia in ordine di decisione -> un punteggio per decisione."""
    agg = AGGREGATIONS[aggregate]
    return np.array([agg(row) for row in pair_scores.reshape(-1, n_references)])


def labels_of(decisions) -> np.ndarray:
    return np.array([d.label for d in decisions], dtype=int)


def kinds_of(decisions) -> np.ndarray:
    return np.array([d.kind for d in decisions], dtype=object)


def condition_masks(kinds: np.ndarray, density_gap: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Sottoinsiemi di valutazione.

    combinata: tutto. pulita: positive contro negative casuali, cioe' solo
    autentiche, tutte della stessa sessione di scansione. abili: positive
    contro falsificazioni. densita_appaiata: il terzo delle decisioni con il
    minor divario di inchiostro fra query e riferimenti.
    """
    positive = kinds == POSITIVE
    masks = {
        "combinata": np.ones(len(kinds), dtype=bool),
        "pulita": positive | (kinds == RANDOM),
        "abili": positive | (kinds == SKILLED),
    }
    if density_gap is not None:
        masks["densita_appaiata"] = density_gap <= np.quantile(density_gap, 1 / 3)
    return masks


def far_frr(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    """FAR e FRR a una soglia; si accetta se punteggio >= soglia."""
    positive, negative = labels == SAME, labels == DIFF
    frr = float((scores[positive] < threshold).mean()) if positive.any() else 0.0
    far = float((scores[negative] >= threshold).mean()) if negative.any() else 0.0
    return far, frr


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(scores)
    if unique.size == 1:
        return np.array([unique[0], unique[0] + 1e-9])
    midpoints = (unique[:-1] + unique[1:]) / 2.0
    return np.concatenate([[unique[0] - 1e-9], midpoints, [unique[-1] + 1e-9]])


def sweep(scores: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """FAR, FRR e HTER al variare della soglia."""
    thresholds = _candidate_thresholds(scores)
    positive = np.sort(scores[labels == SAME])
    negative = np.sort(scores[labels == DIFF])
    # searchsorted conta i punteggi sotto la soglia, cioe' i rifiutati
    frr = (np.searchsorted(positive, thresholds) / len(positive) if len(positive)
           else np.zeros(len(thresholds)))
    far = ((len(negative) - np.searchsorted(negative, thresholds)) / len(negative)
           if len(negative) else np.zeros(len(thresholds)))
    return {"threshold": thresholds, "far": far, "frr": frr, "hter": (far + frr) / 2.0}


def pick_threshold(val_scores: np.ndarray, val_labels: np.ndarray) -> float:
    """Soglia che minimizza (FAR + FRR) / 2 su validation: i due errori pesano uguale."""
    curve = sweep(val_scores, val_labels)
    return float(curve["threshold"][int(np.argmin(curve["hter"]))])


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Equal error rate e soglia a cui si verifica."""
    curve = sweep(scores, labels)
    i = int(np.argmin(np.abs(curve["far"] - curve["frr"])))
    return float((curve["far"][i] + curve["frr"][i]) / 2.0), float(curve["threshold"][i])


def auc_roc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC come statistica di Mann-Whitney, con la media dei ranghi per i pareggi."""
    positive, negative = scores[labels == SAME], scores[labels == DIFF]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    values = np.concatenate([positive, negative])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    for v in np.unique(values):
        tied = values == v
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


# Nomi delle condizioni nei CSV della valutazione a soglia (fase3-baseline.csv).
_TEST_CONDITION_NAMES = {"combinata": "combinata", "pulita": "solo_casuali",
                         "abili": "solo_abili", "densita_appaiata": "densita_appaiata"}


def threshold_report(name: str, val_scores, val_labels, test_scores, test_labels,
                     test_kinds, aggregate: str = "mean",
                     test_density_gap: np.ndarray | None = None) -> dict:
    """Metriche per condizione sull'insieme di valutazione, con la soglia scelta su validation."""
    threshold = pick_threshold(val_scores, val_labels)
    out = {"modello": name, "aggregazione": aggregate, "soglia": round(threshold, 6),
           "condizioni": {}}
    masks = condition_masks(test_kinds, test_density_gap)
    for key in ("combinata", "pulita", "abili", "densita_appaiata"):
        if key not in masks:
            continue
        mask = masks[key]
        row = metrics_at(test_scores[mask], test_labels[mask], threshold).row()
        row["EER"] = round(eer(test_scores[mask], test_labels[mask])[0], 4)
        row["AUC"] = round(auc_roc(test_scores[mask], test_labels[mask]), 4)
        out["condizioni"][_TEST_CONDITION_NAMES[key]] = row
    return out


def print_threshold_report(report: dict) -> None:
    print(f"\n{'=' * 78}\n{report['modello']}  (aggregation: {report['aggregazione']}, "
          f"threshold from validation: {report['soglia']})\n{'=' * 78}")
    header = (f"{'condition':16s} {'n':>5s} {'acc':>7s} {'F1':>7s} {'FAR':>7s} "
              f"{'FRR':>7s} {'EER':>7s} {'AUC':>7s}")
    print(header)
    print("-" * len(header))
    for condition, r in report["condizioni"].items():
        print(f"{condition:16s} {r['n']:5d} {r['accuracy']:7.3f} {r['f1']:7.3f} "
              f"{r['FAR']:7.3f} {r['FRR']:7.3f} {r['EER']:7.3f} {r['AUC']:7.3f}")
    r = report["condizioni"]["combinata"]
    print("\nconfusion matrix (combined, chosen threshold):")
    print("                  predicted SAME  predicted DIFF")
    print(f"  actual SAME     {r['TP']:13d}   {r['FN']:13d}")
    print(f"  actual DIFF     {r['FP']:13d}   {r['TN']:13d}")


def validation_report(scores: np.ndarray, labels: np.ndarray, kinds: np.ndarray,
                      density_gap: np.ndarray) -> dict:
    """EER e AUC per condizione, senza soglia: serve a confrontare modelli su validation."""
    out = {}
    for condition, mask in condition_masks(kinds, density_gap).items():
        out[f"EER_{condition}"] = round(eer(scores[mask], labels[mask])[0], 4)
        out[f"AUC_{condition}"] = round(auc_roc(scores[mask], labels[mask]), 4)
    return out
