"""Paired cluster bootstrap of the EER difference between two systems."""
from __future__ import annotations

import numpy as np

from src.evaluation.metrics import eer

NOT_SIGNIFICANT = "not significant"


def bootstrap_eer_diff(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray,
                       groups: np.ndarray, mask: np.ndarray | None = None,
                       n_boot: int = 2000, seed: int = 42) -> dict:
    """EER of A with a 95% interval, and the difference A - B with its interval.

    Groups (the claimed signer) are resampled, not decisions, and A and B are
    evaluated on the same replicates. Replicates with a single class are dropped.
    """
    if mask is not None:
        scores_a, scores_b, labels, groups = (x[mask] for x in (scores_a, scores_b, labels, groups))
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique_groups}
    eer_a, diffs = [], []
    for _ in range(n_boot):
        picked = np.concatenate([members[g] for g in rng.choice(unique_groups, size=len(unique_groups),
                                                                replace=True)])
        y = labels[picked]
        if y.min() == y.max():
            continue
        a, b = eer(scores_a[picked], y)[0], eer(scores_b[picked], y)[0]
        eer_a.append(a)
        diffs.append(a - b)
    eer_a, diffs = np.array(eer_a), np.array(diffs)
    return {"EER": round(eer(scores_a, labels)[0], 4),
            "EER_ic95": [round(float(np.quantile(eer_a, .025)), 4),
                         round(float(np.quantile(eer_a, .975)), 4)],
            "diff": round(eer(scores_a, labels)[0] - eer(scores_b, labels)[0], 4),
            "diff_ic95": [round(float(np.quantile(diffs, .025)), 4),
                          round(float(np.quantile(diffs, .975)), 4)],
            "p_not_better": round(float((diffs >= 0).mean()), 4)}


def outcome(ci: list[float], a_lower: str, b_lower: str) -> str:
    """Label of an interval on A - B: which system has the lower EER, if the interval says so."""
    if ci[1] < 0:
        return a_lower
    if ci[0] > 0:
        return b_lower
    return NOT_SIGNIFICANT
