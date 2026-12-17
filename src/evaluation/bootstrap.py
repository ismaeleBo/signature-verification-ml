"""Paired cluster bootstrap of the EER difference between two systems."""
from __future__ import annotations

import numpy as np

from src.evaluation.metrics import eer

NOT_SIGNIFICANT = "not significant"


def bootstrap_eer_diff(scores: np.ndarray, reference_scores: np.ndarray, labels: np.ndarray,
                       groups: np.ndarray, mask: np.ndarray | None = None,
                       n_boot: int = 2000, seed: int = 42) -> dict:
    """EER of `scores` with a 95% interval, and the difference from `reference_scores` with its interval.

    Groups (the claimed signer) are resampled, not decisions, and both systems
    are evaluated on the same replicates. Replicates with a single class are dropped.
    """
    if mask is not None:
        scores, reference_scores, labels, groups = (
            values[mask] for values in (scores, reference_scores, labels, groups))
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    members = {group: np.flatnonzero(groups == group) for group in unique_groups}
    replicate_eers, diffs = [], []
    for _ in range(n_boot):
        drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        picked = np.concatenate([members[group] for group in drawn])
        replicate_labels = labels[picked]
        if replicate_labels.min() == replicate_labels.max():
            continue
        system_eer = eer(scores[picked], replicate_labels)[0]
        reference_eer = eer(reference_scores[picked], replicate_labels)[0]
        replicate_eers.append(system_eer)
        diffs.append(system_eer - reference_eer)
    replicate_eers, diffs = np.array(replicate_eers), np.array(diffs)
    return {"EER": round(eer(scores, labels)[0], 4),
            "EER_ci95": [round(float(np.quantile(replicate_eers, .025)), 4),
                         round(float(np.quantile(replicate_eers, .975)), 4)],
            "diff": round(eer(scores, labels)[0] - eer(reference_scores, labels)[0], 4),
            "diff_ci95": [round(float(np.quantile(diffs, .025)), 4),
                          round(float(np.quantile(diffs, .975)), 4)],
            "p_not_better": round(float((diffs >= 0).mean()), 4)}


def outcome(ci: list[float], system_lower: str, reference_lower: str) -> str:
    """Label of an interval on system - reference: which has the lower EER, if the interval says so."""
    if ci[1] < 0:
        return system_lower
    if ci[0] > 0:
        return reference_lower
    return NOT_SIGNIFICANT
