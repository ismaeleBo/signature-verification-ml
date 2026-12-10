"""Fold composition under the two CV protocols: by signer and by pair.

Trains nothing: counts sizes, the share of positives and the share of random
negatives among negatives, in the training part and in the evaluated part.

    python -m src.experiments.cv_protocol_composition
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from src.config import RESULTS_DIR, SEED
from src.data.pairs import POSITIVE, RANDOM, sample_training_pairs
from src.data.splits import load_split
from src.models.classic import N_FOLDS, signer_folds
from src.tables import write_csv

OUTPUT = RESULTS_DIR / "phase4-protocol-composition.csv"


def composition(kinds: np.ndarray, indices: np.ndarray) -> tuple[int, float, float]:
    """Size, share of positives, share of random negatives among negatives."""
    selected = kinds[indices]
    negative = selected != POSITIVE
    random_share = float((selected == RANDOM).sum() / negative.sum()) if negative.sum() else 0.0
    return len(indices), float((selected == POSITIVE).mean()), random_share


def main() -> None:
    split = load_split()
    pairs = sample_training_pairs(split, seed=SEED)
    kinds = np.array([p.kind for p in pairs])
    left_signers = np.array([p.left_signer for p in pairs])
    right_signers = np.array([p.right_signer for p in pairs])
    signers = sorted({int(s) for s in split["signers"]["train"]})

    protocols = {"signers": signer_folds(signers, left_signers, right_signers),
                 "pairs": list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.arange(len(pairs))))}
    rows = []
    for protocol, folds in protocols.items():
        for i, (train, held_out) in enumerate(folds):
            n_train, positive_train, random_train = composition(kinds, train)
            n_eval, positive_eval, random_eval = composition(kinds, held_out)
            rows.append({
                "protocol": protocol, "fold": i,
                "n_train": n_train,
                "random_share_train": round(random_train, 4),
                "positive_share_train": round(positive_train, 4),
                "n_eval": n_eval,
                "random_share_eval": round(random_eval, 4),
                "positive_share_eval": round(positive_eval, 4),
            })
    OUTPUT.parent.mkdir(exist_ok=True)
    write_csv(rows, OUTPUT)

    print(f"training pairs: {len(pairs)}   random among negatives, whole set: "
          f"{(kinds == RANDOM).sum() / (kinds != POSITIVE).sum():.1%}")
    for protocol in protocols:
        selected = [r for r in rows if r["protocol"] == protocol]
        print(f"{protocol:12s} train {np.mean([r['n_train'] for r in selected]):6.0f} "
              f"random/neg {np.mean([r['random_share_train'] for r in selected]):6.1%}   "
              f"evaluated {np.mean([r['n_eval'] for r in selected]):6.0f} "
              f"random/neg {np.mean([r['random_share_eval'] for r in selected]):6.1%}")

    def mean_of(protocol: str, column: str) -> float:
        return float(np.mean([r[column] for r in rows if r["protocol"] == protocol]))

    print(f"\nin the evaluated part, random negatives weigh "
          f"{mean_of('pairs', 'random_share_eval') / mean_of('signers', 'random_share_eval'):.1f}"
          f"x as much in pair k-fold")
    print(f"training size differs by "
          f"{mean_of('pairs', 'n_train') / mean_of('signers', 'n_train'):.2f}x")


if __name__ == "__main__":
    main()
