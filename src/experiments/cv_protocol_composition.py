"""Composizione dei fold nei due protocolli di CV: per firmatario e sulle coppie.

Non addestra niente: conta dimensioni, quota di positive e quota di negative
casuali fra le negative, nella parte di addestramento e in quella valutata.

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

OUTPUT = RESULTS_DIR / "fase4-composizione-protocolli.csv"


def composition(kinds: np.ndarray, indices: np.ndarray) -> tuple[int, float, float]:
    """Numerosita', quota di positive, quota di casuali fra le negative."""
    selected = kinds[indices]
    negative = selected != POSITIVE
    random_share = float((selected == RANDOM).sum() / negative.sum()) if negative.sum() else 0.0
    return len(indices), float((selected == POSITIVE).mean()), random_share


def main() -> None:
    split = load_split()
    pairs = sample_training_pairs(split, seed=SEED)
    kinds = np.array([p.kind for p in pairs])
    signer_a = np.array([p.signer_a for p in pairs])
    signer_b = np.array([p.signer_b for p in pairs])
    signers = sorted({int(s) for s in split["signers"]["train"]})

    protocols = {"firmatari": signer_folds(signers, signer_a, signer_b),
                 "coppie": list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.arange(len(pairs))))}
    rows = []
    for protocol, folds in protocols.items():
        for i, (train, held_out) in enumerate(folds):
            n_train, positive_train, random_train = composition(kinds, train)
            n_eval, positive_eval, random_eval = composition(kinds, held_out)
            rows.append({
                "protocollo": protocol, "fold": i,
                "n_addestramento": n_train,
                "casuali_fra_negative_addestramento": round(random_train, 4),
                "quota_positive_addestramento": round(positive_train, 4),
                "n_valutazione": n_eval,
                "casuali_fra_negative_valutazione": round(random_eval, 4),
                "quota_positive_valutazione": round(positive_eval, 4),
            })
    OUTPUT.parent.mkdir(exist_ok=True)
    write_csv(rows, OUTPUT)

    print(f"training pairs: {len(pairs)}   random among negatives, whole set: "
          f"{(kinds == RANDOM).sum() / (kinds != POSITIVE).sum():.1%}")
    for protocol in protocols:
        selected = [r for r in rows if r["protocollo"] == protocol]
        print(f"{protocol:12s} train {np.mean([r['n_addestramento'] for r in selected]):6.0f} "
              f"random/neg {np.mean([r['casuali_fra_negative_addestramento'] for r in selected]):6.1%}   "
              f"evaluated {np.mean([r['n_valutazione'] for r in selected]):6.0f} "
              f"random/neg {np.mean([r['casuali_fra_negative_valutazione'] for r in selected]):6.1%}")

    def mean_of(protocol: str, column: str) -> float:
        return float(np.mean([r[column] for r in rows if r["protocollo"] == protocol]))

    print(f"\nin the evaluated part, random negatives weigh "
          f"{mean_of('coppie', 'casuali_fra_negative_valutazione') / mean_of('firmatari', 'casuali_fra_negative_valutazione'):.1f}"
          f"x as much in pair k-fold")
    print(f"training size differs by "
          f"{mean_of('coppie', 'n_addestramento') / mean_of('firmatari', 'n_addestramento'):.2f}x")


if __name__ == "__main__":
    main()
