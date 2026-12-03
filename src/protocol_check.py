"""Che cosa confrontano davvero i due protocolli di cross validation.

PERCHE' ESISTE QUESTO SCRIPT
La Fase 4 ha riportato che il k-fold sulle coppie da' AUC 0,966 contro lo 0,905
del k-fold sui firmatari, e ha letto quei 6,1 punti come "la misura del data
leakage". La lettura e' sbagliata, e questo script misura perche'.

I due protocolli non differiscono solo per la sovrapposizione di immagini fra
addestramento e valutazione. Differiscono anche per **che cosa viene valutato**:
nei fold per firmatario si scartano le coppie a cavallo fra i gruppi, e le
negative casuali — che hanno due firmatari diversi — sopravvivono alla
valutazione solo se *entrambi* i firmatari cadono nel gruppo tenuto fuori.
Il risultato e' che la parte valutata dei fold per firmatario contiene molte
meno negative casuali di quella del k-fold sulle coppie.

E le negative casuali sono il caso FACILE: sui risultati di Fase 4 la stessa
Random Forest da' EER 0,009 sulle casuali e 0,133 sulle abili. Quindi il
k-fold sulle coppie calcola l'AUC su un insieme di valutazione piu' facile, e
parte del suo vantaggio non e' leakage ma composizione.

Lo script non addestra niente: conta. Le quote qui sotto si ricavano dallo
split versionato e dal campionamento delle coppie, quindi sono esatte e non
dipendono dall'ambiente oltre al generatore di numeri casuali di NumPy.

Uso:
    python -m src.protocol_check
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from src import pairs as pr
from src.models_classic import N_FOLDS, SEED, signer_folds

SPLIT = Path("data/splits/split_seed42.json")
OUT = Path("results/fase4-composizione-protocolli.csv")
RANDOM = "negativa_casuale"
POS = "positiva"


def shares(kind: np.ndarray, idx: np.ndarray) -> tuple[int, float, float]:
    """Numerosita', quota di positive, quota di casuali fra le negative."""
    k = kind[idx]
    neg = k != POS
    casuali = float((k == RANDOM).sum() / neg.sum()) if neg.sum() else 0.0
    return len(idx), float((k == POS).mean()), casuali


def main() -> None:
    split = json.loads(SPLIT.read_text())
    tr = pr.sample_training_pairs(split, seed=SEED)
    kind = np.array([p.kind for p in tr])
    sa = np.array([p.signer_a for p in tr])
    sb = np.array([p.signer_b for p in tr])
    signers = sorted({int(s) for s in split["signers"]["train"]})

    per_firmatario = signer_folds(signers, sa, sb)
    sulle_coppie = list(KFold(N_FOLDS, shuffle=True,
                              random_state=SEED).split(np.arange(len(tr))))

    rows = []
    for nome, folds in (("firmatari", per_firmatario), ("coppie", sulle_coppie)):
        for i, (a, b) in enumerate(folds):
            n_tr, pos_tr, cas_tr = shares(kind, a)
            n_te, pos_te, cas_te = shares(kind, b)
            rows.append({
                "protocollo": nome, "fold": i,
                "n_addestramento": n_tr,
                "casuali_fra_negative_addestramento": round(cas_tr, 4),
                "quota_positive_addestramento": round(pos_tr, 4),
                "n_valutazione": n_te,
                "casuali_fra_negative_valutazione": round(cas_te, 4),
                "quota_positive_valutazione": round(pos_te, 4),
            })

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"coppie di training: {len(tr)}   "
          f"casuali fra le negative, nell'insieme completo: "
          f"{(kind == RANDOM).sum() / (kind != POS).sum():.1%}\n")
    print(f"{'protocollo':12s} {'addestr.':>9s} {'casuali/neg':>12s} "
          f"{'valutate':>9s} {'casuali/neg':>12s}")
    print("-" * 60)
    for nome in ("firmatari", "coppie"):
        sel = [r for r in rows if r["protocollo"] == nome]
        ntr = np.mean([r["n_addestramento"] for r in sel])
        ctr = [r["casuali_fra_negative_addestramento"] for r in sel]
        nte = np.mean([r["n_valutazione"] for r in sel])
        cte = [r["casuali_fra_negative_valutazione"] for r in sel]
        print(f"{nome:12s} {ntr:9.0f} {np.mean(ctr):11.1%} "
              f"{nte:9.0f} {np.mean(cte):11.1%}")
        print(f"{'':12s} {'':9s} {f'({min(ctr):.1%}-{max(ctr):.1%})':>12s} "
              f"{'':9s} {f'({min(cte):.1%}-{max(cte):.1%})':>12s}")

    f_te = [r["casuali_fra_negative_valutazione"] for r in rows
            if r["protocollo"] == "firmatari"]
    c_te = [r["casuali_fra_negative_valutazione"] for r in rows
            if r["protocollo"] == "coppie"]
    f_tr = np.mean([r["n_addestramento"] for r in rows
                    if r["protocollo"] == "firmatari"])
    c_tr = np.mean([r["n_addestramento"] for r in rows
                    if r["protocollo"] == "coppie"])
    print(f"\nnella parte VALUTATA le negative casuali — il caso facile — pesano "
          f"{np.mean(c_te) / np.mean(f_te):.1f} volte tanto nel k-fold sulle coppie")
    print(f"la dimensione dell'addestramento differisce di {c_tr / f_tr:.2f}x")
    print(f"\nscritto {OUT}")


if __name__ == "__main__":
    main()
