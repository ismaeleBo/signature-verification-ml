"""Split per firmatario — seconda metà della Fase 1.

La regola non negoziabile del progetto: **nessun firmatario compare in due
insiemi**. Ne segue che nessuna coppia potrà attraversare il confine, perché
le coppie si costruiranno dentro ciascun insieme (Fase 2), mai prima.

Divisione 33 / 11 / 11 sui 55 firmatari di CEDAR, con seed fissato e salvata
su file: è lo split che va citato in relazione e che rende riproducibile ogni
numero prodotto dopo.

Split di secondo livello: dentro ogni firmatario di validation e test, le 24
autentiche si dividono in riferimenti (le firme "registrate", come in un
sistema reale) e query (le firme da verificare). I firmatari di training non
ne hanno bisogno: lì si generano coppie da tutte le immagini.

Uso:
    python -m src.splits --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROC = Path("data/processed")
OUT = Path("data/splits")

N_TRAIN, N_VAL, N_TEST = 33, 11, 11
N_REFERENCES = 5          # autentiche registrate per firmatario in val/test


def load_manifest() -> list[dict]:
    with open(PROC / "manifest.csv") as fh:
        return list(csv.DictReader(fh))


def build(rows: list[dict], seed: int) -> dict:
    signers = sorted({int(r["signer"]) for r in rows})
    if len(signers) != N_TRAIN + N_VAL + N_TEST:
        raise ValueError(f"attesi {N_TRAIN+N_VAL+N_TEST} firmatari, trovati {len(signers)}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(signers)
    train = sorted(int(s) for s in perm[:N_TRAIN])
    val = sorted(int(s) for s in perm[N_TRAIN:N_TRAIN + N_VAL])
    test = sorted(int(s) for s in perm[N_TRAIN + N_VAL:])

    # indici delle immagini per firmatario ed etichetta
    by = defaultdict(lambda: {"genuine": [], "forged": []})
    for r in rows:
        by[int(r["signer"])][r["label"]].append(int(r["index"]))
    for s in by:
        for k in by[s]:
            by[s][k].sort()

    def enroll(signer_list: list[int]) -> dict:
        """Divide le autentiche in riferimenti e query. Deterministico dal seed."""
        out = {}
        for s in signer_list:
            gen = list(by[s]["genuine"])
            r2 = np.random.default_rng(seed * 1000 + s)
            idx = r2.permutation(len(gen))
            refs = sorted(gen[i] for i in idx[:N_REFERENCES])
            queries = sorted(gen[i] for i in idx[N_REFERENCES:])
            out[str(s)] = {
                "references": refs,
                "queries_genuine": queries,
                "queries_forged": list(by[s]["forged"]),
            }
        return out

    split = {
        "seed": seed,
        "n_signers": len(signers),
        "n_references_per_signer": N_REFERENCES,
        "signers": {"train": train, "val": val, "test": test},
        "train_images": {
            str(s): {"genuine": by[s]["genuine"], "forged": by[s]["forged"]}
            for s in train
        },
        "val_enrollment": enroll(val),
        "test_enrollment": enroll(test),
    }
    return split


def verify(split: dict, rows: list[dict]) -> None:
    """Le asserzioni che restano nel codice consegnato.

    Sono la prova leggibile in dieci secondi che il protocollo è corretto.
    """
    tr = set(split["signers"]["train"])
    va = set(split["signers"]["val"])
    te = set(split["signers"]["test"])

    assert not (tr & va), f"firmatari in train E val: {sorted(tr & va)}"
    assert not (tr & te), f"firmatari in train E test: {sorted(tr & te)}"
    assert not (va & te), f"firmatari in val E test: {sorted(va & te)}"
    assert tr | va | te == {int(r["signer"]) for r in rows}, "firmatari persi dallo split"
    assert (len(tr), len(va), len(te)) == (N_TRAIN, N_VAL, N_TEST), "dimensioni dello split errate"

    # nessuna immagine in due insiemi
    seen: dict[int, str] = {}
    def claim(idxs, where):
        for i in idxs:
            assert i not in seen, f"immagine {i} in {seen[i]} E {where}"
            seen[i] = where
    for s, d in split["train_images"].items():
        claim(d["genuine"], "train"); claim(d["forged"], "train")
    for key, where in (("val_enrollment", "val"), ("test_enrollment", "test")):
        for s, d in split[key].items():
            claim(d["references"], where)
            claim(d["queries_genuine"], where)
            claim(d["queries_forged"], where)
    assert len(seen) == len(rows), f"immagini coperte {len(seen)} su {len(rows)}"

    # i riferimenti non sono anche query
    for key in ("val_enrollment", "test_enrollment"):
        for s, d in split[key].items():
            assert not (set(d["references"]) & set(d["queries_genuine"])), \
                f"firmatario {s}: riferimenti usati anche come query"

    print("tutte le asserzioni passate")


def report(split: dict) -> None:
    s = split["signers"]
    print(f"\nseed {split['seed']}")
    print(f"  train {len(s['train']):3d} firmatari: {s['train']}")
    print(f"  val   {len(s['val']):3d} firmatari: {s['val']}")
    print(f"  test  {len(s['test']):3d} firmatari: {s['test']}")

    n_tr_img = sum(len(d["genuine"]) + len(d["forged"]) for d in split["train_images"].values())
    print(f"\nimmagini di training: {n_tr_img}")

    # coppie generabili nel training (formule, non generate qui: è la Fase 2)
    n = len(s["train"])
    pos = n * (24 * 23 // 2)
    neg_skilled = n * 24 * 24
    neg_random = (n * (n - 1) // 2) * 24 * 24
    print(f"coppie generabili in training:")
    print(f"  positive (aut-aut stesso firmatario)   {pos:>9,}")
    print(f"  negative abili (aut-fals stesso firm.) {neg_skilled:>9,}")
    print(f"  negative casuali (aut-aut firm. div.)  {neg_random:>9,}")

    for key, name in (("val_enrollment", "val"), ("test_enrollment", "test")):
        d = split[key]
        refs = sum(len(v["references"]) for v in d.values())
        qg = sum(len(v["queries_genuine"]) for v in d.values())
        qf = sum(len(v["queries_forged"]) for v in d.values())
        print(f"\n{name}: {refs} riferimenti, {qg} query autentiche, {qf} query falsificate")
        print(f"      -> {qg + qf} decisioni, {(qg + qf) * split['n_references_per_signer']} confronti a coppie")


def main() -> None:
    ap = argparse.ArgumentParser(description="Split per firmatario (Fase 1)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = load_manifest()
    split = build(rows, a.seed)
    verify(split, rows)
    report(split)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"split_seed{a.seed}.json"
    with open(path, "w") as fh:
        json.dump(split, fh, indent=1)
    print(f"\nscritto {path}")


if __name__ == "__main__":
    main()
