"""Generazione delle coppie — Fase 2.

La fase piu' corta del progetto e la piu' importante: e' qui che si decide
se i risultati avranno significato.

LA REGOLA. Le coppie si costruiscono **dentro** un insieme di firmatari gia'
separato, mai prima dello split. Se si generano tutte le coppie e poi si
divide a caso, la stessa immagine finisce in train e in test, l'accuratezza
va vicino al 100% e il risultato non vale niente. Le asserzioni in
`verify()` esistono per intercettare esattamente questo, e restano nel
codice consegnato.

TRE TIPI DI COPPIA

  positiva          due autentiche dello stesso firmatario      -> stessa mano
  negativa abile    un'autentica e una falsificazione dello
                    stesso firmatario                           -> mano diversa
  negativa casuale  autentiche di due firmatari diversi         -> mano diversa

La distinzione fra negative abili e casuali e' quella usata in letteratura:
le casuali sono il caso facile, le abili quello difficile. Vanno valutate
separatamente, altrimenti un numero solo nasconde quale dei due problemi il
modello sta risolvendo.

TRAINING contro VALUTAZIONE

In training l'unita' e' la coppia e si campiona per bilanciare.
In validation e test l'unita' e' la **decisione**: una firma in questione,
un'identita' dichiarata, e i riferimenti registrati di quell'identita'. E'
come funziona il caso d'uso reale, dove l'identita' e' un input e non
qualcosa da indovinare. Ogni decisione aggrega i punteggi contro i
riferimenti.

SIMMETRIA

Le coppie autentica-autentica sono memorizzate in ordine canonico (indice
minore per primo): (a, b) e (b, a) sono la stessa coppia e vanno contate una
volta sola. La rappresentazione |f_a - f_b| rende comunque la decisione
indipendente dall'ordine.

Uso:
    python -m src.pairs --split data/splits/split_seed42.json
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

SAME, DIFF = 1, 0           # etichetta della coppia: stessa mano / mano diversa

POSITIVE = "positiva"
SKILLED = "negativa_abile"
RANDOM = "negativa_casuale"


@dataclass(frozen=True)
class Pair:
    a: int                  # indice immagine nel manifest
    b: int
    label: int              # SAME | DIFF
    kind: str               # POSITIVE | SKILLED | RANDOM
    signer_a: int
    signer_b: int


@dataclass
class Decision:
    """Una decisione di verifica: una query contro i riferimenti registrati."""
    query: int
    claimed_signer: int     # l'identita' DICHIARATA, non quella vera
    true_signer: int
    references: tuple[int, ...]
    label: int              # SAME se la query e' autentica di claimed_signer
    kind: str


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------

def all_training_pairs(split: dict) -> dict[str, list[Pair]]:
    """Tutte le coppie generabili dai soli firmatari di training.

    Non campiona: enumera. Il campionamento e' una scelta separata, fatta da
    `sample_training_pairs`, cosi' i conteggi teorici restano verificabili.
    """
    imgs = split["train_images"]
    signers = sorted(int(s) for s in imgs)

    pos: list[Pair] = []
    skilled: list[Pair] = []
    for s in signers:
        gen = imgs[str(s)]["genuine"]
        forg = imgs[str(s)]["forged"]
        for a, b in combinations(sorted(gen), 2):      # ordine canonico
            pos.append(Pair(a, b, SAME, POSITIVE, s, s))
        for g in gen:
            for f in forg:
                skilled.append(Pair(g, f, DIFF, SKILLED, s, s))

    rnd: list[Pair] = []
    for s1, s2 in combinations(signers, 2):
        for a in imgs[str(s1)]["genuine"]:
            for b in imgs[str(s2)]["genuine"]:
                rnd.append(Pair(a, b, DIFF, RANDOM, s1, s2))

    return {POSITIVE: pos, SKILLED: skilled, RANDOM: rnd}


def sample_training_pairs(split: dict, seed: int = 42, n_pairs: int | None = None,
                          skilled_share: float = 0.5) -> list[Pair]:
    """Insieme di training bilanciato 1:1 fra stessa mano e mano diversa.

    `n_pairs` e' il numero totale di coppie e controlla direttamente il costo
    di addestramento: e' l'iperparametro da muovere se la CNN e' lenta.
    None significa "tutte le positive disponibili, e altrettante negative".

    `skilled_share` divide le negative fra abili e casuali. Il default 0.5
    espone il modello a entrambi i casi senza privilegiarne uno.
    """
    return sample_from_pools(all_training_pairs(split), seed, n_pairs, skilled_share)


def sample_from_pools(pools: dict[str, list[Pair]], seed: int = 42,
                      n_pairs: int | None = None, skilled_share: float = 0.5) -> list[Pair]:
    """Campiona da pool già costruiti per lo split, riutilizzabili fra epoche."""
    rng = np.random.default_rng(seed)

    n_half = len(pools[POSITIVE]) if n_pairs is None else n_pairs // 2
    n_half = min(n_half, len(pools[POSITIVE]))
    n_skilled = min(int(round(n_half * skilled_share)), len(pools[SKILLED]))
    n_random = min(n_half - n_skilled, len(pools[RANDOM]))

    def take(pool: list[Pair], k: int) -> list[Pair]:
        if k >= len(pool):
            return list(pool)
        idx = rng.choice(len(pool), size=k, replace=False)
        return [pool[i] for i in idx]

    out = take(pools[POSITIVE], n_half) + take(pools[SKILLED], n_skilled) + take(pools[RANDOM], n_random)
    rng.shuffle(out)
    return out


# --------------------------------------------------------------------------
# validation e test
# --------------------------------------------------------------------------

def eval_decisions(split: dict, which: str, seed: int = 42,
                   n_random: int | None = None) -> list[Decision]:
    """Decisioni di verifica per validation o test.

    Per ogni firmatario registrato S:
      - le sue query autentiche contro i riferimenti di S   -> SAME
      - le sue query falsificate contro i riferimenti di S  -> DIFF, abile
      - query autentiche di ALTRI firmatari contro i rif. di S -> DIFF, casuale

    Il terzo gruppo e' il caso facile: una firma di un'altra persona
    presentata come se fosse di S. Viene campionato per avere un numero di
    negative casuali confrontabile con quello delle abili, cosi' le tre
    condizioni si possono mettere nella stessa tabella.
    """
    key = {"val": "val_enrollment", "test": "test_enrollment"}[which]
    enr = split[key]
    signers = sorted(int(s) for s in enr)
    rng = np.random.default_rng(seed + (0 if which == "val" else 1))

    out: list[Decision] = []
    for s in signers:
        refs = tuple(enr[str(s)]["references"])
        for q in enr[str(s)]["queries_genuine"]:
            out.append(Decision(q, s, s, refs, SAME, POSITIVE))
        for q in enr[str(s)]["queries_forged"]:
            out.append(Decision(q, s, s, refs, DIFF, SKILLED))

    n_skilled = sum(1 for d in out if d.kind == SKILLED)
    target = n_skilled if n_random is None else n_random

    pool: list[Decision] = []
    for s in signers:
        refs = tuple(enr[str(s)]["references"])
        for other in signers:
            if other == s:
                continue
            for q in enr[str(other)]["queries_genuine"]:
                pool.append(Decision(q, s, other, refs, DIFF, RANDOM))

    take = min(target, len(pool))
    idx = rng.choice(len(pool), size=take, replace=False)
    out.extend(pool[i] for i in idx)
    return out


def decisions_to_pairs(decisions: list[Decision]) -> list[Pair]:
    """Espande le decisioni nei confronti elementari query-riferimento."""
    out = []
    for d in decisions:
        for r in d.references:
            out.append(Pair(d.query, r, d.label, d.kind, d.true_signer, d.claimed_signer))
    return out


# --------------------------------------------------------------------------
# il controllo: come NON si fa (esperimento E1)
# --------------------------------------------------------------------------

def leaky_pairs(split: dict, seed: int = 42, n_pairs: int = 20000
                ) -> tuple[list[Pair], list[Pair]]:
    """Lo split SBAGLIATO, generato apposta per l'esperimento E1.

    Costruisce le coppie su TUTTI i firmatari e poi divide a caso le coppie,
    invece di dividere i firmatari. La stessa immagine finisce in entrambi
    gli insiemi. Il divario di prestazioni rispetto al protocollo corretto e'
    la misura del data leakage, ed e' il risultato piu' importante del
    progetto.

    Questa funzione non va usata per addestrare il modello finale.
    """
    merged = {"train_images": {}}
    for s, d in split["train_images"].items():
        merged["train_images"][s] = d
    for key in ("val_enrollment", "test_enrollment"):
        for s, d in split[key].items():
            merged["train_images"][s] = {
                "genuine": sorted(d["references"] + d["queries_genuine"]),
                "forged": sorted(d["queries_forged"]),
            }

    pairs = sample_training_pairs(merged, seed=seed, n_pairs=n_pairs)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pairs))
    cut = int(len(pairs) * 0.8)
    return [pairs[i] for i in perm[:cut]], [pairs[i] for i in perm[cut:]]


# --------------------------------------------------------------------------
# asserzioni
# --------------------------------------------------------------------------

def signer_sets(split: dict) -> dict[str, set[int]]:
    return {k: set(v) for k, v in split["signers"].items()}


def images_of(split: dict) -> dict[str, set[int]]:
    """Immagini appartenenti a ciascun insieme."""
    out = {"train": set(), "val": set(), "test": set()}
    for s, d in split["train_images"].items():
        out["train"] |= set(d["genuine"]) | set(d["forged"])
    for key, name in (("val_enrollment", "val"), ("test_enrollment", "test")):
        for s, d in split[key].items():
            out[name] |= set(d["references"]) | set(d["queries_genuine"]) | set(d["queries_forged"])
    return out


def verify(split: dict, train: list[Pair], val: list[Decision], test: list[Decision]) -> None:
    """Le asserzioni che restano nel codice consegnato.

    Sono la prova, leggibile dal docente in dieci secondi, che nessuna coppia
    attraversa il confine fra gli insiemi.
    """
    sg = signer_sets(split)
    im = images_of(split)

    assert not (sg["train"] & sg["val"]), "firmatari in train E val"
    assert not (sg["train"] & sg["test"]), "firmatari in train E test"
    assert not (sg["val"] & sg["test"]), "firmatari in val E test"
    assert not (im["train"] & im["val"]), "immagini in train E val"
    assert not (im["train"] & im["test"]), "immagini in train E test"
    assert not (im["val"] & im["test"]), "immagini in val E test"

    # ogni coppia di training sta dentro il training, su entrambi i membri
    for p in train:
        assert p.a in im["train"] and p.b in im["train"], \
            f"coppia di training con un membro fuori: {p}"
        assert p.signer_a in sg["train"] and p.signer_b in sg["train"], \
            f"coppia di training con un firmatario fuori: {p}"

    # coerenza fra tipo ed etichetta
    for p in train:
        if p.kind == POSITIVE:
            assert p.label == SAME and p.signer_a == p.signer_b and p.a < p.b
        else:
            assert p.label == DIFF
            if p.kind == RANDOM:
                assert p.signer_a != p.signer_b
            else:
                assert p.signer_a == p.signer_b

    # le decisioni non escono dal proprio insieme
    for name, ds in (("val", val), ("test", test)):
        for d in ds:
            assert d.query in im[name], f"{name}: query fuori insieme"
            assert all(r in im[name] for r in d.references), f"{name}: riferimento fuori insieme"
            assert d.claimed_signer in sg[name], f"{name}: identita' dichiarata fuori insieme"
            assert (d.label == SAME) == (d.true_signer == d.claimed_signer and d.kind == POSITIVE)
            assert d.query not in d.references, f"{name}: query usata anche come riferimento"

    # nessuna coppia di training duplicata
    seen = {(p.a, p.b) for p in train}
    assert len(seen) == len(train), f"coppie duplicate: {len(train) - len(seen)}"

    print("tutte le asserzioni passate")


# --------------------------------------------------------------------------

def report(split: dict, pools: dict[str, list[Pair]], train: list[Pair],
           val: list[Decision], test: list[Decision]) -> list[dict]:
    n = len(split["signers"]["train"])
    expected = {
        POSITIVE: n * (24 * 23 // 2),
        SKILLED: n * 24 * 24,
        RANDOM: (n * (n - 1) // 2) * 24 * 24,
    }
    print(f"\nCOPPIE GENERABILI NEI {n} FIRMATARI DI TRAINING")
    print(f"{'tipo':20s} {'enumerate':>12s} {'formula':>12s}")
    for k in (POSITIVE, SKILLED, RANDOM):
        got, exp = len(pools[k]), expected[k]
        flag = "ok" if got == exp else "DIVERSO"
        print(f"{k:20s} {got:12,d} {exp:12,d}  {flag}")
        assert got == exp, f"{k}: enumerate {got}, formula {exp}"

    from collections import Counter
    c = Counter(p.kind for p in train)
    print(f"\nINSIEME DI TRAINING CAMPIONATO: {len(train):,} coppie")
    for k in (POSITIVE, SKILLED, RANDOM):
        print(f"  {k:20s} {c[k]:7,d}")
    same = sum(1 for p in train if p.label == SAME)
    print(f"  bilanciamento        stessa mano {same:,} / mano diversa {len(train)-same:,}")

    rows = []
    for name, ds in (("val", val), ("test", test)):
        c = Counter(d.kind for d in ds)
        npairs = sum(len(d.references) for d in ds)
        print(f"\n{name.upper()}: {len(ds):,} decisioni, {npairs:,} confronti a coppie")
        for k in (POSITIVE, SKILLED, RANDOM):
            print(f"  {k:20s} {c[k]:7,d} decisioni")
        rows.append({"insieme": name, "decisioni": len(ds), "confronti": npairs,
                     **{k: c[k] for k in (POSITIVE, SKILLED, RANDOM)}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Generazione delle coppie (Fase 2)")
    ap.add_argument("--split", type=Path, default=Path("data/splits/split_seed42.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-pairs", type=int, default=None,
                    help="coppie totali di training; default: tutte le positive x2")
    a = ap.parse_args()

    split = json.loads(a.split.read_text())
    pools = all_training_pairs(split)
    train = sample_from_pools(pools, seed=a.seed, n_pairs=a.n_pairs)
    val = eval_decisions(split, "val", seed=a.seed)
    test = eval_decisions(split, "test", seed=a.seed)

    verify(split, train, val, test)
    rows = report(split, pools, train, val, test)

    out = Path("results/conteggi-coppie.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nscritto {out}")


if __name__ == "__main__":
    main()
