"""Coppie di training e decisioni di verifica, costruite dentro ciascun insieme.

Tipi di coppia: positiva (due autentiche dello stesso firmatario), negativa
abile (autentica contro falsificazione dello stesso firmatario), negativa
casuale (autentiche di due firmatari diversi). I valori stringa compaiono nei
CSV e restano in italiano.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

SAME, DIFF = 1, 0           # stessa mano / mano diversa

POSITIVE = "positiva"
SKILLED = "negativa_abile"
RANDOM = "negativa_casuale"


@dataclass(frozen=True)
class Pair:
    a: int                  # indice dell'immagine nel manifest
    b: int
    label: int              # SAME | DIFF
    kind: str               # POSITIVE | SKILLED | RANDOM
    signer_a: int
    signer_b: int


@dataclass
class Decision:
    """Una query confrontata con i riferimenti dell'identita' dichiarata."""
    query: int
    claimed_signer: int
    true_signer: int
    references: tuple[int, ...]
    label: int              # SAME se la query e' un'autentica del firmatario dichiarato
    kind: str


def all_training_pairs(split: dict) -> dict[str, list[Pair]]:
    """Tutte le coppie dei firmatari di training, per tipo; le positive in ordine canonico a < b."""
    images = split["train_images"]
    signers = sorted(int(s) for s in images)

    positive: list[Pair] = []
    skilled: list[Pair] = []
    for s in signers:
        genuine = images[str(s)]["genuine"]
        forged = images[str(s)]["forged"]
        for a, b in combinations(sorted(genuine), 2):
            positive.append(Pair(a, b, SAME, POSITIVE, s, s))
        for g in genuine:
            for f in forged:
                skilled.append(Pair(g, f, DIFF, SKILLED, s, s))

    random_pairs: list[Pair] = []
    for s1, s2 in combinations(signers, 2):
        for a in images[str(s1)]["genuine"]:
            for b in images[str(s2)]["genuine"]:
                random_pairs.append(Pair(a, b, DIFF, RANDOM, s1, s2))

    return {POSITIVE: positive, SKILLED: skilled, RANDOM: random_pairs}


def sample_training_pairs(split: dict, seed: int = 42, n_pairs: int | None = None,
                          skilled_share: float = 0.5) -> list[Pair]:
    """Coppie bilanciate 1:1 fra stessa mano e mano diversa."""
    return sample_from_pools(all_training_pairs(split), seed, n_pairs, skilled_share)


def sample_from_pools(pools: dict[str, list[Pair]], seed: int = 42,
                      n_pairs: int | None = None, skilled_share: float = 0.5) -> list[Pair]:
    """Campiona da pool gia' costruiti; `n_pairs=None` usa tutte le positive e altrettante negative."""
    rng = np.random.default_rng(seed)

    n_half = len(pools[POSITIVE]) if n_pairs is None else n_pairs // 2
    n_half = min(n_half, len(pools[POSITIVE]))
    n_skilled = min(int(round(n_half * skilled_share)), len(pools[SKILLED]))
    n_random = min(n_half - n_skilled, len(pools[RANDOM]))

    def take(pool: list[Pair], k: int) -> list[Pair]:
        if k >= len(pool):
            return list(pool)
        picked = rng.choice(len(pool), size=k, replace=False)
        return [pool[i] for i in picked]

    out = take(pools[POSITIVE], n_half) + take(pools[SKILLED], n_skilled) + take(pools[RANDOM], n_random)
    rng.shuffle(out)
    return out


def pair_arrays(pairs: list[Pair]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, etichetta float32) come array, nell'ordine delle coppie."""
    return (np.array([p.a for p in pairs]), np.array([p.b for p in pairs]),
            np.array([p.label for p in pairs], dtype=np.float32))


def eval_decisions(split: dict, which: str, seed: int = 42,
                   n_random: int | None = None) -> list[Decision]:
    """Decisioni di validation o test: positive, abili e tante casuali quante le abili."""
    enrollment = split[{"val": "val_enrollment", "test": "test_enrollment"}[which]]
    signers = sorted(int(s) for s in enrollment)
    rng = np.random.default_rng(seed + (0 if which == "val" else 1))

    out: list[Decision] = []
    for s in signers:
        refs = tuple(enrollment[str(s)]["references"])
        for q in enrollment[str(s)]["queries_genuine"]:
            out.append(Decision(q, s, s, refs, SAME, POSITIVE))
        for q in enrollment[str(s)]["queries_forged"]:
            out.append(Decision(q, s, s, refs, DIFF, SKILLED))

    n_skilled = sum(1 for d in out if d.kind == SKILLED)
    target = n_skilled if n_random is None else n_random

    pool: list[Decision] = []
    for s in signers:
        refs = tuple(enrollment[str(s)]["references"])
        for other in signers:
            if other == s:
                continue
            for q in enrollment[str(other)]["queries_genuine"]:
                pool.append(Decision(q, s, other, refs, DIFF, RANDOM))

    picked = rng.choice(len(pool), size=min(target, len(pool)), replace=False)
    out.extend(pool[i] for i in picked)
    return out


def decisions_to_pairs(decisions: list[Decision]) -> list[Pair]:
    """Espande ogni decisione nei confronti query-riferimento."""
    return [Pair(d.query, r, d.label, d.kind, d.true_signer, d.claimed_signer)
            for d in decisions for r in d.references]


def leaky_pairs(split: dict, seed: int = 42, n_pairs: int = 20000
                ) -> tuple[list[Pair], list[Pair]]:
    """Split sbagliato per l'esperimento sul leakage: coppie su tutti i firmatari, divise a caso 80/20."""
    merged = {"train_images": dict(split["train_images"])}
    for key in ("val_enrollment", "test_enrollment"):
        for s, record in split[key].items():
            merged["train_images"][s] = {
                "genuine": sorted(record["references"] + record["queries_genuine"]),
                "forged": sorted(record["queries_forged"]),
            }
    pairs = sample_training_pairs(merged, seed=seed, n_pairs=n_pairs)
    order = np.random.default_rng(seed).permutation(len(pairs))
    cut = int(len(pairs) * 0.8)
    return [pairs[i] for i in order[:cut]], [pairs[i] for i in order[cut:]]


def signer_sets(split: dict) -> dict[str, set[int]]:
    return {k: set(v) for k, v in split["signers"].items()}


def images_of(split: dict) -> dict[str, set[int]]:
    """Immagini di ciascun insieme."""
    out = {"train": set(), "val": set(), "test": set()}
    for record in split["train_images"].values():
        out["train"] |= set(record["genuine"]) | set(record["forged"])
    for key, name in (("val_enrollment", "val"), ("test_enrollment", "test")):
        for record in split[key].values():
            out[name] |= (set(record["references"]) | set(record["queries_genuine"])
                          | set(record["queries_forged"]))
    return out


def verify(split: dict, train: list[Pair], val: list[Decision], test: list[Decision]) -> None:
    """Nessuna coppia o decisione attraversa i confini fra gli insiemi."""
    signers = signer_sets(split)
    images = images_of(split)

    assert not (signers["train"] & signers["val"]), "signers in train AND val"
    assert not (signers["train"] & signers["test"]), "signers in train AND test"
    assert not (signers["val"] & signers["test"]), "signers in val AND test"
    assert not (images["train"] & images["val"]), "images in train AND val"
    assert not (images["train"] & images["test"]), "images in train AND test"
    assert not (images["val"] & images["test"]), "images in val AND test"

    for p in train:
        assert p.a in images["train"] and p.b in images["train"], f"training pair outside training: {p}"
        assert p.signer_a in signers["train"] and p.signer_b in signers["train"], \
            f"training pair with a non-training signer: {p}"
        if p.kind == POSITIVE:
            assert p.label == SAME and p.signer_a == p.signer_b and p.a < p.b
        else:
            assert p.label == DIFF
            assert (p.signer_a != p.signer_b) if p.kind == RANDOM else (p.signer_a == p.signer_b)

    for name, decisions in (("val", val), ("test", test)):
        for d in decisions:
            assert d.query in images[name], f"{name}: query outside the set"
            assert all(r in images[name] for r in d.references), f"{name}: reference outside the set"
            assert d.claimed_signer in signers[name], f"{name}: claimed identity outside the set"
            assert (d.label == SAME) == (d.true_signer == d.claimed_signer and d.kind == POSITIVE)
            assert d.query not in d.references, f"{name}: query also used as reference"

    seen = {(p.a, p.b) for p in train}
    assert len(seen) == len(train), f"duplicate pairs: {len(train) - len(seen)}"
    print("all assertions passed")


def count_report(split: dict, pools: dict[str, list[Pair]], train: list[Pair],
                 val: list[Decision], test: list[Decision]) -> list[dict]:
    """Confronta i pool con le formule e restituisce i conteggi di validation e test."""
    n = len(split["signers"]["train"])
    expected = {POSITIVE: n * (24 * 23 // 2), SKILLED: n * 24 * 24,
                RANDOM: (n * (n - 1) // 2) * 24 * 24}
    print(f"\nPAIRS AVAILABLE AMONG THE {n} TRAINING SIGNERS")
    print(f"{'kind':20s} {'enumerated':>12s} {'formula':>12s}")
    for kind in (POSITIVE, SKILLED, RANDOM):
        got, exp = len(pools[kind]), expected[kind]
        print(f"{kind:20s} {got:12,d} {exp:12,d}  {'ok' if got == exp else 'DIFFERENT'}")
        assert got == exp, f"{kind}: enumerated {got}, formula {exp}"

    counts = Counter(p.kind for p in train)
    same = sum(1 for p in train if p.label == SAME)
    print(f"\nSAMPLED TRAINING SET: {len(train):,} pairs")
    for kind in (POSITIVE, SKILLED, RANDOM):
        print(f"  {kind:20s} {counts[kind]:7,d}")
    print(f"  balance              same hand {same:,} / different hand {len(train) - same:,}")

    rows = []
    for name, decisions in (("val", val), ("test", test)):
        counts = Counter(d.kind for d in decisions)
        n_pairs = sum(len(d.references) for d in decisions)
        print(f"\n{name.upper()}: {len(decisions):,} decisions, {n_pairs:,} pair comparisons")
        for kind in (POSITIVE, SKILLED, RANDOM):
            print(f"  {kind:20s} {counts[kind]:7,d} decisions")
        rows.append({"insieme": name, "decisioni": len(decisions), "confronti": n_pairs,
                     **{k: counts[k] for k in (POSITIVE, SKILLED, RANDOM)}})
    return rows
