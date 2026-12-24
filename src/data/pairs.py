"""Training pairs and verification decisions, built inside each set.

Pair kinds: positive (two genuine signatures of the same signer), skilled
negative (genuine against a forgery of the same signer), random negative
(genuine signatures of two different signers).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

SAME, DIFF = 1, 0           # same hand / different hand

POSITIVE = "positive"
SKILLED = "skilled_negative"
RANDOM = "random_negative"


@dataclass(frozen=True)
class Pair:
    left: int               # image index in the manifest
    right: int
    label: int              # SAME | DIFF
    kind: str               # POSITIVE | SKILLED | RANDOM
    left_signer: int
    right_signer: int


@dataclass
class Decision:
    """A query compared with the references of the claimed identity."""
    query: int
    claimed_signer: int
    true_signer: int
    references: tuple[int, ...]
    label: int              # SAME if the query is a genuine signature of the claimed signer
    kind: str


def all_training_pairs(split: dict) -> dict[str, list[Pair]]:
    """Every pair of the training signers, by kind; positives in canonical order left < right."""
    images = split["train_images"]
    signers = sorted(int(s) for s in images)

    positive: list[Pair] = []
    skilled: list[Pair] = []
    for s in signers:
        genuine = images[str(s)]["genuine"]
        forged = images[str(s)]["forged"]
        for left, right in combinations(sorted(genuine), 2):
            positive.append(Pair(left, right, SAME, POSITIVE, s, s))
        for genuine_image in genuine:
            for forged_image in forged:
                skilled.append(Pair(genuine_image, forged_image, DIFF, SKILLED, s, s))

    random_pairs: list[Pair] = []
    for left_signer, right_signer in combinations(signers, 2):
        for left in images[str(left_signer)]["genuine"]:
            for right in images[str(right_signer)]["genuine"]:
                random_pairs.append(Pair(left, right, DIFF, RANDOM, left_signer, right_signer))

    return {POSITIVE: positive, SKILLED: skilled, RANDOM: random_pairs}


def sample_training_pairs(split: dict, seed: int = 42, n_pairs: int | None = None,
                          skilled_share: float = 0.5) -> list[Pair]:
    """Pairs balanced 1:1 between same hand and different hand."""
    return sample_from_pools(all_training_pairs(split), seed, n_pairs, skilled_share)


def sample_from_pools(pools: dict[str, list[Pair]], seed: int = 42,
                      n_pairs: int | None = None, skilled_share: float = 0.5) -> list[Pair]:
    """Sample from prebuilt pools; `n_pairs=None` takes every positive and as many negatives."""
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
    """(left, right, float32 label) as arrays, in pair order."""
    return (np.array([p.left for p in pairs]), np.array([p.right for p in pairs]),
            np.array([p.label for p in pairs], dtype=np.float32))


def eval_decisions(split: dict, which: str, seed: int = 42,
                   n_random: int | None = None) -> list[Decision]:
    """Validation or test decisions: positives, skilled negatives and as many random negatives."""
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


def reference_sweep_decisions(split: dict, which: str, n_references: int = 10,
                              seed: int = 42) -> list[Decision]:
    """Decisions with `n_references` nested references, for varying the number of references.

    Per signer, in signer order: the enrolled references, then genuine queries drawn
    to reach `n_references`; the first k references of every decision are the
    enrollment with k signatures. Queries are the same for every k: the genuine
    signatures never used as references, the forgeries, and as many random
    negatives as forgeries, drawn among the other signers' remaining queries.
    """
    enrollment = split[{"val": "val_enrollment", "test": "test_enrollment"}[which]]
    signers = sorted(int(s) for s in enrollment)
    rng = np.random.default_rng(seed + (0 if which == "val" else 1))

    references, queries = {}, {}
    for s in signers:
        record = enrollment[str(s)]
        n_extra = n_references - len(record["references"])
        if n_extra < 0 or n_extra >= len(record["queries_genuine"]):
            raise ValueError(f"{n_references} references cannot be built for signer {s}")
        extra = sorted(int(i) for i in rng.choice(sorted(record["queries_genuine"]), n_extra, replace=False))
        references[s] = tuple(record["references"]) + tuple(extra)
        queries[s] = sorted(set(record["queries_genuine"]) - set(extra))

    out: list[Decision] = []
    for s in signers:
        for q in queries[s]:
            out.append(Decision(q, s, s, references[s], SAME, POSITIVE))
        for q in enrollment[str(s)]["queries_forged"]:
            out.append(Decision(q, s, s, references[s], DIFF, SKILLED))
    pool = [Decision(q, s, other, references[s], DIFF, RANDOM)
            for s in signers for other in signers if other != s for q in queries[other]]
    n_skilled = sum(1 for d in out if d.kind == SKILLED)
    picked = rng.choice(len(pool), size=n_skilled, replace=False)
    out.extend(pool[i] for i in picked)
    return out


def decisions_to_pairs(decisions: list[Decision]) -> list[Pair]:
    """Expand each decision into its query-reference comparisons."""
    return [Pair(d.query, r, d.label, d.kind, d.true_signer, d.claimed_signer)
            for d in decisions for r in d.references]


def leaky_pairs(split: dict, seed: int = 42, n_pairs: int = 20000
                ) -> tuple[list[Pair], list[Pair]]:
    """Deliberately wrong split for the leakage experiment: pairs over all signers, split 80/20 at random."""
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
    """Images of each set."""
    out = {"train": set(), "val": set(), "test": set()}
    for record in split["train_images"].values():
        out["train"] |= set(record["genuine"]) | set(record["forged"])
    for key, name in (("val_enrollment", "val"), ("test_enrollment", "test")):
        for record in split[key].values():
            out[name] |= (set(record["references"]) | set(record["queries_genuine"])
                          | set(record["queries_forged"]))
    return out


def verify(split: dict, train: list[Pair], val: list[Decision], test: list[Decision]) -> None:
    """No pair or decision crosses the boundaries between sets."""
    signers = signer_sets(split)
    images = images_of(split)

    assert not (signers["train"] & signers["val"]), "signers in train AND val"
    assert not (signers["train"] & signers["test"]), "signers in train AND test"
    assert not (signers["val"] & signers["test"]), "signers in val AND test"
    assert not (images["train"] & images["val"]), "images in train AND val"
    assert not (images["train"] & images["test"]), "images in train AND test"
    assert not (images["val"] & images["test"]), "images in val AND test"

    for p in train:
        assert p.left in images["train"] and p.right in images["train"], \
            f"training pair outside training: {p}"
        assert p.left_signer in signers["train"] and p.right_signer in signers["train"], \
            f"training pair with a non-training signer: {p}"
        if p.kind == POSITIVE:
            assert p.label == SAME and p.left_signer == p.right_signer and p.left < p.right
        else:
            assert p.label == DIFF
            same_signer = p.left_signer == p.right_signer
            assert not same_signer if p.kind == RANDOM else same_signer

    for name, decisions in (("val", val), ("test", test)):
        for d in decisions:
            assert d.query in images[name], f"{name}: query outside the set"
            assert all(r in images[name] for r in d.references), f"{name}: reference outside the set"
            assert d.claimed_signer in signers[name], f"{name}: claimed identity outside the set"
            assert (d.label == SAME) == (d.true_signer == d.claimed_signer and d.kind == POSITIVE)
            assert d.query not in d.references, f"{name}: query also used as reference"

    seen = {(p.left, p.right) for p in train}
    assert len(seen) == len(train), f"duplicate pairs: {len(train) - len(seen)}"
    print("all assertions passed")


def count_report(split: dict, pools: dict[str, list[Pair]], train: list[Pair],
                 val: list[Decision], test: list[Decision]) -> list[dict]:
    """Check the pools against the formulas and return the validation and test counts."""
    n_signers = len(split["signers"]["train"])
    expected = {POSITIVE: n_signers * (24 * 23 // 2), SKILLED: n_signers * 24 * 24,
                RANDOM: (n_signers * (n_signers - 1) // 2) * 24 * 24}
    print(f"\nPAIRS AVAILABLE AMONG THE {n_signers} TRAINING SIGNERS")
    print(f"{'kind':20s} {'enumerated':>12s} {'formula':>12s}")
    for kind in (POSITIVE, SKILLED, RANDOM):
        enumerated, formula = len(pools[kind]), expected[kind]
        status = "ok" if enumerated == formula else "DIFFERENT"
        print(f"{kind:20s} {enumerated:12,d} {formula:12,d}  {status}")
        assert enumerated == formula, f"{kind}: enumerated {enumerated}, formula {formula}"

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
        rows.append({"set": name, "decisions": len(decisions), "comparisons": n_pairs,
                     **{k: counts[k] for k in (POSITIVE, SKILLED, RANDOM)}})
    return rows
