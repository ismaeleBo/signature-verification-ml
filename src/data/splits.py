"""Signer-disjoint split (33/11/11 signers) and references/queries for validation and test."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import SPLIT_PATH

N_TRAIN, N_VAL, N_TEST = 33, 11, 11
N_REFERENCES = 5          # enrolled genuine signatures per signer in validation and test


def load_split(path: Path = SPLIT_PATH) -> dict:
    return json.loads(Path(path).read_text())


def build(rows: list[dict], seed: int) -> dict:
    """Split the signers and, in validation and test, the genuine signatures into references and queries."""
    signers = sorted({int(r["signer"]) for r in rows})
    if len(signers) != N_TRAIN + N_VAL + N_TEST:
        raise ValueError(f"expected {N_TRAIN + N_VAL + N_TEST} signers, found {len(signers)}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(signers)
    train = sorted(int(s) for s in order[:N_TRAIN])
    val = sorted(int(s) for s in order[N_TRAIN:N_TRAIN + N_VAL])
    test = sorted(int(s) for s in order[N_TRAIN + N_VAL:])

    images = defaultdict(lambda: {"genuine": [], "forged": []})
    for r in rows:
        images[int(r["signer"])][r["label"]].append(int(r["index"]))
    for signer in images:
        for label in images[signer]:
            images[signer][label].sort()

    def enroll(signer_list: list[int]) -> dict:
        out = {}
        for signer in signer_list:
            genuine = list(images[signer]["genuine"])
            order = np.random.default_rng(seed * 1000 + signer).permutation(len(genuine))
            out[str(signer)] = {
                "references": sorted(genuine[i] for i in order[:N_REFERENCES]),
                "queries_genuine": sorted(genuine[i] for i in order[N_REFERENCES:]),
                "queries_forged": list(images[signer]["forged"]),
            }
        return out

    return {
        "seed": seed,
        "n_signers": len(signers),
        "n_references_per_signer": N_REFERENCES,
        "signers": {"train": train, "val": val, "test": test},
        "train_images": {
            str(s): {"genuine": images[s]["genuine"], "forged": images[s]["forged"]}
            for s in train
        },
        "val_enrollment": enroll(val),
        "test_enrollment": enroll(test),
    }


def verify(split: dict, rows: list[dict]) -> None:
    """No signer or image in two sets; references distinct from queries."""
    train = set(split["signers"]["train"])
    val = set(split["signers"]["val"])
    test = set(split["signers"]["test"])

    assert not (train & val), f"signers in train AND val: {sorted(train & val)}"
    assert not (train & test), f"signers in train AND test: {sorted(train & test)}"
    assert not (val & test), f"signers in val AND test: {sorted(val & test)}"
    assert train | val | test == {int(r["signer"]) for r in rows}, "signers lost by the split"
    assert (len(train), len(val), len(test)) == (N_TRAIN, N_VAL, N_TEST), "wrong split sizes"

    owner: dict[int, str] = {}

    def claim(indices, where):
        for i in indices:
            assert i not in owner, f"image {i} in {owner[i]} AND {where}"
            owner[i] = where

    for record in split["train_images"].values():
        claim(record["genuine"], "train")
        claim(record["forged"], "train")
    for key, where in (("val_enrollment", "val"), ("test_enrollment", "test")):
        for record in split[key].values():
            claim(record["references"], where)
            claim(record["queries_genuine"], where)
            claim(record["queries_forged"], where)
    assert len(owner) == len(rows), f"images covered {len(owner)} of {len(rows)}"

    for key in ("val_enrollment", "test_enrollment"):
        for signer, record in split[key].items():
            assert not (set(record["references"]) & set(record["queries_genuine"])), \
                f"signer {signer}: references also used as queries"
    print("all assertions passed")


def report(split: dict) -> None:
    signers = split["signers"]
    print(f"\nseed {split['seed']}")
    for name in ("train", "val", "test"):
        print(f"  {name:5s} {len(signers[name]):3d} signers: {signers[name]}")

    n_images = sum(len(d["genuine"]) + len(d["forged"]) for d in split["train_images"].values())
    n_signers = len(signers["train"])
    print(f"\ntraining images: {n_images}")
    print("pairs available in training:")
    print(f"  positive (genuine-genuine, same signer)   {n_signers * (24 * 23 // 2):>9,}")
    print(f"  skilled negative (genuine-forged)         {n_signers * 24 * 24:>9,}")
    print(f"  random negative (genuine-genuine, others) {(n_signers * (n_signers - 1) // 2) * 24 * 24:>9,}")

    for key, name in (("val_enrollment", "val"), ("test_enrollment", "test")):
        enrollment = split[key]
        refs = sum(len(record["references"]) for record in enrollment.values())
        genuine = sum(len(record["queries_genuine"]) for record in enrollment.values())
        forged = sum(len(record["queries_forged"]) for record in enrollment.values())
        print(f"\n{name}: {refs} references, {genuine} genuine queries, {forged} forged queries"
              f" -> {genuine + forged} decisions, "
              f"{(genuine + forged) * split['n_references_per_signer']} pair comparisons")


def train_images(split: dict) -> list[int]:
    """Sorted indices of every image of the training signers."""
    return sorted(i for record in split["train_images"].values()
                  for kind in ("genuine", "forged") for i in record[kind])


def restrict_to_signers(split: dict, signers: list[int]) -> dict:
    """The split restricted to some training signers; enough to generate pairs."""
    kept = {str(s) for s in signers}
    assert kept <= set(split["train_images"]), "training signers only"
    return {"train_images": {signer: record for signer, record in split["train_images"].items()
                             if signer in kept}}


def hold_out_signers(split: dict, n_held_out: int, seed: int) -> tuple[list[int], list[int]]:
    """Split the training signers into (kept, held out)."""
    signers = sorted(int(s) for s in split["train_images"])
    drawn = np.random.default_rng(seed).choice(signers, size=n_held_out, replace=False)
    held_out = sorted(int(s) for s in drawn)
    return [s for s in signers if s not in held_out], held_out
