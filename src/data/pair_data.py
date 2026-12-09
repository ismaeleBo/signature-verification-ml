"""Coppie di training e decisioni di validation come array, condivise dagli esperimenti."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import SEED
from src.data.pairs import Decision, decisions_to_pairs, eval_decisions, sample_training_pairs
from src.evaluation.metrics import kinds_of, labels_of


@dataclass
class PairData:
    train_a: np.ndarray             # indici delle immagini delle coppie di training
    train_b: np.ndarray
    train_labels: np.ndarray
    train_kinds: np.ndarray
    train_signer_a: np.ndarray
    train_signer_b: np.ndarray
    val_a: np.ndarray               # confronti query-riferimento di validation
    val_b: np.ndarray
    val_pair_labels: np.ndarray
    val_decisions: list[Decision]
    val_labels: np.ndarray          # una etichetta per decisione
    val_kinds: np.ndarray
    ink_gap: np.ndarray             # divario medio di inchiostro fra query e riferimenti
    n_references: int
    train_signers: list[int]

    @property
    def val_groups(self) -> np.ndarray:
        """Firmatario dichiarato di ogni decisione: l'unita' del bootstrap."""
        return np.array([d.claimed_signer for d in self.val_decisions])


def load_pair_data(split: dict, ink_fraction: np.ndarray, seed: int = SEED) -> PairData:
    """`ink_fraction` per immagine serve alla condizione a densita' appaiata."""
    train = sample_training_pairs(split, seed=seed)
    val = eval_decisions(split, "val", seed=seed)
    val_pairs = decisions_to_pairs(val)
    n_references = len(val[0].references)
    assert all(len(d.references) == n_references for d in val)
    gap = np.array([np.mean([abs(ink_fraction[d.query] - ink_fraction[r]) for r in d.references])
                    for d in val])
    return PairData(
        train_a=np.array([p.a for p in train]), train_b=np.array([p.b for p in train]),
        train_labels=np.array([p.label for p in train]),
        train_kinds=np.array([p.kind for p in train]),
        train_signer_a=np.array([p.signer_a for p in train]),
        train_signer_b=np.array([p.signer_b for p in train]),
        val_a=np.array([p.a for p in val_pairs]), val_b=np.array([p.b for p in val_pairs]),
        val_pair_labels=np.array([p.label for p in val_pairs]),
        val_decisions=val, val_labels=labels_of(val), val_kinds=kinds_of(val),
        ink_gap=gap, n_references=n_references,
        train_signers=sorted(int(s) for s in split["train_images"]),
    )
