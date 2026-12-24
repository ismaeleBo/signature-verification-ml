"""Training pairs and validation or test decisions as arrays, shared by the experiments."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import SEED
from src.data.pairs import Decision, decisions_to_pairs, eval_decisions, sample_training_pairs
from src.evaluation.metrics import kinds_of, labels_of


@dataclass
class PairData:
    train_left: np.ndarray          # image indices of the training pairs
    train_right: np.ndarray
    train_labels: np.ndarray
    train_kinds: np.ndarray
    train_left_signer: np.ndarray
    train_right_signer: np.ndarray
    val_left: np.ndarray            # validation comparisons: query on the left, reference on the right
    val_right: np.ndarray
    val_pair_labels: np.ndarray
    val_decisions: list[Decision]
    val_labels: np.ndarray          # one label per decision
    val_kinds: np.ndarray
    ink_gap: np.ndarray             # mean ink-fraction gap between query and references
    n_references: int
    train_signers: list[int]

    @property
    def val_groups(self) -> np.ndarray:
        """Claimed signer of each decision: the bootstrap resampling unit."""
        return np.array([d.claimed_signer for d in self.val_decisions])


@dataclass
class EvalData:
    """Validation or test decisions; comparisons with the query on the left, the reference on the right."""
    decisions: list[Decision]
    left: np.ndarray
    right: np.ndarray
    labels: np.ndarray              # one label per decision
    kinds: np.ndarray
    ink_gap: np.ndarray
    n_references: int

    @property
    def groups(self) -> np.ndarray:
        """Claimed signer of each decision: the bootstrap resampling unit."""
        return np.array([d.claimed_signer for d in self.decisions])


def ink_gaps(decisions: list[Decision], ink_fraction: np.ndarray) -> np.ndarray:
    """Mean ink-fraction gap between the query and the references of each decision."""
    return np.array([np.mean([abs(ink_fraction[d.query] - ink_fraction[r]) for r in d.references])
                     for d in decisions])


def eval_data(decisions: list[Decision], ink_fraction: np.ndarray) -> EvalData:
    """Decisions with the same number of references, as arrays."""
    n_references = len(decisions[0].references)
    if any(len(d.references) != n_references for d in decisions):
        raise ValueError("decisions with different numbers of references")
    pairs = decisions_to_pairs(decisions)
    return EvalData(decisions=decisions, left=np.array([p.left for p in pairs]),
                    right=np.array([p.right for p in pairs]), labels=labels_of(decisions),
                    kinds=kinds_of(decisions), ink_gap=ink_gaps(decisions, ink_fraction),
                    n_references=n_references)


def load_eval_data(split: dict, which: str, ink_fraction: np.ndarray, seed: int = SEED) -> EvalData:
    """The decisions of `which` ("val" or "test"), the same `load_pair_data` builds for validation."""
    return eval_data(eval_decisions(split, which, seed=seed), ink_fraction)


def load_pair_data(split: dict, ink_fraction: np.ndarray, seed: int = SEED) -> PairData:
    """`ink_fraction` (per image) defines the density-matched condition."""
    train = sample_training_pairs(split, seed=seed)
    val = eval_decisions(split, "val", seed=seed)
    val_pairs = decisions_to_pairs(val)
    n_references = len(val[0].references)
    assert all(len(d.references) == n_references for d in val)
    gap = ink_gaps(val, ink_fraction)
    return PairData(
        train_left=np.array([p.left for p in train]),
        train_right=np.array([p.right for p in train]),
        train_labels=np.array([p.label for p in train]),
        train_kinds=np.array([p.kind for p in train]),
        train_left_signer=np.array([p.left_signer for p in train]),
        train_right_signer=np.array([p.right_signer for p in train]),
        val_left=np.array([p.left for p in val_pairs]),
        val_right=np.array([p.right for p in val_pairs]),
        val_pair_labels=np.array([p.label for p in val_pairs]),
        val_decisions=val, val_labels=labels_of(val), val_kinds=kinds_of(val),
        ink_gap=gap, n_references=n_references,
        train_signers=sorted(int(s) for s in split["train_images"]),
    )
