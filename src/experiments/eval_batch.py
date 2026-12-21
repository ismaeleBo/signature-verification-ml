"""Evaluation batch size: the same trained siamese networks scored with two batch sizes.

Loads the checkpoint of the adopted network for every seed of TRAINING_SEEDS on
this machine and compares, between the two batch sizes, the logits on the
validation pairs and on the epoch-selection pairs, the selection loss and the
validation EER and AUC. Trains nothing.

    python -m src.experiments.eval_batch                  batches 32 and 128
    python -m src.experiments.eval_batch --batches 16 32  on the RTX 3070 (8 GB)
"""
from __future__ import annotations

import argparse

import numpy as np

from src.config import RESULTS_DIR, TRAINING_SEEDS, siamese_checkpoint, siamese_prefix
from src.data.masks import centered_masks
from src.data.pair_data import load_pair_data
from src.data.splits import load_split
from src.evaluation.metrics import aggregate_rows, validation_report
from src.features.handcrafted import load_features
from src.models.siamese import load_checkpoint
from src.tables import write_csv
from src.training.siamese import bce_loss, choose_device, pair_logits, selection_split, to_device


def metric_difference(logits: dict[int, np.ndarray], data, small: int, large: int) -> float:
    """Largest EER or AUC difference over conditions and aggregations."""
    largest = 0.0
    for aggregate in ("mean", "max"):
        reports = [validation_report(aggregate_rows(1 / (1 + np.exp(-logits[b])), data.n_references,
                                                    aggregate),
                                     data.val_labels, data.val_kinds, data.ink_gap) for b in (small, large)]
        largest = max(largest, max(abs(reports[0][k] - reports[1][k]) for k in reports[0]))
    return largest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batches", type=int, nargs=2, default=(32, 128), metavar=("SMALL", "LARGE"))
    args = parser.parse_args()
    small, large = sorted(args.batches)

    device = choose_device()
    split = load_split()
    images = to_device(centered_masks(), device)
    data = load_pair_data(split, load_features()["ink"][:, 0])
    _, _, (selection_left, selection_right, selection_labels) = selection_split(split)

    rows = []
    for seed in TRAINING_SEEDS:
        model, _ = load_checkpoint(siamese_checkpoint(device.type, 2, seed), device)
        for pairs, left, right in (("validation", data.val_left, data.val_right),
                                   ("selection", selection_left, selection_right)):
            logits = {b: pair_logits(model, images, left, right, b) for b in (small, large)}
            row = {"seed": seed, "pairs": pairs, "batch_small": small, "batch_large": large,
                   "identical_logits": bool(np.array_equal(logits[small], logits[large])),
                   "max_logit_difference": float(f"{np.abs(logits[small] - logits[large]).max():.3g}"),
                   "selection_loss_difference": "", "max_eer_auc_difference": ""}
            if pairs == "selection":
                losses = [bce_loss(logits[b], selection_labels) for b in (small, large)]
                row["selection_loss_difference"] = float(f"{abs(losses[0] - losses[1]):.3g}")
            else:
                row["max_eer_auc_difference"] = metric_difference(logits, data, small, large)
            print("  " + ", ".join(f"{k} {v}" for k, v in row.items()))
            rows.append(row)
    write_csv(rows, RESULTS_DIR / f"{siamese_prefix(device.type, 2)}eval-batch.csv")


if __name__ == "__main__":
    main()
