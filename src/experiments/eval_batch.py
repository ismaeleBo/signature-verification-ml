"""Evaluation batch size: the same trained siamese networks scored with two batch sizes.

Loads the final checkpoint of the adopted network for every seed of TRAINING_SEEDS
on this machine and compares, between the two batch sizes, the logits on the
validation pairs and on the epoch-selection pairs, the loss on the selection
pairs and the validation EER and AUC. The final network was trained on all
training signers, the held-out ones included: its loss on the selection pairs
is not the one that chose the epoch. The batch recorded in the published
environment file must reproduce the published validation metrics. Trains nothing.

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
from src.tables import read_csv, write_csv
from src.training.siamese import (bce_loss, choose_device, pair_logits, seed_everything, selection_split,
                                  to_device)

AGGREGATIONS = ("mean", "max")


def reports(logits: np.ndarray, data) -> dict[str, dict]:
    """Validation report of the network for each aggregation."""
    probabilities = 1 / (1 + np.exp(-logits))
    return {aggregate: validation_report(aggregate_rows(probabilities, data.n_references, aggregate),
                                         data.val_labels, data.val_kinds, data.ink_gap)
            for aggregate in AGGREGATIONS}


def metric_difference(first: dict[str, dict], second: dict[str, dict]) -> float:
    """Largest EER or AUC difference over conditions and aggregations, at the published precision."""
    return max(abs(first[a][k] - second[a][k]) for a in AGGREGATIONS for k in first[a])


def published(prefix: str) -> tuple[int, dict[str, dict]]:
    """Evaluation batch and validation rows of the network, as published for one training."""
    environment = {r["key"]: r["value"] for r in read_csv(RESULTS_DIR / f"{prefix}environment.csv")}
    rows = {r["aggregation"]: r for r in read_csv(RESULTS_DIR / f"{prefix}validation.csv")
            if r["model"] == "siamese cnn"}
    return int(environment["eval_batch"]), rows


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
    _, held_out, (selection_left, selection_right, selection_labels) = selection_split(split)

    rows = []
    for seed in TRAINING_SEEDS:
        seed_everything(seed)
        model, info = load_checkpoint(siamese_checkpoint(device.type, 2, seed), device)
        if (info["seed"], info["batchnorm"], sorted(int(s) for s in info["selection_signers"])) \
                != (seed, True, held_out):
            raise ValueError(f"checkpoint for seed {seed} does not match its metadata: {info}")
        published_batch, published_rows = published(siamese_prefix(device.type, 2, seed))
        batches = sorted({small, large, published_batch})
        logits = {b: pair_logits(model, images, data.val_left, data.val_right, b) for b in batches}
        validation = {b: reports(logits[b], data) for b in batches}
        reproduced = all(float(published_rows[a][k]) == v
                         for a in AGGREGATIONS for k, v in validation[published_batch][a].items())
        selection_logits = {b: pair_logits(model, images, selection_left, selection_right, b)
                            for b in (small, large)}
        losses = [bce_loss(selection_logits[b], selection_labels) for b in (small, large)]

        for pairs, batch_logits in (("validation", logits), ("selection", selection_logits)):
            difference = np.abs(batch_logits[small] - batch_logits[large]).max()
            row = {"seed": seed, "pairs": pairs, "batch_small": small, "batch_large": large,
                   "identical_logits": bool(np.array_equal(batch_logits[small], batch_logits[large])),
                   "max_logit_difference": float(f"{difference:.3g}"),
                   "final_model_selection_loss_difference": "", "max_eer_auc_difference": "",
                   "published_batch": "", "published_metrics_reproduced": ""}
            if pairs == "selection":
                row["final_model_selection_loss_difference"] = float(f"{abs(losses[0] - losses[1]):.3g}")
            else:
                row.update(max_eer_auc_difference=metric_difference(validation[small], validation[large]),
                           published_batch=published_batch, published_metrics_reproduced=reproduced)
            print("  " + ", ".join(f"{k} {v}" for k, v in row.items()))
            rows.append(row)
    write_csv(rows, RESULTS_DIR / f"{siamese_prefix(device.type, 2)}eval-batch.csv")


if __name__ == "__main__":
    main()
