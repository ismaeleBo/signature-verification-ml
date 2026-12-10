"""Siamese network: preliminary checks, training and evaluation on validation.

    python -m src.experiments.siamese_cnn --checks      pilot, one-batch overfitting, symmetry
    python -m src.experiments.siamese_cnn               epoch selection, training, evaluation
    python -m src.experiments.siamese_cnn --attempt 1   variant without BatchNorm

The RTX 3070 (8 GB) needs `--eval-batch 32`. Output files start with phase5-
on the Mac and phase5-cuda- on CUDA; the first attempt adds attempt1-.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.config import MEDIA_DIR, MODELS_DIR, RESULTS_DIR, SEED
from src.data.masks import CACHE as MASKS_CACHE
from src.data.masks import centered_masks
from src.data.pair_data import PairData, load_pair_data
from src.data.splits import load_split, train_images
from src.environment import environment_rows
from src.evaluation.bootstrap import bootstrap_eer_diff, outcome
from src.evaluation.metrics import aggregate_rows, condition_masks, validation_report
from src.evaluation.plots import plot_training_curves
from src.features.handcrafted import CACHE as FEATURES_CACHE
from src.features.handcrafted import add_pair_maps, compress_hog, load_features
from src.features.pair_features import PAIR_NAMES, pair_matrix, pair_similarities
from src.legacy import existing
from src.models.classic import decision_scores
from src.models.siamese import n_parameters, save_checkpoint
from src.tables import print_validation_table, read_csv, write_csv
from src.training.siamese import (EVAL_BATCH, TrainingSetup, choose_device, dead_channels,
                                  embedding_cosine, overfit_check, pair_logits, pilot_run,
                                  seed_everything, select_epoch, symmetry_check, to_device,
                                  train_final)

RF_MODEL = MODELS_DIR / "rf_both.joblib"


def file_prefix(platform_name: str, attempt: int) -> str:
    """phase5-[cuda-][attempt1-]: the Mac files carry no platform tag."""
    tag = "" if platform_name == "mps" else f"{platform_name}-"
    return f"phase5-{tag}" + ("" if attempt == 2 else "attempt1-")


@dataclass
class CnnRun:
    attempt: int = 2                 # 1: without BatchNorm, 2: with BatchNorm
    platform: str = "mps"
    eval_batch: int = EVAL_BATCH

    @property
    def setup(self) -> TrainingSetup:
        return TrainingSetup(batchnorm=self.attempt == 2, eval_batch=self.eval_batch)

    @property
    def prefix(self) -> str:
        return file_prefix(self.platform, self.attempt)

    @property
    def checkpoint(self):
        name = ("siamese_cnn" + ("" if self.platform == "mps" else f"_{self.platform}")
                + ("" if self.attempt == 2 else "_attempt1"))
        return MODELS_DIR / f"{name}.pt"


def phase4_references(split: dict, data: PairData) -> dict[str, np.ndarray]:
    """Decision scores of the Random Forest and of the HOG cosine threshold from phase4-validation.csv.

    They must reproduce phase4-validation.csv exactly, or the comparison is not with those models.
    """
    features = compress_hog(add_pair_maps(load_features()), train_images(split))
    X_val, _ = pair_matrix(features, data.val_a, data.val_b, "both")
    forest_scores = decision_scores(joblib.load(existing(RF_MODEL)), X_val, data.n_references, "max")
    cosine = pair_similarities(features, data.val_a, data.val_b)[:, PAIR_NAMES.index("hog_cosine")]
    cosine_scores = cosine.reshape(-1, data.n_references).max(axis=1)

    reference = {(r["model"], r["block"], r["aggregation"]): r
                 for r in read_csv(RESULTS_DIR / "phase4-validation.csv")}
    for key, scores in ((("rf_both", "both", "max"), forest_scores),
                        (("threshold on hog_cosine", "no learning", "max"), cosine_scores)):
        for field, value in validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap).items():
            assert float(reference[key][field]) == value, \
                f"Phase 4 parity {key} {field}: {value} vs {reference[key][field]}"
    return {"rf phase 4 (both, max)": forest_scores, "hog cosine threshold (max)": cosine_scores}


def evaluate(run: CnnRun, model, images, data: PairData, split: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Validation rows, bootstrap against the phase-4 models and per-decision scores.

    Next to the trained network sits the same network before training, used as
    a random-weight embedding baseline: cosine between the branch embeddings,
    because the untrained head has an arbitrary sign.
    """
    logits = pair_logits(model, images, data.val_a, data.val_b, run.eval_batch)
    probabilities = 1 / (1 + np.exp(-logits))
    seed_everything(SEED)
    untrained = run.setup.new_model().to(images.device)
    untrained_cosine = embedding_cosine(untrained, images, data.val_a, data.val_b, 2 * run.eval_batch)

    rows, cnn_scores, columns = [], {}, {}
    for name, key, pair_score in (("siamese cnn", "cnn", probabilities),
                                  ("random-weight embedding, cosine", "initial", untrained_cosine)):
        for aggregate in ("mean", "max"):
            scores = aggregate_rows(pair_score, data.n_references, aggregate)
            columns[f"{key}_{aggregate}"] = scores
            if key == "cnn":
                cnn_scores[aggregate] = scores
            rows.append({"model": name, "aggregation": aggregate,
                         "AUC_pairs": round(float(roc_auc_score(data.val_pair_labels, pair_score)), 4),
                         **validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap)})
    per_decision = [{"decision": i, "query": d.query, "claimed_signer": d.claimed_signer,
                     "true_signer": d.true_signer, "kind": d.kind, "label": d.label,
                     "ink_gap": float(data.ink_gap[i]),
                     **{k: float(v[i]) for k, v in columns.items()}}
                    for i, d in enumerate(data.val_decisions)]

    references = phase4_references(split, data)
    masks = condition_masks(data.val_kinds, data.ink_gap)
    bootstrap_rows = []
    for aggregate, scores in cnn_scores.items():
        for name, reference_scores in references.items():
            for condition, mask in masks.items():
                r = bootstrap_eer_diff(scores, reference_scores, data.val_labels, data.val_groups, mask)
                bootstrap_rows.append({"cnn_aggregation": aggregate, "against": name,
                                       "condition": condition, "EER_cnn": r["EER"],
                                       "EER_cnn_ci95": json.dumps(r["EER_ic95"]), "diff": r["diff"],
                                       "diff_ci95": json.dumps(r["diff_ic95"]),
                                       "outcome": outcome(r["diff_ic95"], "cnn better", "cnn worse")})
    return rows, bootstrap_rows, per_decision


def environment(run: CnnRun, device: torch.device) -> list[dict]:
    return environment_rows(device, run.eval_batch, {"centered_masks": existing(MASKS_CACHE),
                                                     "features": FEATURES_CACHE,
                                                     "rf_phase4": existing(RF_MODEL)})


def run_checks(run: CnnRun) -> None:
    device = choose_device()
    split = load_split()
    images = to_device(centered_masks(), device)
    setup = run.setup
    print(f"device {device}; masks {tuple(images.shape)}; parameters {n_parameters(setup.new_model())}")
    print("\n1. pilot on 5 signers, twice with the same seed")
    first, second = pilot_run(setup, split, images, device), pilot_run(setup, split, images, device)
    difference = max(abs(a["loss_training"] - b["loss_training"]) for a, b in zip(first, second))
    print(f"  max loss difference between the two runs: {difference:.2e}")
    print("\n2. overfitting a fixed batch of 32 pairs")
    overfit = overfit_check(setup, split, images, device)
    print("  ", overfit)
    print("\n3. symmetry: net(a, b) vs net(b, a), freshly initialized")
    data = load_pair_data(split, load_features()["ink"][:, 0])
    seed_everything(SEED)
    symmetry = symmetry_check(setup.new_model().to(device), images, data, run.eval_batch)
    print("  ", symmetry)

    rows = [{"check": f"pilot, run {k}, epoch {r['epoch']}: loss", "value": r["loss_training"]}
            for k, runs in ((1, first), (2, second)) for r in runs]
    rows += [
        {"check": "pilot: max loss difference between the two runs", "value": difference},
        {"check": "pilot: seconds per 1,000-pair epoch, mean",
         "value": round(float(np.mean([r["seconds"] for r in first + second])), 2)},
        {"check": "overfitting: loss at step 300", "value": overfit["loss_per_step"][-1][1]},
        {"check": "overfitting: final loss without dropout", "value": overfit["final_loss_without_dropout"]},
        {"check": "overfitting: final accuracy", "value": overfit["final_accuracy"]},
        {"check": "symmetry: max difference, initialized network", "value": symmetry["max_difference"]},
    ]
    write_csv(rows, RESULTS_DIR / f"{run.prefix}checks.csv")
    write_csv(environment(run, device), RESULTS_DIR / f"{run.prefix}environment.csv")


def run_training(run: CnnRun) -> None:
    device = choose_device()
    split = load_split()
    images = to_device(centered_masks(), device)
    data = load_pair_data(split, load_features()["ink"][:, 0])
    setup = run.setup
    print(f"device {device}, torch {torch.__version__}, {platform.machine()}; "
          f"parameters {n_parameters(setup.new_model())}")
    start = time.time()

    chosen_epoch, selection_rows, held_out = select_epoch(setup, split, images, device)
    model, final_rows = train_final(setup, split, images, device, chosen_epoch, data)
    run.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(run.checkpoint, model, chosen_epoch, SEED, setup.batchnorm, held_out)
    print(f"checkpoint {run.checkpoint}")

    # dead channels, measured on the training images
    seed_everything(SEED)
    dead = (dead_channels(setup.new_model().to(device), images, train_images(split), "initial",
                          run.eval_batch, run.attempt)
            + dead_channels(model, images, train_images(split), "trained", run.eval_batch, run.attempt))
    for r in dead:
        print(f"  {r['network']:10s} layer {r['layer']}: {r['never_active']} of {r['channels']} channels "
              f"never active on {r['images']} training images")

    rows, bootstrap_rows, per_decision = evaluate(run, model, images, data, split)
    print(f"symmetry of the final model: {symmetry_check(model, images, data, run.eval_batch)}")
    print_validation_table(rows)
    write_csv(selection_rows + final_rows, RESULTS_DIR / f"{run.prefix}curves.csv")
    write_csv(dead, RESULTS_DIR / f"{run.prefix}dead-channels.csv")
    write_csv(rows, RESULTS_DIR / f"{run.prefix}validation.csv")
    write_csv(bootstrap_rows, RESULTS_DIR / f"{run.prefix}bootstrap.csv")
    write_csv(per_decision, RESULTS_DIR / f"{run.prefix}scores.csv")
    write_csv(environment(run, device), RESULTS_DIR / f"{run.prefix}environment.csv")
    plot_training_curves(selection_rows + final_rows, chosen_epoch, MEDIA_DIR / f"{run.prefix}curves.png")
    print(f"total {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=2)
    parser.add_argument("--eval-batch", type=int, default=EVAL_BATCH,
                        help="pairs per evaluation pass: memory only")
    args = parser.parse_args()
    cnn_run = CnnRun(attempt=args.attempt, platform=choose_device().type, eval_batch=args.eval_batch)
    run_checks(cnn_run) if args.checks else run_training(cnn_run)
