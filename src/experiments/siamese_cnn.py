"""Siamese networks: preliminary checks, training and evaluation on validation.

    python -m src.experiments.siamese_cnn --checks      pilot, one-batch overfitting, symmetry
    python -m src.experiments.siamese_cnn               epoch selection, training, evaluation
    python -m src.experiments.siamese_cnn --attempt 1   variant without BatchNorm
    python -m src.experiments.siamese_cnn --seed 1042   same training with another seed
    python -m src.experiments.siamese_cnn --architecture finetuned-resnet [--checks] [--seed N]
    python -m src.experiments.siamese_cnn --architecture two-stage-resnet [--checks] [--seed N]
    python -m src.experiments.siamese_cnn --redraw-curves finetuned-resnet-cuda-   figure from the CSV

The default architecture is the CNN trained from scratch; `finetuned-resnet` is
the ResNet-18 pretrained on ImageNet, whose checks add the parity with the
frozen ResNet. `two-stage-resnet` is the same network trained first with the
ResNet frozen and then fine-tuned with lower learning rates; its checks add
that the first stage leaves the branch unchanged, and it is evaluated also at
the end of the first stage. The seed drives initialization, pair sampling,
augmentation and dropout; the split, the held-out signers and their pairs do
not change. The CNN on the RTX 3070 (8 GB) needs `--eval-batch 32`; the
ResNets use 32 by default. Output file names come from `siamese_prefix`,
`finetuned_resnet_prefix` and `two_stage_resnet_prefix` in src/config.py.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from dataclasses import dataclass

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.config import (MEDIA_DIR, MODELS_DIR, RESULTS_DIR, SEED, finetuned_resnet_checkpoint,
                        finetuned_resnet_prefix, siamese_checkpoint, siamese_prefix,
                        two_stage_resnet_checkpoint, two_stage_resnet_prefix)
from src.data.masks import CACHE as MASKS_CACHE
from src.data.masks import centered_masks
from src.data.pair_data import PairData, load_pair_data
from src.data.splits import load_split, train_images
from src.environment import environment_rows
from src.evaluation.bootstrap import bootstrap_eer_diff, outcome
from src.evaluation.metrics import aggregate_rows, condition_masks, validation_report
from src.evaluation.plots import plot_training_curves, plot_two_stage_curves, redraw_training_curves
from src.features.handcrafted import CACHE as FEATURES_CACHE
from src.features.handcrafted import add_pair_maps, compress_hog, load_features
from src.features.pair_features import PAIR_NAMES, pair_matrix, pair_similarities
from src.features.resnet import EMBEDDINGS_PATH, load_embeddings
from src.legacy import existing
from src.models.classic import decision_scores
from src.models.siamese import (CNN, FINETUNED_RESNET, RESNET_ARCHITECTURES, RESNET_WEIGHTS, TWO_STAGE_RESNET,
                                n_parameters, save_checkpoint)
from src.tables import print_validation_table, read_csv, write_csv
from src.training.siamese import (EVAL_BATCH, RESNET_EVAL_BATCH, TrainingSetup, branch_embeddings,
                                  choose_device, configure_precision, dead_channels, embedding_cosine,
                                  head_stage_check, overfit_check, pair_logits, pilot_run, seed_everything,
                                  select_epoch, select_two_stage_epochs, symmetry_check, to_device,
                                  train_final, train_two_stage_final, two_stage_pilot)

RF_MODEL = MODELS_DIR / "rf_both.joblib"
FROZEN_RESNET_RESULTS = RESULTS_DIR / "frozen-resnet.csv"
PARITY_TOLERANCE = 1e-4      # one unit in the last published digit
# model name, score key, name of the same network before training
NAMES = {CNN: ("siamese cnn", "cnn", "random-weight embedding, cosine"),
         FINETUNED_RESNET: ("finetuned resnet", "resnet", "pretrained embedding, cosine"),
         TWO_STAGE_RESNET: ("two-stage resnet", "resnet", "pretrained embedding, cosine")}


@dataclass
class CnnRun:
    attempt: int = 2                 # 1: without BatchNorm, 2: with BatchNorm
    platform: str = "mps"
    eval_batch: int = EVAL_BATCH
    seed: int = SEED                 # training seed
    architecture: str = CNN

    @property
    def setup(self) -> TrainingSetup:
        return TrainingSetup(batchnorm=self.attempt == 2, eval_batch=self.eval_batch,
                             architecture=self.architecture)

    @property
    def prefix(self) -> str:
        if self.architecture == FINETUNED_RESNET:
            return finetuned_resnet_prefix(self.platform, self.seed)
        if self.architecture == TWO_STAGE_RESNET:
            return two_stage_resnet_prefix(self.platform, self.seed)
        return siamese_prefix(self.platform, self.attempt, self.seed)

    @property
    def checkpoint(self):
        if self.architecture == FINETUNED_RESNET:
            return finetuned_resnet_checkpoint(self.platform, self.seed)
        if self.architecture == TWO_STAGE_RESNET:
            return two_stage_resnet_checkpoint(self.platform, self.seed)
        return siamese_checkpoint(self.platform, self.attempt, self.seed)


def reference_model_scores(split: dict, data: PairData) -> dict[str, np.ndarray]:
    """Validation decision scores (max) of the saved Random Forest and of the HOG cosine threshold.

    Asserts that both reproduce their rows in the classic models' validation CSV.
    """
    features = compress_hog(add_pair_maps(load_features()), train_images(split))
    val_vectors, _ = pair_matrix(features, data.val_left, data.val_right, "both")
    forest_scores = decision_scores(joblib.load(existing(RF_MODEL)), val_vectors, data.n_references, "max")
    cosine = pair_similarities(features, data.val_left, data.val_right)[:, PAIR_NAMES.index("hog_cosine")]
    cosine_scores = cosine.reshape(-1, data.n_references).max(axis=1)

    reference = {(r["model"], r["block"], r["aggregation"]): r
                 for r in read_csv(RESULTS_DIR / "phase4-validation.csv")}
    for key, scores in ((("rf_both", "both", "max"), forest_scores),
                        (("threshold on hog_cosine", "no learning", "max"), cosine_scores)):
        for field, value in validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap).items():
            assert float(reference[key][field]) == value, \
                f"parity with phase4-validation.csv, {key} {field}: {value} vs {reference[key][field]}"
    return {"rf phase 4 (both, max)": forest_scores, "hog cosine threshold (max)": cosine_scores}


def evaluate(run: CnnRun, model, images, data: PairData, split: dict,
             head_model=None) -> tuple[list[dict], list[dict], list[dict]]:
    """Validation rows, bootstrap against the reference models and per-decision scores.

    Next to the trained network sits the same network before training (random
    weights for the CNN, ImageNet weights for the ResNet), scored by the cosine
    between the branch embeddings, because the untrained head has an arbitrary sign.
    `head_model`, the two-stage ResNet at the end of the head stage, is scored
    too, without bootstrap.
    """
    model_name, model_key, untrained_name = NAMES[run.architecture]
    logits = pair_logits(model, images, data.val_left, data.val_right, run.eval_batch)
    scored = [(model_name, model_key, 1 / (1 + np.exp(-logits)))]
    if head_model is not None:
        head_logits = pair_logits(head_model, images, data.val_left, data.val_right, run.eval_batch)
        scored.append((f"{model_name}, head only", "head", 1 / (1 + np.exp(-head_logits))))
    seed_everything(run.seed)
    untrained = run.setup.new_model().to(images.device)
    untrained_cosine = embedding_cosine(untrained, images, data.val_left, data.val_right, 2 * run.eval_batch)
    scored.append((untrained_name, "initial", untrained_cosine))

    rows, cnn_scores, columns = [], {}, {}
    for name, key, pair_score in scored:
        for aggregate in ("mean", "max"):
            scores = aggregate_rows(pair_score, data.n_references, aggregate)
            columns[f"{key}_{aggregate}"] = scores
            if key == model_key:
                cnn_scores[aggregate] = scores
            rows.append({"model": name, "aggregation": aggregate,
                         "AUC_pairs": round(float(roc_auc_score(data.val_pair_labels, pair_score)), 4),
                         **validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap)})
    per_decision = [{"decision": i, "query": d.query, "claimed_signer": d.claimed_signer,
                     "true_signer": d.true_signer, "kind": d.kind, "label": d.label,
                     "ink_gap": float(data.ink_gap[i]),
                     **{k: float(v[i]) for k, v in columns.items()}}
                    for i, d in enumerate(data.val_decisions)]

    references = reference_model_scores(split, data)
    masks = condition_masks(data.val_kinds, data.ink_gap)
    bootstrap_rows = []
    for aggregate, scores in cnn_scores.items():
        for name, reference_scores in references.items():
            for condition, mask in masks.items():
                result = bootstrap_eer_diff(scores, reference_scores, data.val_labels, data.val_groups, mask)
                bootstrap_rows.append({f"{model_key}_aggregation": aggregate, "against": name,
                                       "condition": condition, f"EER_{model_key}": result["EER"],
                                       f"EER_{model_key}_ci95": json.dumps(result["EER_ci95"]),
                                       "diff": result["diff"], "diff_ci95": json.dumps(result["diff_ci95"]),
                                       "outcome": outcome(result["diff_ci95"], f"{model_key} better",
                                                          f"{model_key} worse")})
    return rows, bootstrap_rows, per_decision


def resnet_weights_path() -> Path:
    """Where torchvision keeps the downloaded ImageNet weights."""
    return Path(torch.hub.get_dir()) / "checkpoints" / Path(RESNET_WEIGHTS.url).name


def environment(run: CnnRun, device: torch.device) -> list[dict]:
    inputs = {"centered_masks": existing(MASKS_CACHE), "features": FEATURES_CACHE,
              "rf_phase4": existing(RF_MODEL)}
    if run.architecture in RESNET_ARCHITECTURES:
        inputs["resnet_weights"] = resnet_weights_path()
    rows = environment_rows(device, run.eval_batch, inputs)
    return rows + [{"key": "training_seed", "value": run.seed}]


def frozen_resnet_parity(model, images, data: PairData, batch: int) -> dict:
    """The pretrained network, before fine-tuning, against the frozen ResNet (bin_native, cosine).

    Compares the validation rows with frozen-resnet.csv and, where the cache of
    the frozen embeddings exists, the embeddings themselves.
    """
    cosine = embedding_cosine(model, images, data.val_left, data.val_right, batch)
    reference = {r["aggregation"]: r for r in read_csv(FROZEN_RESNET_RESULTS)
                 if r["descriptor"] == "resnet bin_native" and r["model"] == "cosine threshold"}
    difference = 0.0
    for aggregate in ("mean", "max"):
        report = {"AUC_pairs": round(float(roc_auc_score(data.val_pair_labels, cosine)), 4),
                  **validation_report(aggregate_rows(cosine, data.n_references, aggregate),
                                      data.val_labels, data.val_kinds, data.ink_gap)}
        difference = max(difference, *(abs(v - float(reference[aggregate][k])) for k, v in report.items()))
    out = {"max_metric_difference": round(difference, 4), "max_embedding_difference": ""}
    if EMBEDDINGS_PATH.exists():
        cached = load_embeddings()["bin_native"].astype(np.float64)
        computed = branch_embeddings(model, images, np.arange(len(cached)), batch)
        out["max_embedding_difference"] = float(f"{np.abs(computed - cached).max():.3g}")
    return out


def tf32_effect(setup: TrainingSetup, images, data: PairData, batch: int) -> dict:
    """On CUDA: the parity with TF32 disabled in cuDNN convolutions, and how far that moves the embeddings."""
    ids = np.unique(np.concatenate([data.val_left, data.val_right]))
    allowed = torch.backends.cudnn.allow_tf32
    parity, embeddings = {}, {}
    try:
        for tf32 in (True, False):
            torch.backends.cudnn.allow_tf32 = tf32
            seed_everything(SEED)
            model = setup.new_model().to(images.device)
            parity[tf32] = frozen_resnet_parity(model, images, data, batch)["max_metric_difference"]
            embeddings[tf32] = branch_embeddings(model, images, ids, batch)
    finally:
        torch.backends.cudnn.allow_tf32 = allowed
    return {"cudnn_tf32_in_run": allowed, "max_metric_difference_tf32": parity[True],
            "max_metric_difference_without_tf32": parity[False],
            "max_embedding_difference_tf32_vs_not":
                float(f"{np.abs(embeddings[True] - embeddings[False]).max():.3g}")}


def run_checks(run: CnnRun) -> None:
    device = choose_device()
    split = load_split()
    images = to_device(centered_masks(), device)
    setup = run.setup
    print(f"device {device}; masks {tuple(images.shape)}; parameters {n_parameters(setup.new_model())}, "
          f"trainable {n_parameters(setup.new_model(), trainable_only=True)}")
    print("\n1. pilot on 5 signers, twice with the same seed")
    pilot = two_stage_pilot if run.architecture == TWO_STAGE_RESNET else pilot_run
    first, second = pilot(setup, split, images, device), pilot(setup, split, images, device)
    difference = max(abs(first_row["loss_training"] - second_row["loss_training"])
                     for first_row, second_row in zip(first, second))
    print(f"  max loss difference between the two runs: {difference:.2e}")
    print("\n2. overfitting a fixed batch of 32 pairs")
    overfit = overfit_check(setup, split, images, device)
    print("  ", overfit)
    print("\n3. symmetry: net(left, right) vs net(right, left), freshly initialized")
    data = load_pair_data(split, load_features()["ink"][:, 0])
    seed_everything(SEED)
    symmetry = symmetry_check(setup.new_model().to(device), images, data, run.eval_batch)
    print("  ", symmetry)

    stage = {"pilot": "", "pilot, head": "head ", "pilot, fine-tuning": "fine-tuning "}
    rows = [{"check": f"pilot, run {run_number}, {stage[r['run']]}epoch {r['epoch']}: loss",
             "value": r["loss_training"]}
            for run_number, runs in ((1, first), (2, second)) for r in runs]
    rows += [
        {"check": "pilot: max loss difference between the two runs", "value": difference},
        {"check": "pilot: seconds per 1,000-pair epoch, mean",
         "value": round(float(np.mean([r["seconds"] for r in first + second])), 2)},
        {"check": "overfitting: loss at step 300", "value": overfit["loss_per_step"][-1][1]},
        {"check": "overfitting: final loss without dropout", "value": overfit["final_loss_without_dropout"]},
        {"check": "overfitting: final accuracy", "value": overfit["final_accuracy"]},
        {"check": "symmetry: max difference, initialized network", "value": symmetry["max_difference"]},
    ]
    parity = None
    if run.architecture in RESNET_ARCHITECTURES:
        print("\n4. parity with the frozen ResNet: pretrained network, embedding cosine")
        seed_everything(SEED)
        parity = frozen_resnet_parity(setup.new_model().to(device), images, data, 2 * run.eval_batch)
        print("  ", parity)
        rows += [{"check": "parity with frozen-resnet.csv: max EER or AUC difference",
                  "value": parity["max_metric_difference"]},
                 {"check": "parity with resnet.npz: max embedding difference",
                  "value": parity["max_embedding_difference"]}]
        if device.type == "cuda":
            print("\n5. the same parity with and without TF32 in cuDNN convolutions")
            tf32 = tf32_effect(setup, images, data, 2 * run.eval_batch)
            print("  ", tf32)
            rows += [{"check": "cuDNN TF32 allowed in this run", "value": tf32["cudnn_tf32_in_run"]},
                     {"check": "parity, cuDNN TF32 allowed: max EER or AUC difference",
                      "value": tf32["max_metric_difference_tf32"]},
                     {"check": "parity, cuDNN TF32 disabled: max EER or AUC difference",
                      "value": tf32["max_metric_difference_without_tf32"]},
                     {"check": "validation embeddings, TF32 allowed vs disabled: max difference",
                      "value": tf32["max_embedding_difference_tf32_vs_not"]}]
    if run.architecture == TWO_STAGE_RESNET:
        print("\nhead stage: one 1,000-pair epoch must leave the branch unchanged")
        head_stage = head_stage_check(setup, split, images, device,
                                      np.unique(np.concatenate([data.val_left, data.val_right])))
        print("  ", head_stage)
        rows += [{"check": "head stage: branch tensors changed, of " + str(head_stage["branch_tensors"]),
                  "value": head_stage["branch_tensors_changed"]},
                 {"check": "head stage: max branch difference", "value": head_stage["max_branch_difference"]},
                 {"check": "head stage: max validation embedding difference",
                  "value": head_stage["max_embedding_difference"]},
                 {"check": "head stage: head changed", "value": head_stage["head_changed"]}]
    write_csv(rows, RESULTS_DIR / f"{run.prefix}checks.csv")
    write_csv(environment(run, device), RESULTS_DIR / f"{run.prefix}environment.csv")
    if parity is not None and device.type == "mps" and parity["max_metric_difference"] > PARITY_TOLERANCE:
        sys.exit("parity with the frozen ResNet failed: input or weights differ from frozen-resnet.csv")


def run_training(run: CnnRun) -> None:
    device = choose_device()
    split = load_split()
    images = to_device(centered_masks(), device)
    data = load_pair_data(split, load_features()["ink"][:, 0])
    setup = run.setup
    print(f"device {device}, torch {torch.__version__}, {platform.machine()}; "
          f"parameters {n_parameters(setup.new_model())}, "
          f"trainable {n_parameters(setup.new_model(), trainable_only=True)}")
    start = time.time()

    head_model, stage_epochs = None, None
    if run.architecture == TWO_STAGE_RESNET:
        head_epochs, finetune_epochs, selection_rows, held_out = select_two_stage_epochs(
            setup, split, images, device, run.seed)
        model, head_model, final_rows = train_two_stage_final(setup, split, images, device, head_epochs,
                                                              finetune_epochs, data, run.seed)
        chosen_epoch = head_epochs + finetune_epochs
        stage_epochs = {"head_epochs": head_epochs, "finetune_epochs": finetune_epochs}
    else:
        chosen_epoch, selection_rows, held_out = select_epoch(setup, split, images, device, run.seed)
        model, final_rows = train_final(setup, split, images, device, chosen_epoch, data, run.seed)
    run.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(run.checkpoint, model, chosen_epoch, run.seed, setup.batchnorm, held_out,
                    run.architecture, stage_epochs)
    print(f"checkpoint {run.checkpoint}")

    # dead channels of the CNN, measured on the training images
    dead = []
    if run.architecture == CNN:
        seed_everything(run.seed)
        dead = (dead_channels(setup.new_model().to(device), images, train_images(split), "initial",
                              run.eval_batch, run.attempt)
                + dead_channels(model, images, train_images(split), "trained", run.eval_batch, run.attempt))
    for r in dead:
        print(f"  {r['network']:10s} layer {r['layer']}: {r['never_active']} of {r['channels']} channels "
              f"never active on {r['images']} training images")

    rows, bootstrap_rows, per_decision = evaluate(run, model, images, data, split, head_model)
    print(f"symmetry of the final model: {symmetry_check(model, images, data, run.eval_batch)}")
    print_validation_table(rows)
    write_csv(selection_rows + final_rows, RESULTS_DIR / f"{run.prefix}curves.csv")
    if dead:
        write_csv(dead, RESULTS_DIR / f"{run.prefix}dead-channels.csv")
    write_csv(rows, RESULTS_DIR / f"{run.prefix}validation.csv")
    write_csv(bootstrap_rows, RESULTS_DIR / f"{run.prefix}bootstrap.csv")
    write_csv(per_decision, RESULTS_DIR / f"{run.prefix}scores.csv")
    write_csv(environment(run, device), RESULTS_DIR / f"{run.prefix}environment.csv")
    if stage_epochs is not None:
        plot_two_stage_curves(selection_rows + final_rows, stage_epochs["head_epochs"],
                              stage_epochs["finetune_epochs"], MEDIA_DIR / f"{run.prefix}curves.png")
    else:
        plot_training_curves(selection_rows + final_rows, chosen_epoch,
                             MEDIA_DIR / f"{run.prefix}curves.png")
    print(f"total {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--redraw-curves", metavar="PREFIX",
                        help="redraw media/<PREFIX>curves.png from results/<PREFIX>curves.csv and stop")
    parser.add_argument("--architecture", choices=(CNN, *RESNET_ARCHITECTURES), default=CNN)
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=2)
    parser.add_argument("--eval-batch", type=int, default=None,
                        help=f"pairs per evaluation pass; scores can differ in rounding "
                             f"(default {EVAL_BATCH} for the CNN, {RESNET_EVAL_BATCH} for the ResNets)")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="training seed; the checks always use SEED")
    args = parser.parse_args()
    if args.redraw_curves is not None:
        redraw_training_curves(args.redraw_curves)
        sys.exit()
    if args.checks and args.seed != SEED:
        parser.error("--seed applies to the training, not to the checks")
    if args.architecture != CNN and args.attempt != 2:
        parser.error("--attempt applies to the CNN only")
    default_batch = RESNET_EVAL_BATCH if args.architecture in RESNET_ARCHITECTURES else EVAL_BATCH
    cnn_run = CnnRun(attempt=args.attempt, platform=choose_device().type,
                     eval_batch=args.eval_batch or default_batch, seed=args.seed,
                     architecture=args.architecture)
    configure_precision(args.architecture)
    run_checks(cnn_run) if args.checks else run_training(cnn_run)
