"""Rete siamese: controlli preliminari, addestramento e valutazione su validation.

    python -m src.experiments.siamese_cnn --checks      pilota, overfitting di un batch, simmetria
    python -m src.experiments.siamese_cnn               scelta dell'epoca, addestramento, valutazione
    python -m src.experiments.siamese_cnn --attempt 1   variante senza BatchNorm

Sulla RTX 3070 (8 GB) serve `--eval-batch 32`. I file hanno il prefisso
fase5- sul Mac e fase5-cuda- su CUDA; il primo tentativo aggiunge tentativo1-.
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
from src.models.classic import decision_scores
from src.models.siamese import n_parameters, save_checkpoint
from src.tables import print_validation_table, read_csv, write_csv
from src.training.siamese import (EVAL_BATCH, TrainingSetup, choose_device, dead_channels,
                                  embedding_cosine, overfit_check, pair_logits, pilot_run,
                                  seed_everything, select_epoch, symmetry_check, to_device,
                                  train_final)

RF_MODEL = MODELS_DIR / "rf_entrambe.joblib"


def file_prefix(platform_name: str, attempt: int) -> str:
    """fase5-[cuda-][tentativo1-]: i file del Mac non hanno etichetta di piattaforma."""
    tag = "" if platform_name == "mps" else f"{platform_name}-"
    return f"fase5-{tag}" + ("" if attempt == 2 else "tentativo1-")


@dataclass
class CnnRun:
    attempt: int = 2                 # 1: senza BatchNorm, 2: con BatchNorm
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
        name = ("cnn_due_rami" + ("" if self.platform == "mps" else f"_{self.platform}")
                + ("" if self.attempt == 2 else "_tentativo1"))
        return MODELS_DIR / f"{name}.pt"


def phase4_references(split: dict, data: PairData) -> dict[str, np.ndarray]:
    """Punteggi per decisione della Random Forest della Fase 4 e della soglia sul coseno di HOG.

    Devono ridare esattamente fase4-validation.csv, altrimenti il confronto non e' con la Fase 4.
    """
    features = compress_hog(add_pair_maps(load_features()), train_images(split))
    X_val, _ = pair_matrix(features, data.val_a, data.val_b, "entrambe")
    forest_scores = decision_scores(joblib.load(RF_MODEL), X_val, data.n_references, "max")
    cosine = pair_similarities(features, data.val_a, data.val_b)[:, PAIR_NAMES.index("hog_coseno")]
    cosine_scores = cosine.reshape(-1, data.n_references).max(axis=1)

    reference = {(r["modello"], r["blocco"], r["aggregazione"]): r
                 for r in read_csv(RESULTS_DIR / "fase4-validation.csv")}
    for key, scores in ((("rf_entrambe", "entrambe", "max"), forest_scores),
                        (("soglia su hog_coseno", "nessun apprendimento", "max"), cosine_scores)):
        for field, value in validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap).items():
            assert float(reference[key][field]) == value, \
                f"Phase 4 parity {key} {field}: {value} vs {reference[key][field]}"
    return {"rf Fase 4 (entrambe, max)": forest_scores, "soglia sul coseno di HOG (max)": cosine_scores}


def evaluate(run: CnnRun, model, images, data: PairData, split: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Righe di validation, bootstrap contro la Fase 4 e punteggi per decisione.

    Accanto alla rete addestrata c'e' la stessa rete prima dell'addestramento,
    usata come baseline con embedding a pesi casuali: coseno fra gli embedding
    del ramo, perche' la testa non addestrata ha un verso arbitrario.
    """
    logits = pair_logits(model, images, data.val_a, data.val_b, run.eval_batch)
    probabilities = 1 / (1 + np.exp(-logits))
    seed_everything(SEED)
    untrained = run.setup.new_model().to(images.device)
    untrained_cosine = embedding_cosine(untrained, images, data.val_a, data.val_b, 2 * run.eval_batch)

    rows, cnn_scores, columns = [], {}, {}
    for name, key, pair_score in (("cnn due rami", "cnn", probabilities),
                                  ("ramo all'inizializzazione, coseno", "iniziale", untrained_cosine)):
        for aggregate in ("mean", "max"):
            scores = aggregate_rows(pair_score, data.n_references, aggregate)
            columns[f"{key}_{'media' if aggregate == 'mean' else 'max'}"] = scores
            if key == "cnn":
                cnn_scores[aggregate] = scores
            rows.append({"modello": name, "aggregazione": aggregate,
                         "AUC_coppie": round(float(roc_auc_score(data.val_pair_labels, pair_score)), 4),
                         **validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap)})
    per_decision = [{"decisione": i, "query": d.query, "firmatario_dichiarato": d.claimed_signer,
                     "firmatario_vero": d.true_signer, "tipo": d.kind, "etichetta": d.label,
                     "divario_inchiostro": float(data.ink_gap[i]),
                     **{k: float(v[i]) for k, v in columns.items()}}
                    for i, d in enumerate(data.val_decisions)]

    references = phase4_references(split, data)
    masks = condition_masks(data.val_kinds, data.ink_gap)
    bootstrap_rows = []
    for aggregate, scores in cnn_scores.items():
        for name, reference_scores in references.items():
            for condition, mask in masks.items():
                r = bootstrap_eer_diff(scores, reference_scores, data.val_labels, data.val_groups, mask)
                bootstrap_rows.append({"cnn_aggregazione": aggregate, "contro": name,
                                       "condizione": condition, "EER_cnn": r["EER"],
                                       "EER_cnn_ic95": json.dumps(r["EER_ic95"]), "diff": r["diff"],
                                       "diff_ic95": json.dumps(r["diff_ic95"]),
                                       "esito": outcome(r["diff_ic95"], "cnn migliore", "cnn peggiore")})
    return rows, bootstrap_rows, per_decision


def environment(run: CnnRun, device: torch.device) -> list[dict]:
    return environment_rows(device, run.eval_batch, {"maschere_centrate": MASKS_CACHE,
                                                     "features": FEATURES_CACHE, "rf_fase4": RF_MODEL})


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

    rows = [{"controllo": f"pilota, esecuzione {k}, epoca {r['epoca']}: loss", "valore": r["loss_training"]}
            for k, runs in ((1, first), (2, second)) for r in runs]
    rows += [
        {"controllo": "pilota: differenza massima di loss fra le due esecuzioni", "valore": difference},
        {"controllo": "pilota: secondi per epoca da 1.000 coppie, media",
         "valore": round(float(np.mean([r["secondi"] for r in first + second])), 2)},
        {"controllo": "overfitting: loss al passo 300", "valore": overfit["loss_per_step"][-1][1]},
        {"controllo": "overfitting: loss finale senza dropout", "valore": overfit["final_loss_without_dropout"]},
        {"controllo": "overfitting: accuratezza finale", "valore": overfit["final_accuracy"]},
        {"controllo": "simmetria: massima differenza, rete inizializzata", "valore": symmetry["max_difference"]},
    ]
    write_csv(rows, RESULTS_DIR / f"{run.prefix}controlli.csv")
    write_csv(environment(run, device), RESULTS_DIR / f"{run.prefix}ambiente.csv")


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

    # canali spenti, misurati sulle immagini di training
    seed_everything(SEED)
    dead = (dead_channels(setup.new_model().to(device), images, train_images(split), "iniziale",
                          run.eval_batch, run.attempt)
            + dead_channels(model, images, train_images(split), "addestrata", run.eval_batch, run.attempt))
    for r in dead:
        print(f"  {r['rete']:10s} layer {r['strato']}: {r['mai_attivi']} of {r['canali']} channels "
              f"never active on {r['immagini']} training images")

    rows, bootstrap_rows, per_decision = evaluate(run, model, images, data, split)
    print(f"symmetry of the final model: {symmetry_check(model, images, data, run.eval_batch)}")
    print_validation_table(rows)
    write_csv(selection_rows + final_rows, RESULTS_DIR / f"{run.prefix}curve.csv")
    write_csv(dead, RESULTS_DIR / f"{run.prefix}canali-morti.csv")
    write_csv(rows, RESULTS_DIR / f"{run.prefix}validation.csv")
    write_csv(bootstrap_rows, RESULTS_DIR / f"{run.prefix}bootstrap.csv")
    write_csv(per_decision, RESULTS_DIR / f"{run.prefix}punteggi.csv")
    write_csv(environment(run, device), RESULTS_DIR / f"{run.prefix}ambiente.csv")
    plot_training_curves(selection_rows + final_rows, chosen_epoch, MEDIA_DIR / f"{run.prefix}curve.png")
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
