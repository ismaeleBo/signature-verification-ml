"""A fine-tuned ResNet over the training seeds: EER per seed, mean and spread, bootstrap outcomes.

Reads the files each machine wrote with
`python -m src.experiments.siamese_cnn --architecture <architecture> --seed N`, checks the
metrics against the per-decision scores, the decisions against those of the siamese CNN and the
length of the final run against the chosen epochs. Mean and standard deviation only for a machine
with every seed of TRAINING_SEEDS. Trains nothing.

    python -m src.experiments.finetuned_resnet_seeds                                     the v1
    python -m src.experiments.finetuned_resnet_seeds --architecture two-stage-resnet     the two-stage variant
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.config import (RESULTS_DIR, TRAINING_SEEDS, finetuned_resnet_prefix, siamese_prefix,
                        two_stage_resnet_prefix)
from src.evaluation.bootstrap import NOT_SIGNIFICANT
from src.evaluation.run_files import (CONDITIONS, check_alignment, check_metrics, chosen_epoch,
                                      chosen_stage_epochs)
from src.tables import read_csv, write_csv

PLATFORMS = {"mac": "mps", "3070": "cuda"}
FINETUNED = "finetuned resnet"
TWO_STAGE = "two-stage resnet"
HEAD_ONLY = "two-stage resnet, head only"
COSINE = "pretrained embedding, cosine"
# validation rows of every run, and the score column each one is computed from
VALIDATION_MODELS = {(FINETUNED, "mean"): "resnet_mean", (FINETUNED, "max"): "resnet_max",
                     (COSINE, "mean"): "initial_mean", (COSINE, "max"): "initial_max"}
TWO_STAGE_MODELS = {(TWO_STAGE, "mean"): "resnet_mean", (TWO_STAGE, "max"): "resnet_max",
                    (HEAD_ONLY, "mean"): "head_mean", (HEAD_ONLY, "max"): "head_max",
                    (COSINE, "mean"): "initial_mean", (COSINE, "max"): "initial_max"}
OUTCOMES = ("resnet worse", NOT_SIGNIFICANT, "resnet better")
KINDS = ("validation", "scores", "curves", "bootstrap")


def v1_epochs(curve: list[dict]) -> dict:
    """The chosen epoch; the final run must last that many epochs."""
    epoch = chosen_epoch(curve)
    final_epochs = sum(r["run"] == "B final" for r in curve)
    if final_epochs != epoch:
        raise ValueError(f"epoch {epoch} chosen, final run of {final_epochs}")
    return {"chosen_epoch": epoch}


def two_stage_epochs(curve: list[dict]) -> dict:
    """The chosen epochs of the two stages; the two stages of the final run must last as many."""
    head_epochs, finetune_epochs = chosen_stage_epochs(curve)
    final = (sum(r["run"] == "B1 final, head" for r in curve),
             sum(r["run"] == "B2 final, fine-tuning" for r in curve))
    if final != (head_epochs, finetune_epochs):
        raise ValueError(f"epochs {head_epochs} and {finetune_epochs} chosen, final run of {final}")
    return {"head_epochs": head_epochs, "finetune_epochs": finetune_epochs}


@dataclass(frozen=True)
class Family:
    """The runs of one architecture: file names, validation models and how its epochs are chosen."""
    prefix: Callable[..., str]
    models: dict[tuple[str, str], str]
    learned: tuple[str, ...]           # the models compared with the cosine
    epochs: Callable[[list[dict]], dict]
    output: str                        # stem of the summary files


FAMILIES = {"finetuned-resnet": Family(finetuned_resnet_prefix, VALIDATION_MODELS, (FINETUNED,), v1_epochs,
                                       "finetuned-resnet-"),
            "two-stage-resnet": Family(two_stage_resnet_prefix, TWO_STAGE_MODELS, (TWO_STAGE, HEAD_ONLY),
                                       two_stage_epochs, "two-stage-resnet-")}
V1 = FAMILIES["finetuned-resnet"]


def file_path(family: Family, platform_name: str, seed: int, kind: str):
    return RESULTS_DIR / f"{family.prefix(PLATFORMS[platform_name], seed)}{kind}.csv"


def available_seeds(family: Family) -> dict[str, list[int]]:
    """Per machine, the training seeds with every result file."""
    return {platform_name: [seed for seed in TRAINING_SEEDS
                            if all(file_path(family, platform_name, seed, kind).exists() for kind in KINDS)]
            for platform_name in PLATFORMS}


def seed_runs(family: Family, available: dict[str, list[int]]) -> list[dict]:
    """EER per machine, seed, model and aggregation, read from the validation files after checking them."""
    reference = read_csv(RESULTS_DIR / f"{siamese_prefix(PLATFORMS['mac'], 2)}scores.csv")
    rows = []
    for platform_name, seeds in available.items():
        for seed in seeds:
            scores = read_csv(file_path(family, platform_name, seed, "scores"))
            validation = read_csv(file_path(family, platform_name, seed, "validation"))
            check_alignment(reference, scores)
            check_metrics(scores, validation, family.models)
            try:
                epochs = family.epochs(read_csv(file_path(family, platform_name, seed, "curves")))
            except ValueError as error:
                raise ValueError(f"{platform_name} seed {seed}: {error}") from error
            for r in validation:
                rows.append({"platform": platform_name, "seed": seed, "model": r["model"],
                             "aggregation": r["aggregation"], **epochs,
                             **{f"EER_{c}": float(r[f"EER_{c}"]) for c in CONDITIONS},
                             "AUC_combined": float(r["AUC_combined"])})
    return rows


def seed_spread(runs: list[dict], family: Family = V1) -> list[dict]:
    """Per machine with every training seed, model, aggregation and condition: mean, standard deviation,
    minimum and maximum of the EER over the seeds. For the trained networks, also the seeds in which
    their EER is below, equal to or above that of the cosine with the same aggregation."""
    rows = []
    for platform_name in PLATFORMS:
        by_run = {(r["seed"], r["model"], r["aggregation"]): r
                  for r in runs if r["platform"] == platform_name}
        if {seed for seed, _, _ in by_run} != set(TRAINING_SEEDS):
            continue
        for model, aggregation in family.models:
            for condition in CONDITIONS:
                per_seed = np.array([by_run[seed, model, aggregation][f"EER_{condition}"]
                                     for seed in TRAINING_SEEDS])
                row = {"platform": platform_name, "model": model, "aggregation": aggregation,
                       "condition": condition, "mean": round(float(per_seed.mean()), 4),
                       "sd": round(float(per_seed.std(ddof=1)), 4),
                       "min": float(per_seed.min()), "max": float(per_seed.max())}
                if model in family.learned:
                    cosine = np.array([by_run[seed, COSINE, aggregation][f"EER_{condition}"]
                                       for seed in TRAINING_SEEDS])
                    row["seeds_below_cosine"] = int((per_seed < cosine).sum())
                    row["seeds_equal_cosine"] = int((per_seed == cosine).sum())
                    row["seeds_above_cosine"] = int((per_seed > cosine).sum())
                rows.append(row)
    return rows


def bootstrap_outcomes(family: Family, available: dict[str, list[int]]) -> list[dict]:
    """Per machine, aggregation, reference and condition: in how many seeds each bootstrap outcome."""
    rows = []
    for platform_name, seeds in available.items():
        counts: dict[tuple[str, str, str], Counter] = {}
        for seed in seeds:
            for r in read_csv(file_path(family, platform_name, seed, "bootstrap")):
                if r["outcome"] not in OUTCOMES:
                    raise ValueError(f"unexpected bootstrap outcome {r['outcome']!r}")
                key = (r["resnet_aggregation"], r["against"], r["condition"])
                counts.setdefault(key, Counter())[r["outcome"]] += 1
        for (aggregation, against, condition), count in counts.items():
            rows.append({"platform": platform_name, "seeds": len(seeds), "resnet_aggregation": aggregation,
                         "against": against, "condition": condition,
                         **{name.replace(" ", "_"): count[name] for name in OUTCOMES}})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--architecture", choices=list(FAMILIES), default="finetuned-resnet")
    family = FAMILIES[parser.parse_args().architecture]
    available = available_seeds(family)
    for platform_name, seeds in available.items():
        missing = [seed for seed in TRAINING_SEEDS if seed not in seeds]
        if missing:
            print(f"{platform_name}: no complete result files for seeds {missing}")
    if not any(available.values()):
        print("No run to summarize.")
        sys.exit(1)

    runs = seed_runs(family, available)
    print("\nEER per seed (validation)")
    for r in runs:
        epochs = " + ".join(str(v) for k, v in r.items() if "epoch" in k)
        print(f"  {r['platform']:4s} seed {r['seed']:<5d} {r['model'][:28]:28s} {r['aggregation']:4s} "
              f"epochs {epochs:7s} " + "  ".join(f"{c} {r[f'EER_{c}']:.4f}" for c in CONDITIONS))
    spread = seed_spread(runs, family)
    if spread:
        print(f"\nseeds {TRAINING_SEEDS}: EER mean ± sd [min; max]; seeds below / equal / above the cosine")
        for r in spread:
            versus = (f"  {r['seeds_below_cosine']}/{r['seeds_equal_cosine']}/{r['seeds_above_cosine']}"
                      if r["model"] in family.learned else "")
            print(f"  {r['platform']:4s} {r['model'][:28]:28s} {r['aggregation']:4s} {r['condition']:16s} "
                  f"{r['mean']:.4f} ± {r['sd']:.4f} [{r['min']:.4f}; {r['max']:.4f}]{versus}")
    outcomes = bootstrap_outcomes(family, available)
    print("\nbootstrap: seeds per outcome (" + " / ".join(OUTCOMES) + ")")
    for r in outcomes:
        print(f"  {r['platform']:4s} {r['resnet_aggregation']:4s} {r['against'][:27]:27s} "
              f"{r['condition']:16s} " + " / ".join(str(r[name.replace(' ', '_')]) for name in OUTCOMES))
    write_csv(runs, RESULTS_DIR / f"{family.output}seeds.csv")
    if spread:
        write_csv(spread, RESULTS_DIR / f"{family.output}seed-spread.csv")
    write_csv(outcomes, RESULTS_DIR / f"{family.output}seed-bootstrap.csv")


if __name__ == "__main__":
    main()
