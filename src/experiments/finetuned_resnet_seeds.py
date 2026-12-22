"""The fine-tuned ResNet over the training seeds: EER per seed, mean and spread, bootstrap outcomes.

Reads the files each machine wrote with
`python -m src.experiments.siamese_cnn --architecture finetuned-resnet --seed N`, checks the
metrics against the per-decision scores and the decisions against those of the siamese CNN.
Mean and standard deviation only for a machine with every seed of TRAINING_SEEDS. Trains nothing.

    python -m src.experiments.finetuned_resnet_seeds
"""
from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from src.config import RESULTS_DIR, TRAINING_SEEDS, finetuned_resnet_prefix, siamese_prefix
from src.evaluation.bootstrap import NOT_SIGNIFICANT
from src.evaluation.run_files import CONDITIONS, check_alignment, check_metrics, chosen_epoch
from src.tables import read_csv, write_csv

PLATFORMS = {"mac": "mps", "3070": "cuda"}
FINETUNED = "finetuned resnet"
COSINE = "pretrained embedding, cosine"
# validation rows of every run, and the score column each one is computed from
VALIDATION_MODELS = {(FINETUNED, "mean"): "resnet_mean", (FINETUNED, "max"): "resnet_max",
                     (COSINE, "mean"): "initial_mean", (COSINE, "max"): "initial_max"}
OUTCOMES = ("resnet worse", NOT_SIGNIFICANT, "resnet better")
KINDS = ("validation", "scores", "curves", "bootstrap")


def file_path(platform_name: str, seed: int, kind: str):
    return RESULTS_DIR / f"{finetuned_resnet_prefix(PLATFORMS[platform_name], seed)}{kind}.csv"


def available_seeds() -> dict[str, list[int]]:
    """Per machine, the training seeds with every result file."""
    return {platform_name: [seed for seed in TRAINING_SEEDS
                            if all(file_path(platform_name, seed, kind).exists() for kind in KINDS)]
            for platform_name in PLATFORMS}


def seed_runs(available: dict[str, list[int]]) -> list[dict]:
    """EER per machine, seed, model and aggregation, read from the validation files after checking them."""
    reference = read_csv(RESULTS_DIR / f"{siamese_prefix(PLATFORMS['mac'], 2)}scores.csv")
    rows = []
    for platform_name, seeds in available.items():
        for seed in seeds:
            scores = read_csv(file_path(platform_name, seed, "scores"))
            validation = read_csv(file_path(platform_name, seed, "validation"))
            check_alignment(reference, scores)
            check_metrics(scores, validation, VALIDATION_MODELS)
            curve = read_csv(file_path(platform_name, seed, "curves"))
            epoch = chosen_epoch(curve)
            final_epochs = sum(r["run"] == "B final" for r in curve)
            if final_epochs != epoch:
                raise ValueError(f"{platform_name} seed {seed}: epoch {epoch} chosen, "
                                 f"final run of {final_epochs}")
            for r in validation:
                rows.append({"platform": platform_name, "seed": seed, "model": r["model"],
                             "aggregation": r["aggregation"], "chosen_epoch": epoch,
                             **{f"EER_{c}": float(r[f"EER_{c}"]) for c in CONDITIONS},
                             "AUC_combined": float(r["AUC_combined"])})
    return rows


def seed_spread(runs: list[dict]) -> list[dict]:
    """Per machine with every training seed, model, aggregation and condition: mean, standard deviation,
    minimum and maximum of the EER over the seeds. For the fine-tuned network, also the seeds in which
    its EER is below, equal to or above that of the cosine with the same aggregation."""
    rows = []
    for platform_name in PLATFORMS:
        by_run = {(r["seed"], r["model"], r["aggregation"]): r
                  for r in runs if r["platform"] == platform_name}
        if {seed for seed, _, _ in by_run} != set(TRAINING_SEEDS):
            continue
        for model, aggregation in VALIDATION_MODELS:
            for condition in CONDITIONS:
                per_seed = np.array([by_run[seed, model, aggregation][f"EER_{condition}"]
                                     for seed in TRAINING_SEEDS])
                row = {"platform": platform_name, "model": model, "aggregation": aggregation,
                       "condition": condition, "mean": round(float(per_seed.mean()), 4),
                       "sd": round(float(per_seed.std(ddof=1)), 4),
                       "min": float(per_seed.min()), "max": float(per_seed.max())}
                if model == FINETUNED:
                    cosine = np.array([by_run[seed, COSINE, aggregation][f"EER_{condition}"]
                                       for seed in TRAINING_SEEDS])
                    row["seeds_below_cosine"] = int((per_seed < cosine).sum())
                    row["seeds_equal_cosine"] = int((per_seed == cosine).sum())
                    row["seeds_above_cosine"] = int((per_seed > cosine).sum())
                rows.append(row)
    return rows


def bootstrap_outcomes(available: dict[str, list[int]]) -> list[dict]:
    """Per machine, aggregation, reference and condition: in how many seeds each bootstrap outcome."""
    rows = []
    for platform_name, seeds in available.items():
        counts: dict[tuple[str, str, str], Counter] = {}
        for seed in seeds:
            for r in read_csv(file_path(platform_name, seed, "bootstrap")):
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
    available = available_seeds()
    for platform_name, seeds in available.items():
        missing = [seed for seed in TRAINING_SEEDS if seed not in seeds]
        if missing:
            print(f"{platform_name}: no complete result files for seeds {missing}")
    if not any(available.values()):
        print("No fine-tuned ResNet run to summarize.")
        sys.exit(1)

    runs = seed_runs(available)
    print("\nEER per seed (validation)")
    for r in runs:
        print(f"  {r['platform']:4s} seed {r['seed']:<5d} {r['model'][:28]:28s} {r['aggregation']:4s} "
              f"epoch {r['chosen_epoch']:<2d} " + "  ".join(f"{c} {r[f'EER_{c}']:.4f}" for c in CONDITIONS))
    spread = seed_spread(runs)
    if spread:
        print(f"\nseeds {TRAINING_SEEDS}: EER mean ± sd [min; max]; seeds below / equal / above the cosine")
        for r in spread:
            versus = (f"  {r['seeds_below_cosine']}/{r['seeds_equal_cosine']}/{r['seeds_above_cosine']}"
                      if r["model"] == FINETUNED else "")
            print(f"  {r['platform']:4s} {r['model'][:28]:28s} {r['aggregation']:4s} {r['condition']:16s} "
                  f"{r['mean']:.4f} ± {r['sd']:.4f} [{r['min']:.4f}; {r['max']:.4f}]{versus}")
    outcomes = bootstrap_outcomes(available)
    print("\nbootstrap: seeds per outcome (" + " / ".join(OUTCOMES) + ")")
    for r in outcomes:
        print(f"  {r['platform']:4s} {r['resnet_aggregation']:4s} {r['against'][:27]:27s} "
              f"{r['condition']:16s} " + " / ".join(str(r[name.replace(' ', '_')]) for name in OUTCOMES))
    write_csv(runs, RESULTS_DIR / "finetuned-resnet-seeds.csv")
    if spread:
        write_csv(spread, RESULTS_DIR / "finetuned-resnet-seed-spread.csv")
    write_csv(outcomes, RESULTS_DIR / "finetuned-resnet-seed-bootstrap.csv")


if __name__ == "__main__":
    main()
