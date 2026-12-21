"""The same siamese network on two machines (Mac with MPS, RTX 3070 with CUDA): how much the numbers move.

Reads the Mac and CUDA result files of both attempts and compares checks,
chosen epoch, dead channels and EER, with a paired bootstrap on the same
737 decisions. With the adopted network trained on every seed of
TRAINING_SEEDS on both machines, it also compares how much the EER moves
between two trainings that differ only in the seed and between two that differ
only in the machine. Trains nothing.

    python -m src.experiments.platform_comparison               both comparisons
    python -m src.experiments.platform_comparison --skip-seeds  only the two machines with SEED
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from src.config import RESULTS_DIR, SEED, TRAINING_SEEDS, siamese_prefix
from src.evaluation.bootstrap import bootstrap_eer_diff, outcome
from src.evaluation.metrics import condition_masks, eer, validation_report
from src.tables import read_csv, write_csv

PLATFORMS = {"mac": "mps", "3070": "cuda"}
SCORE_COLUMNS = ("cnn_mean", "cnn_max", "initial_mean", "initial_max")
CONDITIONS = ("combined", "clean", "skilled", "density_matched")
# validation rows of every siamese run, and the score column each one is computed from
VALIDATION_MODELS = {("siamese cnn", "mean"): "cnn_mean", ("siamese cnn", "max"): "cnn_max",
                     ("random-weight embedding, cosine", "mean"): "initial_mean",
                     ("random-weight embedding, cosine", "max"): "initial_max"}


def file_name(platform_name: str, attempt: int, kind: str, seed: int = SEED) -> str:
    return f"{siamese_prefix(PLATFORMS[platform_name], attempt, seed)}{kind}.csv"


def missing_files(kinds=("curves", "scores", "dead-channels")) -> list[str]:
    """Files the comparison needs; checks and environment are informative only."""
    expected = [file_name(platform_name, attempt, kind)
                for platform_name in PLATFORMS for attempt in (1, 2) for kind in kinds]
    return [name for name in expected if not (RESULTS_DIR / name).exists()]


def read_if_present(name: str) -> list[dict]:
    if (RESULTS_DIR / name).exists():
        return read_csv(RESULTS_DIR / name)
    return [{"check": "MISSING FILE", "key": "MISSING FILE", "value": name}]


def check_alignment(mac: list[dict], cuda: list[dict]) -> None:
    """Both machines must have evaluated the same decisions, with the same features."""
    keys = ("decision", "query", "claimed_signer", "kind", "label")
    if len(mac) != len(cuda) or any(tuple(mac_row[k] for k in keys) != tuple(cuda_row[k] for k in keys)
                                    for mac_row, cuda_row in zip(mac, cuda)):
        raise ValueError("the two platforms did not evaluate the same decisions")
    if any(mac_row["ink_gap"] != cuda_row["ink_gap"] for mac_row, cuda_row in zip(mac, cuda)):
        raise ValueError("different ink gap: features differ between machines; copy features.npz from the Mac")


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.array([float(r[name]) for r in rows])


def rank_correlation(scores: np.ndarray, other_scores: np.ndarray) -> float | None:
    """Spearman correlation, average ranks for ties; None when either vector is constant."""
    if np.ptp(scores) == 0 or np.ptp(other_scores) == 0:
        return None
    return round(float(spearmanr(scores, other_scores)[0]), 4)


def score_agreement(mac_scores: np.ndarray, cuda_scores: np.ndarray) -> dict:
    """How far apart the same scores are on the two machines."""
    max_difference = float(np.abs(mac_scores - cuda_scores).max())
    return {"identical_scores": bool(np.array_equal(mac_scores, cuda_scores)),
            "max_score_difference": float(f"{max_difference:.3g}"),
            "rank_correlation": rank_correlation(mac_scores, cuda_scores)}


def compare_scores(mac: list[dict], cuda: list[dict], attempt: int) -> list[dict]:
    check_alignment(mac, cuda)
    labels = np.array([int(r["label"]) for r in mac])
    kinds = np.array([r["kind"] for r in mac], dtype=object)
    gap = column(mac, "ink_gap")
    groups = np.array([int(r["claimed_signer"]) for r in mac])
    rows = []
    for name in SCORE_COLUMNS:
        mac_scores, cuda_scores = column(mac, name), column(cuda, name)
        agreement = score_agreement(mac_scores, cuda_scores)
        for condition, mask in condition_masks(kinds, gap).items():
            result = bootstrap_eer_diff(cuda_scores, mac_scores, labels, groups, mask)
            rows.append({
                "attempt": attempt, "score": name, "condition": condition,
                "EER_mac": round(eer(mac_scores[mask], labels[mask])[0], 4), "EER_3070": result["EER"],
                "diff_3070_minus_mac": result["diff"],
                "ci95_low": result["diff_ci95"][0], "ci95_high": result["diff_ci95"][1],
                "outcome": outcome(result["diff_ci95"], "3070 lower", "mac lower"),
                **agreement,
            })
    return rows


def chosen_epoch(curve: list[dict]) -> int:
    selection = [r for r in curve if r["run"] == "A selection"]
    return int(min(selection, key=lambda r: float(r["loss_selection"]))["epoch"])


def missing_seed_files() -> list[str]:
    expected = [file_name(platform_name, 2, kind, seed) for platform_name in PLATFORMS
                for seed in TRAINING_SEEDS for kind in ("validation", "scores", "curves")]
    return [name for name in expected if not (RESULTS_DIR / name).exists()]


def check_metrics(scores: list[dict], validation: list[dict]) -> None:
    """Each expected model once in the validation rows, with the EER and AUC of its per-decision scores."""
    found = [(r["model"], r["aggregation"]) for r in validation]
    if sorted(found) != sorted(VALIDATION_MODELS):
        raise ValueError(f"validation rows {found}, expected each of {list(VALIDATION_MODELS)} once")
    labels = np.array([int(r["label"]) for r in scores])
    kinds = np.array([r["kind"] for r in scores], dtype=object)
    for r in validation:
        report = validation_report(column(scores, VALIDATION_MODELS[r["model"], r["aggregation"]]),
                                   labels, kinds, column(scores, "ink_gap"))
        for field, value in report.items():
            if float(r[field]) != value:
                raise ValueError(f"{r['model']} {r['aggregation']} {field}: {r[field]} in the validation "
                                 f"file, {value} from the scores")


def seed_runs() -> list[dict]:
    """EER of the adopted network for every machine and training seed, on the same decisions.

    The metrics are read from the validation files after checking them against the scores.
    """
    reference = read_csv(RESULTS_DIR / file_name("mac", 2, "scores"))
    rows = []
    for platform_name in PLATFORMS:
        for seed in TRAINING_SEEDS:
            scores = read_csv(RESULTS_DIR / file_name(platform_name, 2, "scores", seed))
            validation = read_csv(RESULTS_DIR / file_name(platform_name, 2, "validation", seed))
            check_alignment(reference, scores)
            check_metrics(scores, validation)
            epoch = chosen_epoch(read_csv(RESULTS_DIR / file_name(platform_name, 2, "curves", seed)))
            for r in validation:
                rows.append({"platform": platform_name, "seed": seed, "model": r["model"],
                             "aggregation": r["aggregation"], "chosen_epoch": epoch,
                             **{f"EER_{c}": float(r[f"EER_{c}"]) for c in CONDITIONS},
                             "AUC_combined": float(r["AUC_combined"])})
    return rows


def seed_spread(runs: list[dict]) -> list[dict]:
    """Per model, aggregation and condition: mean and standard deviation over the seeds on each
    machine, and the mean absolute EER difference between two trainings that differ only in the
    seed (same machine) or only in the machine (same seed). The signed difference is 3070 minus Mac.

    `runs` must hold every machine, seed and validation model exactly once.
    """
    keys = [(r["platform"], r["seed"], r["model"], r["aggregation"]) for r in runs]
    expected = {(p, s, m, a) for p in PLATFORMS for s in TRAINING_SEEDS for m, a in VALIDATION_MODELS}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("seed runs must cover every machine, seed and model exactly once")
    rows = []
    for model, aggregation in dict.fromkeys((r["model"], r["aggregation"]) for r in runs):
        selected = {(r["platform"], r["seed"]): r for r in runs
                    if (r["model"], r["aggregation"]) == (model, aggregation)}
        for condition in CONDITIONS:
            values = {key: r[f"EER_{condition}"] for key, r in selected.items()}
            row = {"model": model, "aggregation": aggregation, "condition": condition}
            for platform_name in PLATFORMS:
                per_seed = np.array([values[platform_name, seed] for seed in TRAINING_SEEDS])
                row[f"mean_{platform_name}"] = round(float(per_seed.mean()), 4)
                row[f"sd_{platform_name}"] = round(float(per_seed.std(ddof=1)), 4)
            every = np.array(list(values.values()))
            row["min_all"], row["max_all"] = float(every.min()), float(every.max())
            row["abs_diff_between_seeds"] = round(float(np.mean(
                [abs(values[p, s] - values[p, t]) for p in PLATFORMS
                 for s, t in combinations(TRAINING_SEEDS, 2)])), 4)
            row["abs_diff_between_machines"] = round(float(np.mean(
                [abs(values["mac", s] - values["3070", s]) for s in TRAINING_SEEDS])), 4)
            signed = [values["3070", s] - values["mac", s] for s in TRAINING_SEEDS]
            row["mean_diff_3070_minus_mac"] = round(float(np.mean(signed)), 4)
            row["seeds_3070_lower"] = sum(d < 0 for d in signed)
            row["seeds_mac_lower"] = sum(d > 0 for d in signed)
            rows.append(row)
    return rows


def seed_score_agreement() -> list[dict]:
    """For every training seed, how far apart the per-decision scores are on the two machines."""
    rows = []
    for seed in TRAINING_SEEDS:
        mac = read_csv(RESULTS_DIR / file_name("mac", 2, "scores", seed))
        cuda = read_csv(RESULTS_DIR / file_name("3070", 2, "scores", seed))
        check_alignment(mac, cuda)
        rows += [{"seed": seed, "score": name, **score_agreement(column(mac, name), column(cuda, name))}
                 for name in SCORE_COLUMNS]
    return rows


def print_side_by_side(title: str, mac: list[dict], cuda: list[dict], key: str, value: str) -> None:
    print(f"\n{title}")
    mac_values = {r[key]: r[value] for r in mac}
    cuda_values = {r[key]: r[value] for r in cuda}
    for name in dict.fromkeys(list(mac_values) + list(cuda_values)):
        print(f"  {name[:62]:62s} {str(mac_values.get(name, '—'))[:24]:>24s}  "
              f"{str(cuda_values.get(name, '—'))[:24]:>24s}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-seeds", action="store_true",
                        help="compare only the two machines with SEED; the seed files are not rewritten")
    args = parser.parse_args()
    missing_seeds = [] if args.skip_seeds else missing_seed_files()
    if missing_seeds:
        print("Missing files of the seed comparison:")
        for name in missing_seeds:
            print(f"  results/{name}")
        print("Each machine writes them with `python -m src.experiments.siamese_cnn --seed N`; "
              "`--skip-seeds` runs only the comparison of the two machines.")
        sys.exit(1)
    missing = missing_files()
    if missing:
        print("Missing files from one of the platforms:")
        for name in missing:
            print(f"  results/{name}")
        print("Each machine writes them with `python -m src.experiments.siamese_cnn --checks` and "
              "`python -m src.experiments.siamese_cnn`, with and without `--attempt 1`.")
        sys.exit(1)
    for name in missing_files(("checks", "environment")):
        print(f"WARNING: results/{name} is missing; the comparison of the numbers still runs")

    rows = []
    for attempt in (2, 1):
        print_side_by_side(f"attempt {attempt}: environment{' ' * 44}mac{' ' * 22}3070",
                           read_if_present(file_name("mac", attempt, "environment")),
                           read_if_present(file_name("3070", attempt, "environment")), "key", "value")
        print_side_by_side(f"attempt {attempt}: checks", read_if_present(file_name("mac", attempt, "checks")),
                           read_if_present(file_name("3070", attempt, "checks")), "check", "value")
        mac_curve = read_csv(RESULTS_DIR / file_name("mac", attempt, "curves"))
        cuda_curve = read_csv(RESULTS_DIR / file_name("3070", attempt, "curves"))
        print(f"  chosen epoch: mac {chosen_epoch(mac_curve)}, 3070 {chosen_epoch(cuda_curve)}")
        mac_dead = {(r["network"], r["layer"]): r["never_active"]
                    for r in read_csv(RESULTS_DIR / file_name("mac", attempt, "dead-channels"))}
        cuda_dead = {(r["network"], r["layer"]): r["never_active"]
                     for r in read_csv(RESULTS_DIR / file_name("3070", attempt, "dead-channels"))}
        print("  never-active channels (net, layer): " + "; ".join(
            f"{network} {layer}: {mac_dead[network, layer]} vs {cuda_dead.get((network, layer), '—')}"
            for network, layer in mac_dead))
        attempt_rows = compare_scores(read_csv(RESULTS_DIR / file_name("mac", attempt, "scores")),
                                      read_csv(RESULTS_DIR / file_name("3070", attempt, "scores")), attempt)
        attempt_rows = [{**r, "epoch_mac": chosen_epoch(mac_curve), "epoch_3070": chosen_epoch(cuda_curve)}
                        for r in attempt_rows]
        for r in attempt_rows:
            print(f"  {r['score']:15s} {r['condition']:16s} mac {r['EER_mac']:.4f}  "
                  f"3070 {r['EER_3070']:.4f}  diff {r['diff_3070_minus_mac']:+.4f} "
                  f"[{r['ci95_low']:+.4f}; {r['ci95_high']:+.4f}]  {r['outcome']}")
        rows += attempt_rows
    write_csv(rows, RESULTS_DIR / "platform-comparison.csv")
    if args.skip_seeds:
        return

    runs = seed_runs()
    spread = seed_spread(runs)
    print(f"\nadopted network, seeds {TRAINING_SEEDS}: EER mean ± sd per machine; "
          "mean |difference| changing only the seed or only the machine")
    for r in spread:
        print(f"  {r['model'][:31]:31s} {r['aggregation']:4s} {r['condition']:16s} "
              f"mac {r['mean_mac']:.4f} ± {r['sd_mac']:.4f}  "
              f"3070 {r['mean_3070']:.4f} ± {r['sd_3070']:.4f}  "
              f"seed {r['abs_diff_between_seeds']:.4f}  machine {r['abs_diff_between_machines']:.4f}  "
              f"3070 - mac {r['mean_diff_3070_minus_mac']:+.4f} "
              f"(3070 lower {r['seeds_3070_lower']}, mac lower {r['seeds_mac_lower']})")
    agreement = seed_score_agreement()
    print("\nper-decision scores, mac vs 3070, same seed")
    for r in agreement:
        print(f"  seed {r['seed']:<5d} {r['score']:13s} identical {r['identical_scores']!s:5s}  "
              f"max difference {r['max_score_difference']:.3g}  rank correlation {r['rank_correlation']}")
    write_csv(runs, RESULTS_DIR / "phase5-seeds.csv")
    write_csv(spread, RESULTS_DIR / "phase5-seed-spread.csv")
    write_csv(agreement, RESULTS_DIR / "phase5-seed-score-agreement.csv")


if __name__ == "__main__":
    main()
