"""The saved models on the test set, opened once, and the comparisons between them.

    python -m src.experiments.test_evaluation --checks    validation only: every saved model must
                                                          reproduce its published validation scores
    python -m src.experiments.test_evaluation             the same checks, then the test and the
                                                          number of references, on this machine
    python -m src.experiments.test_evaluation --compare   paired bootstrap of the comparisons and
                                                          spread over the seeds, from the files of
                                                          both machines; loads no model

Each machine scores its own models: on the Mac (MPS) the methods without
learning, the classic models and the CNN as a platform control; on CUDA the
networks with their three training seeds and the pretrained ResNet. Nothing is
trained. The threshold of each model is chosen on validation and applied
unchanged to the test. The test decisions are built only after every check has
passed, and only if this machine's test files do not exist yet.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from src.config import (MODELS_DIR, RESULTS_DIR, SEED, SPLIT_PATH, TRAINING_SEEDS, finetuned_resnet_checkpoint,
                        finetuned_resnet_prefix, siamese_checkpoint, siamese_prefix,
                        two_stage_resnet_checkpoint, two_stage_resnet_prefix)
from src.data.masks import CACHE as MASKS_CACHE
from src.data.masks import centered_masks
from src.data.pair_data import EvalData, eval_data, ink_gaps, load_eval_data
from src.data.pairs import reference_sweep_decisions
from src.data.splits import load_split, train_images
from src.environment import environment_rows
from src.evaluation.bootstrap import bootstrap_eer_diff, outcome
from src.evaluation.metrics import (aggregate_rows, auc_roc, condition_masks, eer, metrics_at, pick_threshold,
                                    validation_report)
from src.evaluation.run_files import CONDITIONS, check_alignment, column
from src.features.handcrafted import CACHE as FEATURES_CACHE
from src.features.handcrafted import GRAY_LEVEL_NAMES, add_pair_maps, compress_hog, load_features
from src.features.pair_features import PAIR_NAMES, pair_matrix, pair_similarities
from src.legacy import existing
from src.models.classic import pair_scores as classic_pair_scores
from src.models.siamese import CNN, FINETUNED_RESNET, TWO_STAGE_RESNET, load_checkpoint, resnet_weights_path
from src.tables import read_csv, write_csv
from src.training.siamese import (RESNET_EVAL_BATCH, TrainingSetup, choose_device, evaluation_precision,
                                  pair_probabilities, to_device, untrained_cosine)

PLATFORMS = ("mps", "cuda")
SCORE_TOLERANCE = 1e-6           # recomputed against published validation scores
REFERENCE_COUNTS = (1, 3, 5, 7, 10)
SWEEP_AGGREGATIONS = ("mean", "max", "min")
BASE_REFERENCES = 5
SWEEP_FAMILIES = ("hog_cosine", "rf_both", "cnn")
SEEDED_FAMILIES = ("cnn", "random_cnn", "finetuned_resnet", "two_stage_resnet")
CLASSIC_VALIDATION = RESULTS_DIR / "phase4-validation.csv"
FROZEN_RESNET_VALIDATION = RESULTS_DIR / "frozen-resnet.csv"
# id, system family and platform, reference family and platform; seeded families are compared seed by seed
PRIMARY = (("C1", "rf_both", "mps", "hog_cosine", "mps"),
           ("C2", "rf_both", "mps", "rf_no_pressure", "mps"),
           ("C3", "cnn", "cuda", "rf_no_pressure", "mps"),
           ("C4", "cnn", "cuda", "resnet_cosine", "cuda"))
SECONDARY = (("S1", "svm_both", "mps", "rf_both", "mps"),
             ("S2", "finetuned_resnet", "cuda", "resnet_cosine", "cuda"),
             ("S3", "two_stage_resnet", "cuda", "resnet_cosine", "cuda"),
             ("S4", "cnn", "cuda", "random_cnn", "cuda"),
             ("S5", "cnn", "cuda", "cnn", "mps"))


@dataclass(frozen=True)
class TestModel:
    """A model of the test table: how its pair scores are computed and what it must reproduce on validation."""
    family: str
    aggregation: str
    kind: str                                   # hog, classic, network, untrained
    metrics_file: Path                          # published validation metrics
    metrics_key: dict = field(default_factory=dict)
    seed: int | None = None                     # training seed; None for a model without seeds
    path: Path | None = None                    # saved model or checkpoint
    architecture: str = CNN
    eval_batch: int = RESNET_EVAL_BATCH
    scores_file: Path | None = None             # published per-decision validation scores
    scores_column: str = ""

    @property
    def column(self) -> str:
        return self.family if self.seed is None else f"{self.family}_seed{self.seed}"

    @property
    def init_seed(self) -> int:
        """Seed that initializes the network before the untrained cosine."""
        return SEED if self.seed is None else self.seed


def file_prefix(platform_name: str) -> str:
    return "phase6-" if platform_name == "mps" else f"phase6-{platform_name}-"


def output_path(platform_name: str, name: str) -> Path:
    return RESULTS_DIR / f"{file_prefix(platform_name)}{name}.csv"


def run_eval_batch(prefix: str) -> int:
    """Evaluation batch recorded in a training run's environment file."""
    entries = {r["key"]: r["value"] for r in read_csv(RESULTS_DIR / f"{prefix}environment.csv")}
    return int(entries["eval_batch"])


def network(family: str, seed: int, architecture: str, prefix: str, checkpoint: Path, name: str,
            score_key: str) -> TestModel:
    """A trained network, with the validation row and score column of its training run."""
    return TestModel(family, "max", "network", RESULTS_DIR / f"{prefix}validation.csv",
                     {"model": name, "aggregation": "max"}, seed, checkpoint, architecture,
                     run_eval_batch(prefix), RESULTS_DIR / f"{prefix}scores.csv", f"{score_key}_max")


def machine_models(platform_name: str) -> list[TestModel]:
    """The models this machine scores, each with the published validation results it must reproduce."""
    if platform_name == "mps":
        classic = [("rf_both", "both", "max"), ("svm_both", "both", "mean"),
                   ("rf_no_pressure", "both_no_pressure", "max")]
        return ([TestModel("hog_cosine", "max", "hog", CLASSIC_VALIDATION,
                           {"model": "threshold on hog_cosine", "block": "no learning", "aggregation": "max"}),
                 TestModel("resnet_cosine", "max", "untrained", FROZEN_RESNET_VALIDATION,
                           {"descriptor": "resnet bin_native", "model": "cosine threshold", "aggregation": "max"},
                           architecture=FINETUNED_RESNET)]
                + [TestModel(name, aggregation, "classic", CLASSIC_VALIDATION,
                             {"model": name, "block": block, "aggregation": aggregation},
                             path=MODELS_DIR / f"{name}.joblib")
                   for name, block, aggregation in classic]
                + [network("cnn", seed, CNN, siamese_prefix("mps", 2, seed),
                           siamese_checkpoint("mps", 2, seed), "siamese cnn", "cnn") for seed in TRAINING_SEEDS])
    v1_reference = finetuned_resnet_prefix("cuda", SEED)
    models = [TestModel("resnet_cosine", "max", "untrained", RESULTS_DIR / f"{v1_reference}validation.csv",
                        {"model": "pretrained embedding, cosine", "aggregation": "max"},
                        architecture=FINETUNED_RESNET, eval_batch=run_eval_batch(v1_reference),
                        scores_file=RESULTS_DIR / f"{v1_reference}scores.csv", scores_column="initial_max")]
    for seed in TRAINING_SEEDS:
        prefix = siamese_prefix("cuda", 2, seed)
        cnn = network("cnn", seed, CNN, prefix, siamese_checkpoint("cuda", 2, seed), "siamese cnn", "cnn")
        models += [cnn,
                   dataclasses.replace(cnn, family="random_cnn", kind="untrained", path=None,
                                       metrics_key={"model": "random-weight embedding, cosine",
                                                    "aggregation": "max"}, scores_column="initial_max")]
    for seed in TRAINING_SEEDS:
        models.append(network("finetuned_resnet", seed, FINETUNED_RESNET,
                              finetuned_resnet_prefix("cuda", seed), finetuned_resnet_checkpoint("cuda", seed),
                              "finetuned resnet", "resnet"))
    for seed in TRAINING_SEEDS:
        models.append(network("two_stage_resnet", seed, TWO_STAGE_RESNET,
                              two_stage_resnet_prefix("cuda", seed), two_stage_resnet_checkpoint("cuda", seed),
                              "two-stage resnet", "resnet"))
    return models


class Scorer:
    """Pair scores of the test models; features, masks and models are loaded once, when first needed."""

    def __init__(self, split: dict, device):
        self.split, self.device = split, device
        self._features, self._images, self._models = None, None, {}

    @property
    def features(self) -> dict:
        if self._features is None:
            self._features = compress_hog(add_pair_maps(load_features()), train_images(self.split))
        return self._features

    @property
    def images(self):
        if self._images is None:
            self._images = to_device(centered_masks(), self.device)
        return self._images

    def model(self, test_model: TestModel):
        if test_model.column not in self._models:
            if test_model.kind == "classic":
                self._models[test_model.column] = joblib.load(existing(test_model.path))
            else:
                loaded, info = load_checkpoint(existing(test_model.path), self.device)
                if info["seed"] != test_model.seed or info.get("architecture", CNN) != test_model.architecture:
                    raise ValueError(f"{test_model.path}: seed {info['seed']}, architecture "
                                     f"{info.get('architecture', CNN)}; expected {test_model.seed}, "
                                     f"{test_model.architecture}")
                self._models[test_model.column] = loaded
        return self._models[test_model.column]

    def pair_scores(self, test_model: TestModel, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """One score per comparison, high = same hand."""
        if test_model.kind == "hog":
            return pair_similarities(self.features, left, right)[:, PAIR_NAMES.index("hog_cosine")]
        if test_model.kind == "classic":
            vectors, names = pair_matrix(self.features, left, right, "both")
            if test_model.family == "rf_no_pressure":
                kept = [i for i, name in enumerate(names) if name not in GRAY_LEVEL_NAMES]
                if len(kept) != len(names) - len(GRAY_LEVEL_NAMES):
                    raise ValueError(f"gray-level columns {GRAY_LEVEL_NAMES} not found in the pair vector")
                vectors = vectors[:, kept]
            return classic_pair_scores(self.model(test_model), vectors)
        with evaluation_precision(test_model.architecture):
            if test_model.kind == "network":
                return pair_probabilities(self.model(test_model), self.images, left, right, test_model.eval_batch)
            setup = TrainingSetup(eval_batch=test_model.eval_batch, architecture=test_model.architecture)
            return untrained_cosine(setup, test_model.init_seed, self.images, left, right,
                                    2 * test_model.eval_batch)

    def decision_scores(self, test_model: TestModel, data: EvalData) -> np.ndarray:
        return aggregate_rows(self.pair_scores(test_model, data.left, data.right), data.n_references,
                              test_model.aggregation)


def published_row(path: Path, key: dict) -> dict:
    rows = [r for r in read_csv(path) if all(r[k] == v for k, v in key.items())]
    if len(rows) != 1:
        raise ValueError(f"{path}: {len(rows)} rows match {key}")
    return rows[0]


def check_published_decisions(rows: list[dict], data: EvalData) -> None:
    """The published scores must belong to the same decisions, computed from the same features."""
    expected = [(d.query, d.claimed_signer, d.kind, d.label) for d in data.decisions]
    found = [(int(r["query"]), int(r["claimed_signer"]), r["kind"], int(r["label"])) for r in rows]
    if found != expected:
        raise ValueError("the published scores belong to other decisions")
    if not np.array_equal(column(rows, "ink_gap"), data.ink_gap):
        raise ValueError("different ink gap: the published run used different features")


def reproduction(scores: np.ndarray, data: EvalData, published_metrics: dict,
                 published_scores: np.ndarray | None = None) -> dict:
    """Recomputed validation scores against the published ones: the metrics must be identical and the
    scores, where published, equal within SCORE_TOLERANCE."""
    report = validation_report(scores, data.labels, data.kinds, data.ink_gap)
    mismatched = [name for name, value in report.items() if float(published_metrics[name]) != value]
    difference = None if published_scores is None else float(np.abs(scores - published_scores).max())
    return {"metrics_mismatched": " ".join(mismatched),
            "max_score_difference": "" if difference is None else difference,
            "passed": not mismatched and (difference is None or difference <= SCORE_TOLERANCE)}


def validation_check(scorer: Scorer, test_model: TestModel, val: EvalData) -> tuple[dict, np.ndarray | None]:
    """Check row of one model and its recomputed validation decision scores (None if they cannot be computed)."""
    batch = test_model.eval_batch if test_model.kind in ("network", "untrained") else ""
    row = {"model": test_model.column, "kind": test_model.kind, "eval_batch": batch,
           "reference": test_model.metrics_file.name}
    try:
        scores = scorer.decision_scores(test_model, val)
        published_scores = None
        if test_model.scores_file is not None:
            published = read_csv(test_model.scores_file)
            check_published_decisions(published, val)
            published_scores = column(published, test_model.scores_column)
            row["reference"] += f", {test_model.scores_file.name}:{test_model.scores_column}"
        row.update(reproduction(scores, val, published_row(test_model.metrics_file, test_model.metrics_key),
                                published_scores))
        row["problem"] = ""
        return row, scores
    except (ValueError, KeyError, FileNotFoundError) as error:
        row.update({"metrics_mismatched": "", "max_score_difference": "", "passed": False, "problem": str(error)})
        return row, None


def test_rows(test_model: TestModel, val_scores: np.ndarray, test_scores: np.ndarray, val: EvalData,
              test: EvalData) -> list[dict]:
    """Per condition: validation EER and AUC; on the test EER, AUC and the metrics at the validation threshold."""
    threshold = pick_threshold(val_scores, val.labels)
    val_report = validation_report(val_scores, val.labels, val.kinds, val.ink_gap)
    rows = []
    for condition, mask in condition_masks(test.kinds, test.ink_gap).items():
        rows.append({"model": test_model.column, "family": test_model.family,
                     "seed": "" if test_model.seed is None else test_model.seed,
                     "aggregation": test_model.aggregation, "threshold": threshold, "condition": condition,
                     "EER_validation": val_report[f"EER_{condition}"],
                     "AUC_validation": val_report[f"AUC_{condition}"],
                     "EER_test": round(eer(test_scores[mask], test.labels[mask])[0], 4),
                     "AUC_test": round(auc_roc(test_scores[mask], test.labels[mask]), 4),
                     **metrics_at(test_scores[mask], test.labels[mask], threshold).row()})
    return rows


def score_rows(set_name: str, data: EvalData, scores: dict[str, np.ndarray]) -> list[dict]:
    return [{"set": set_name, "decision": i, "query": d.query, "claimed_signer": d.claimed_signer,
             "true_signer": d.true_signer, "kind": d.kind, "label": d.label, "ink_gap": float(data.ink_gap[i]),
             **{name: float(values[i]) for name, values in scores.items()}}
            for i, d in enumerate(data.decisions)]


def truncated(sweep: EvalData, k: int, ink_fraction: np.ndarray) -> EvalData:
    """The same decisions with their first k references."""
    decisions = [dataclasses.replace(d, references=d.references[:k]) for d in sweep.decisions]
    left, right = (values.reshape(-1, sweep.n_references)[:, :k].ravel() for values in (sweep.left, sweep.right))
    return EvalData(decisions, left, right, sweep.labels, sweep.kinds, ink_gaps(decisions, ink_fraction), k)


def reference_sweep(test_model: TestModel, pair_scores: np.ndarray, sweep: EvalData,
                    ink_fraction: np.ndarray) -> tuple[list[dict], list[dict]]:
    """EER and AUC for each number of references and aggregation; bootstrap of more references against
    BASE_REFERENCES with the model's aggregation, on the conditions of BASE_REFERENCES."""
    scores = pair_scores.reshape(-1, sweep.n_references)
    rows, decision_scores, base = [], {}, None
    for k in REFERENCE_COUNTS:
        data = truncated(sweep, k, ink_fraction)
        if k == BASE_REFERENCES:
            base = data
        for aggregation in SWEEP_AGGREGATIONS:
            values = aggregate_rows(scores[:, :k].ravel(), k, aggregation)
            if aggregation == test_model.aggregation:
                decision_scores[k] = values
            for condition, mask in condition_masks(data.kinds, data.ink_gap).items():
                rows.append({"model": test_model.column, "family": test_model.family,
                             "seed": "" if test_model.seed is None else test_model.seed, "references": k,
                             "aggregation": aggregation, "condition": condition, "n": int(mask.sum()),
                             "EER": round(eer(values[mask], data.labels[mask])[0], 4),
                             "AUC": round(auc_roc(values[mask], data.labels[mask]), 4)})
    bootstrap_rows = []
    for k in REFERENCE_COUNTS:
        if k <= BASE_REFERENCES:
            continue
        for condition, mask in condition_masks(base.kinds, base.ink_gap).items():
            result = bootstrap_eer_diff(decision_scores[k], decision_scores[BASE_REFERENCES], base.labels,
                                        base.groups, mask)
            bootstrap_rows.append({"model": test_model.column, "family": test_model.family,
                                   "seed": "" if test_model.seed is None else test_model.seed,
                                   "aggregation": test_model.aggregation, "references": k,
                                   "against": BASE_REFERENCES, "condition": condition, "EER": result["EER"],
                                   "EER_ci95": json.dumps(result["EER_ci95"]), "diff": result["diff"],
                                   "diff_ci95": json.dumps(result["diff_ci95"]),
                                   "outcome": outcome(result["diff_ci95"], f"{k} better",
                                                      f"{BASE_REFERENCES} better")})
    return rows, bootstrap_rows


def environment(platform_name: str, device, models: list[TestModel]) -> list[dict]:
    inputs = {"split": SPLIT_PATH, "centered_masks": existing(MASKS_CACHE), "features": FEATURES_CACHE}
    if any(m.architecture != CNN for m in models):
        inputs["resnet_weights"] = resnet_weights_path()
    inputs.update({m.column: existing(m.path) for m in models if m.path is not None})
    rows = environment_rows(device, "per model, in the checks file", inputs)
    return rows + [{"key": "models", "value": " ".join(m.column for m in models)}]


def run(platform_name: str, checks_only: bool) -> None:
    models = machine_models(platform_name)
    missing = [str(m.path) for m in models if m.path is not None and not existing(m.path).exists()]
    if missing:
        sys.exit("missing saved models: " + ", ".join(missing) + ". Stop and decide together: nothing is retrained.")
    scores_path = output_path(platform_name, "scores")
    if not checks_only and scores_path.exists():
        sys.exit(f"{scores_path} exists: the test of this machine has been opened already.")
    device = choose_device()
    split = load_split()
    ink_fraction = load_features()["ink"][:, 0]
    val = load_eval_data(split, "val", ink_fraction)
    scorer = Scorer(split, device)

    print(f"validation: {len(models)} models on {len(val.decisions)} decisions, {device}")
    check_rows, val_scores = [], {}
    for test_model in models:
        row, scores = validation_check(scorer, test_model, val)
        check_rows.append(row)
        if scores is not None:
            val_scores[test_model.column] = scores
        print(f"  {row['model']:26s} passed {str(row['passed']):5s} score difference "
              f"{row['max_score_difference']!s:22s} {row['metrics_mismatched']} {row['problem']}")
    write_csv(check_rows, output_path(platform_name, "checks"))
    write_csv(environment(platform_name, device, models), output_path(platform_name, "environment"))
    if not all(r["passed"] for r in check_rows):
        sys.exit("a model does not reproduce its validation results: the test stays closed.")
    if checks_only:
        return

    test = load_eval_data(split, "test", ink_fraction)
    sweep = eval_data(reference_sweep_decisions(split, "test", max(REFERENCE_COUNTS)), ink_fraction)
    print(f"\ntest: {len(test.decisions)} decisions; references sweep: {len(sweep.decisions)} decisions")
    test_scores, result_rows, sweep_rows, sweep_bootstrap = {}, [], [], []
    for test_model in models:
        test_scores[test_model.column] = scorer.decision_scores(test_model, test)
        result_rows += test_rows(test_model, val_scores[test_model.column], test_scores[test_model.column],
                                 val, test)
        if test_model.family in SWEEP_FAMILIES and (test_model.family != "cnn" or platform_name == "cuda"):
            rows, bootstrap_rows = reference_sweep(test_model, scorer.pair_scores(test_model, sweep.left,
                                                                                   sweep.right),
                                                   sweep, ink_fraction)
            sweep_rows += rows
            sweep_bootstrap += bootstrap_rows
    for r in result_rows:
        if r["condition"] == "combined":
            print(f"  {r['model']:26s} threshold {r['threshold']:.6g}  EER validation {r['EER_validation']:.4f}"
                  f"  test {r['EER_test']:.4f}  HTER at the threshold {r['HTER']:.4f}")
    write_csv(score_rows("validation", val, val_scores) + score_rows("test", test, test_scores), scores_path)
    write_csv(result_rows, output_path(platform_name, "test"))
    write_csv(sweep_rows, output_path(platform_name, "references"))
    write_csv(sweep_bootstrap, output_path(platform_name, "references-bootstrap"))


def score_column(rows: list[dict], family: str, seed: int | None) -> np.ndarray:
    return column(rows, family if family not in SEEDED_FAMILIES else f"{family}_seed{seed}")


def comparison_rows(test_rows_by_platform: dict[str, list[dict]]) -> list[dict]:
    """Paired bootstrap on the test signers for the primary and secondary comparisons, seed by seed."""
    reference_rows = test_rows_by_platform["mps"]
    check_alignment(reference_rows, test_rows_by_platform["cuda"])
    labels = np.array([int(r["label"]) for r in reference_rows])
    kinds = np.array([r["kind"] for r in reference_rows], dtype=object)
    groups = np.array([int(r["claimed_signer"]) for r in reference_rows])
    masks = condition_masks(kinds, column(reference_rows, "ink_gap"))
    rows = []
    for group, comparisons in (("primary", PRIMARY), ("secondary", SECONDARY)):
        for name, system, system_platform, reference, reference_platform in comparisons:
            seeds = TRAINING_SEEDS if system in SEEDED_FAMILIES or reference in SEEDED_FAMILIES else (None,)
            for seed in seeds:
                system_scores = score_column(test_rows_by_platform[system_platform], system, seed)
                reference_scores = score_column(test_rows_by_platform[reference_platform], reference, seed)
                for condition, mask in masks.items():
                    result = bootstrap_eer_diff(system_scores, reference_scores, labels, groups, mask)
                    rows.append({"comparison": name, "group": group, "system": system,
                                 "system_platform": system_platform, "reference": reference,
                                 "reference_platform": reference_platform, "seed": "" if seed is None else seed,
                                 "condition": condition, "EER_system": result["EER"],
                                 "EER_system_ci95": json.dumps(result["EER_ci95"]),
                                 "EER_reference": round(eer(reference_scores[mask], labels[mask])[0], 4),
                                 "diff": result["diff"], "diff_ci95": json.dumps(result["diff_ci95"]),
                                 "outcome": outcome(result["diff_ci95"], "system better", "reference better")})
    return rows


def seed_summary(result_rows_by_platform: dict[str, list[dict]]) -> list[dict]:
    """Per machine, seeded family and condition: test and validation EER over the training seeds."""
    rows = []
    for platform_name, result_rows in result_rows_by_platform.items():
        for family in SEEDED_FAMILIES:
            for condition in CONDITIONS:
                selected = [r for r in result_rows if r["family"] == family and r["condition"] == condition]
                if not selected:
                    continue
                if sorted(int(r["seed"]) for r in selected) != sorted(TRAINING_SEEDS):
                    raise ValueError(f"{platform_name} {family}: seeds {[r['seed'] for r in selected]}")
                test_eer = column(selected, "EER_test")
                rows.append({"platform": platform_name, "family": family, "condition": condition,
                             "EER_test_mean": round(float(test_eer.mean()), 4),
                             "EER_test_sd": round(float(test_eer.std(ddof=1)), 4),
                             "EER_test_min": float(test_eer.min()), "EER_test_max": float(test_eer.max()),
                             "EER_validation_mean": round(float(column(selected, "EER_validation").mean()), 4)})
    return rows


def resnet_parity(test_rows_by_platform: dict[str, list[dict]],
                  result_rows_by_platform: dict[str, list[dict]]) -> list[dict]:
    """The pretrained ResNet cosine is scored on both machines: score difference and EER of each."""
    difference = float(np.abs(column(test_rows_by_platform["mps"], "resnet_cosine")
                               - column(test_rows_by_platform["cuda"], "resnet_cosine")).max())
    eers = {p: {r["condition"]: float(r["EER_test"]) for r in rows if r["family"] == "resnet_cosine"}
            for p, rows in result_rows_by_platform.items()}
    return [{"condition": condition, "EER_test_mps": eers["mps"][condition], "EER_test_cuda": eers["cuda"][condition],
             "max_score_difference": difference} for condition in CONDITIONS]


def compare() -> None:
    paths = {p: output_path(p, "scores") for p in PLATFORMS}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        sys.exit("missing test files: " + ", ".join(missing))
    test_rows_by_platform = {p: [r for r in read_csv(path) if r["set"] == "test"] for p, path in paths.items()}
    result_rows_by_platform = {p: read_csv(output_path(p, "test")) for p in PLATFORMS}
    rows = comparison_rows(test_rows_by_platform)
    for r in rows:
        print(f"  {r['comparison']} {r['system']:18s} {r['reference']:16s} {r['seed']!s:5s} {r['condition']:16s} "
              f"EER {r['EER_system']:.4f} vs {r['EER_reference']:.4f}  diff {r['diff']:+.4f} {r['diff_ci95']:18s} "
              f"{r['outcome']}")
    write_csv(rows, RESULTS_DIR / "phase6-comparisons.csv")
    write_csv(seed_summary(result_rows_by_platform), RESULTS_DIR / "phase6-seed-summary.csv")
    write_csv(resnet_parity(test_rows_by_platform, result_rows_by_platform), RESULTS_DIR / "phase6-resnet-parity.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checks", action="store_true", help="validation checks only; the test stays closed")
    mode.add_argument("--compare", action="store_true", help="comparisons from the files of both machines")
    args = parser.parse_args()
    if args.compare:
        compare()
        return
    platform_name = choose_device().type
    if platform_name not in PLATFORMS:
        sys.exit(f"device {platform_name}: the models were evaluated on MPS or CUDA")
    run(platform_name, args.checks)


if __name__ == "__main__":
    main()
