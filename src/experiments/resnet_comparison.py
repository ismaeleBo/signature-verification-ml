"""HOG against the embedding of a frozen ResNet-18, swapped into the same pipeline as the SVMs.

Four levels, on validation except the fourth:
  1. the cosine between descriptors as the only score;
  2. SVM and Random Forest on the `both` block, with the embedding in place of HOG;
  3. paired bootstrap of ResNet against HOG at the same level and classifier;
  4. label prediction from a single signature, at 512, 32 and 6 dimensions,
     on the training and validation signers (test excluded).
The recomputed HOG rows are checked against the saved validation rows of the
classic models.

    python -m src.experiments.resnet_comparison
    python -m src.experiments.resnet_comparison --level4-only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import RESULTS_DIR
from src.data.manifest import load_manifest
from src.data.pair_data import PairData, load_pair_data
from src.data.splits import load_split, train_images
from src.evaluation.bootstrap import bootstrap_eer_diff, outcome
from src.evaluation.metrics import aggregate_rows, condition_masks, validation_report
from src.features.handcrafted import add_pair_maps, compress_hog, load_features
from src.features.pair_features import PAIR_NAMES, pair_matrix, pair_similarities
from src.features.resnet import load_embeddings
from src.models.classic import (RF_GRID, SVM_GRID, decision_scores, fold_hog_embedding, grid_search,
                                rf_model, signer_folds, svm_pipeline, validation_rows)
from src.tables import print_rows, read_csv, write_csv

HOG_LABEL = "hog (phase 4)"


def with_embedding(features: dict, embedding: np.ndarray) -> dict:
    """Copy with HOG replaced by the embedding in both its uses: vector columns and cosine."""
    names = [str(n) for n in features["shape_names"]]
    other = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    out = dict(features)
    out["shape"] = np.concatenate([features["shape"][:, other], embedding], axis=1).astype(np.float32)
    out["shape_names"] = np.array([names[i] for i in other] +
                                  [f"hog_{k}" for k in range(embedding.shape[1])])
    out["hog_fine"] = embedding
    return out


def cosine_rows(features: dict, data: PairData, label: str) -> list[dict]:
    """Level 1: the cosine alone; chamfer and IoU do not depend on the descriptor."""
    similarities = pair_similarities(features, data.val_left, data.val_right)
    cosine = similarities[:, PAIR_NAMES.index("hog_cosine")]
    return [{"descriptor": label, "model": "cosine threshold", "aggregation": aggregate,
             "AUC_pairs": round(float(roc_auc_score(data.val_pair_labels, cosine)), 4),
             **validation_report(aggregate_rows(cosine, data.n_references, aggregate),
                                 data.val_labels, data.val_kinds, data.ink_gap)}
            for aggregate in ("mean", "max")]


def trained_rows(raw_features: dict, data: PairData, folds, label: str,
                 train_ids: list[int]) -> tuple[list[dict], dict]:
    """Level 2: SVM and Random Forest on the `both` block, PCA inside the folds."""
    features = compress_hog(raw_features, train_ids)
    train_vectors, names = pair_matrix(features, data.train_left, data.train_right, "both")
    val_vectors, _ = pair_matrix(features, data.val_left, data.val_right, "both")
    embeddings = [fold_hog_embedding(raw_features, data.train_left, data.train_right, train)
                  for train, _ in folds]
    rows, fitted = [], {}
    for name, estimator, grid in (("svm", svm_pipeline(), SVM_GRID), ("rf", rf_model(), RF_GRID)):
        model, best, _ = grid_search(estimator, grid, train_vectors, names, data, folds, embeddings,
                                     f"{label}/{name}")
        fitted[name] = (model, val_vectors)
        params = json.dumps({k.replace("svc__", ""): v for k, v in best.items()})
        rows += [{"descriptor": label, **r}
                 for r in validation_rows(name, "both", model, val_vectors, data, params)]
    return rows, fitted


def check_hog_reference(rows: list[dict], path: Path) -> None:
    """The six recomputed HOG rows must equal the rows in `path` to the CSV's precision."""
    models = {"cosine threshold": "threshold on hog_cosine", "svm": "svm_both", "rf": "rf_both"}
    reference = {(r["model"], r["aggregation"]): r for r in read_csv(path)}
    expected = {(name, aggregation) for name in models for aggregation in ("mean", "max")}
    if {(r["model"], r["aggregation"]) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("the check needs six distinct HOG configurations")
    for row in rows:
        key = (models[row["model"]], row["aggregation"])
        for field, value in reference[key].items():
            if field.startswith(("AUC_", "EER_")) and float(row[field]) != float(value):
                raise ValueError(f"HOG reference {key}, {field}: {row[field]} vs {value}")


def trained_bootstrap(data: PairData, reference: dict, others: dict[str, dict]) -> list[dict]:
    """Level 3, trained models: ResNet against HOG with the same classifier and aggregation."""
    masks = condition_masks(data.val_kinds, data.ink_gap)
    rows = []
    for label, fitted in others.items():
        for name in ("svm", "rf"):
            for aggregate in ("mean", "max"):
                scores = decision_scores(*fitted[name], data.n_references, aggregate)
                baseline = decision_scores(*reference[name], data.n_references, aggregate)
                for condition, mask in masks.items():
                    result = bootstrap_eer_diff(scores, baseline, data.val_labels, data.val_groups, mask)
                    rows.append({"level": "trained", "descriptor": label, "model": name,
                                 "aggregation": aggregate, "condition": condition,
                                 "EER_resnet": result["EER"], "diff_vs_hog": result["diff"],
                                 "diff_ci95": json.dumps(result["diff_ci95"]),
                                 "outcome": outcome(result["diff_ci95"], "resnet better", "hog better")})
    return rows


def cosine_bootstrap(data: PairData, raw_features: dict, variants: dict[str, dict]) -> list[dict]:
    """Level 3, cosines: ResNet against HOG with the same aggregation."""
    j = PAIR_NAMES.index("hog_cosine")
    masks = condition_masks(data.val_kinds, data.ink_gap)
    hog_cosine = pair_similarities(raw_features, data.val_left, data.val_right)[:, j]
    rows = []
    for variant, features in variants.items():
        resnet_cosine = pair_similarities(features, data.val_left, data.val_right)[:, j]
        for aggregate in ("mean", "max"):
            scores = aggregate_rows(resnet_cosine, data.n_references, aggregate)
            baseline = aggregate_rows(hog_cosine, data.n_references, aggregate)
            for condition, mask in masks.items():
                result = bootstrap_eer_diff(scores, baseline, data.val_labels, data.val_groups, mask)
                rows.append({"level": "no learning", "descriptor": f"resnet {variant}",
                             "model": "cosine threshold", "aggregation": aggregate,
                             "condition": condition, "EER_resnet": result["EER"],
                             "diff_vs_hog": result["diff"],
                             "diff_ci95": json.dumps(result["diff_ci95"]),
                             "outcome": outcome(result["diff_ci95"], "resnet better", "hog better")})
    return rows


def single_signature_accuracy(image_vectors: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                              n_components: int | None) -> tuple[float, float]:
    """Accuracy and AUC predicting the label from one signature, Random Forest with GroupKFold.

    Constant-column filter, scaler and `n_components`-component PCA live inside the pipeline.
    """
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("variance", VarianceThreshold())]
    if n_components is not None:
        steps.extend([("scaler", StandardScaler()), ("pca", PCA(n_components, random_state=0))])
    steps.append(("rf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)))
    probability = cross_val_predict(Pipeline(steps), image_vectors, labels, groups=groups,
                                    cv=GroupKFold(n_splits=5), method="predict_proba", n_jobs=1)[:, 1]
    return accuracy_score(labels, (probability >= 0.5).astype(int)), roc_auc_score(labels, probability)


def label_prediction(embeddings, raw_features: dict, split: dict) -> list[dict]:
    """Level 4. In CEDAR label and scanning session coincide: this measures how well each input
    predicts the label, not where the signal comes from."""
    from sklearn.model_selection import GroupKFold

    manifest = load_manifest()
    test = {int(signer) for signer in split["signers"]["test"]}
    keep = np.array([int(r["signer"]) not in test for r in manifest])
    labels = np.array([1 if r["label"] == "forged" else 0 for r in manifest])[keep]
    groups = np.array([int(r["signer"]) for r in manifest])[keep]

    names = [str(n) for n in raw_features["shape_names"]]
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_")]
    geometry_cols = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    descriptors = [("ours: hog", raw_features["shape"][:, hog_cols]),
                   ("ours: geometry", raw_features["shape"][:, geometry_cols]),
                   ("ours: thickness_pressure", raw_features["ink"])]
    descriptors += [(f"resnet {variant}", embedding) for variant, embedding in embeddings.items()]

    out = []
    for label, values in descriptors:
        image_vectors = np.asarray(values, dtype=np.float64)[keep]
        non_constant = int(np.count_nonzero(np.ptp(image_vectors, axis=0)))
        fold_sizes = [int(np.count_nonzero(np.ptp(image_vectors[train], axis=0)))
                      for train, _ in GroupKFold(5).split(image_vectors, groups=groups)]
        smallest, largest = min(fold_sizes), max(fold_sizes)
        for n_components in (None, 32, 6):
            if n_components is not None and (n_components >= non_constant or n_components > smallest):
                continue                      # cannot reduce to more dimensions than there are
            accuracy, auc = single_signature_accuracy(image_vectors, labels, groups, n_components)
            out.append({"descriptor": label,
                        "original_dims": image_vectors.shape[1],
                        "non_constant_dims": non_constant,
                        "used_dims_min": smallest if n_components is None else n_components,
                        "used_dims_max": largest if n_components is None else n_components,
                        "reduction": "none" if n_components is None else f"PCA {n_components}",
                        "accuracy": round(accuracy, 4), "auc": round(auc, 4),
                        "signers": len(set(groups)), "images": int(keep.sum())})
    return out


def level_four(embeddings, raw_features, split) -> None:
    print("label prediction from a single signature, training and validation signers")
    rows = label_prediction(embeddings, raw_features, split)
    print_rows(rows, ("descriptor", "reduction", "used_dims_min", "used_dims_max",
                      "accuracy", "auc"))
    write_csv(rows, RESULTS_DIR / "resnet-label-prediction.csv")


def main(level4_only: bool = False) -> None:
    split = load_split()
    if level4_only:
        level_four(load_embeddings(), load_features(), split)
        return
    train_ids = train_images(split)
    raw_features = add_pair_maps(load_features())
    data = load_pair_data(split, raw_features["ink"][:, 0])
    folds = signer_folds(data.train_signers, data.train_left_signer, data.train_right_signer)
    embeddings = load_embeddings()
    variants = list(embeddings)
    print(f"validation decisions: {len(data.val_decisions)}   variants: {', '.join(variants)}\n")

    print("level 1: pair cosine as the only score")
    cosine_table = cosine_rows(raw_features, data, HOG_LABEL)
    variant_features = {variant: with_embedding(raw_features, embeddings[variant]) for variant in variants}
    for variant in variants:
        cosine_table += cosine_rows(variant_features[variant], data, f"resnet {variant}")
    print_rows(cosine_table, ("descriptor", "aggregation", "EER_combined", "EER_clean",
                              "EER_skilled", "EER_density_matched", "AUC_combined"))

    # to level 2: the variant on equal terms with HOG, plus the best one by combined AUC
    best = max((r for r in cosine_table if r["descriptor"] != HOG_LABEL),
               key=lambda r: r["AUC_combined"])["descriptor"]
    chosen = ["resnet bin_native"] + ([best] if best != "resnet bin_native" else [])
    print(f"\nto level 2: {', '.join(chosen)}")

    print("\nlevel 2: grid search on the `both` block")
    trained, reference = trained_rows(raw_features, data, folds, HOG_LABEL, train_ids)
    check_hog_reference([r for r in cosine_table if r["descriptor"] == HOG_LABEL] + trained,
                        RESULTS_DIR / "phase4-validation.csv")
    others = {}
    for label in chosen:
        rows, fitted = trained_rows(variant_features[label.split()[1]], data, folds, label, train_ids)
        trained += rows
        others[label] = fitted
    print_rows(trained, ("descriptor", "model", "aggregation", "EER_combined",
                         "EER_skilled", "EER_density_matched", "AUC_combined"))

    print("\nlevel 3: paired bootstrap over signers, ResNet vs HOG")
    bootstrap_rows = cosine_bootstrap(data, raw_features, variant_features) + \
        trained_bootstrap(data, reference, others)
    print_rows([r for r in bootstrap_rows if r["condition"] in ("combined", "skilled")],
               ("descriptor", "level", "model", "aggregation", "condition",
                "diff_vs_hog", "diff_ci95", "outcome"))
    write_csv(bootstrap_rows, RESULTS_DIR / "frozen-resnet-bootstrap.csv")

    level_four(embeddings, raw_features, split)

    RESULTS_DIR.mkdir(exist_ok=True)
    all_rows = [{"level": "no learning", **r} for r in cosine_table] + \
               [{"level": "trained", **r} for r in trained]
    fields = ["level", "descriptor", "model", "aggregation", "params",
              "AUC_pairs", "EER_combined", "AUC_combined", "EER_clean",
              "AUC_clean", "EER_skilled", "AUC_skilled", "EER_density_matched",
              "AUC_density_matched"]
    write_csv(all_rows, RESULTS_DIR / "frozen-resnet.csv", fieldnames=fields, ignore_extra=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HOG vs frozen ResNet-18")
    parser.add_argument("--level4-only", action="store_true")
    main(parser.parse_args().level4_only)
