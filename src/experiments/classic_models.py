"""Handcrafted features with SVM and Random Forest, on validation.

Three SVMs (shape block, thickness and pressure block, both) and a Random
Forest on both; with compressed HOG, also a Random Forest on the shape block
and one on both blocks without the two gray-level columns, which sees
everything computed from the binary mask, the same information as the siamese
networks; grid search with CV on signers; ablation of the shape block;
group importance; bootstrap against the HOG cosine; controlled comparison of
signer-level and pair-level CV.

    python -m src.experiments.classic_models              # HOG compressed with PCA
    python -m src.experiments.classic_models --hog full   # 648 HOG columns, files tagged full-hog
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import MEDIA_DIR, MODELS_DIR, RESULTS_DIR, SEED
from src.data.pair_data import PairData, load_pair_data
from src.data.pairs import POSITIVE, RANDOM, SKILLED
from src.data.splits import load_split, train_images
from src.evaluation.bootstrap import bootstrap_eer_diff
from src.evaluation.metrics import aggregate_rows, condition_masks, validation_report
from src.evaluation.plots import plot_importance
from src.features.handcrafted import (GRAY_LEVEL_NAMES, HOG_PCA_COMPONENTS, add_pair_maps, compress_hog,
                                      load_features)
from src.features.pair_features import BLOCKS, GROUPS, PAIR_NAMES, group_of, pair_matrix, pair_similarities
from src.models.classic import (RF_GRID, SVM_GRID, decision_scores, fold_hog_embedding, fold_matrix,
                                grid_search, pair_scores, rf_model, signer_folds, svm_pipeline,
                                validation_rows)
from src.tables import print_validation_table, write_csv

ABLATION_SUBSETS = {"geometry only": {"geometry"}, "HOG only": {"hog"},
                    "pair measures only": {"pair"},
                    "shape without pair measures": {"geometry", "hog"},
                    "full shape": {"geometry", "hog", "pair"}}
# Fixed order of the pair kinds: the random draws of the controlled CV depend on it.
KIND_ORDER = (SKILLED, RANDOM, POSITIVE)


def untrained_baselines(features: dict, data: PairData) -> list[dict]:
    """Threshold on chamfer, IoU and HOG cosine, on the same centered images."""
    similarities = pair_similarities(features, data.val_left, data.val_right)
    rows = []
    for j, name in enumerate(PAIR_NAMES):
        for aggregate in ("mean", "max"):
            scores = aggregate_rows(similarities[:, j], data.n_references, aggregate)
            rows.append({"model": f"threshold on {name}", "block": "no learning",
                         "aggregation": aggregate, "params": "",
                         "AUC_pairs": round(float(roc_auc_score(data.val_pair_labels,
                                                                 similarities[:, j])), 4),
                         **validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap)})
    return rows


def compare_cv_protocols(raw_features, train_vectors, names, data: PairData, folds, embeddings, params):
    """Same evaluation folds; signer-level training against training sampled among the pairs.

    The sampled training set has the same counts per pair kind as the signer
    fold, so the only difference is the image overlap.
    """
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_pc_")]
    rows = []
    rng = np.random.default_rng(SEED)
    for k, ((train, held_out), embedding) in enumerate(zip(folds, embeddings, strict=True)):
        available = np.setdiff1d(np.arange(len(train_vectors)), held_out)
        counts = {kind: int(np.sum(data.train_kinds[train] == kind)) for kind in KIND_ORDER}
        counts = {kind: count for kind, count in counts.items() if count}
        sampled = np.concatenate([
            rng.choice(available[data.train_kinds[available] == kind], count, replace=False)
            for kind, count in counts.items()])
        rng.shuffle(sampled)
        held_out_masks = condition_masks(data.train_kinds[held_out])
        for protocol, training in (("signers", train), ("pairs", sampled)):
            fold_embedding = embedding
            if protocol == "pairs" and hog_cols:
                fold_embedding = fold_hog_embedding(raw_features, data.train_left, data.train_right,
                                                    training)
            model = svm_pipeline().set_params(**params)
            model.fit(fold_matrix(train_vectors, training, data.train_left, data.train_right,
                                  hog_cols, fold_embedding),
                      data.train_labels[training])
            scores = pair_scores(model, fold_matrix(train_vectors, held_out, data.train_left,
                                                    data.train_right, hog_cols, fold_embedding))
            train_ids = np.union1d(data.train_left[training], data.train_right[training])
            eval_ids = np.union1d(data.train_left[held_out], data.train_right[held_out])
            row = {"fold": k, "protocol": protocol, "n_train": len(training),
                   "shared_images": len(np.intersect1d(train_ids, eval_ids))}
            for kind, count in counts.items():
                row[f"train_{kind}"] = count
                row[f"val_{kind}"] = int(np.sum(data.train_kinds[held_out] == kind))
            for condition in ("combined", "skilled", "clean"):
                mask = held_out_masks[condition]
                row[f"AUC_{condition}"] = roc_auc_score(data.train_labels[held_out][mask], scores[mask])
            rows.append(row)
    return rows


def group_permutation(model, val_vectors, val_labels, names, n_repeats: int = 5,
                      seed: int = SEED) -> list[dict]:
    """AUC drop on validation when all the columns of a group are permuted together."""
    rng = np.random.default_rng(seed)
    baseline = roc_auc_score(val_labels, pair_scores(model, val_vectors))
    out = []
    present = {group_of(n) for n in names}
    for group in (g for g in GROUPS if g in present):     # fixed order: the permutations depend on it
        cols = [i for i, n in enumerate(names) if group_of(n) == group]
        drops = []
        for _ in range(n_repeats):
            permuted = val_vectors.copy()
            permuted[:, cols] = val_vectors[rng.permutation(len(val_vectors))][:, cols]
            drops.append(baseline - roc_auc_score(val_labels, pair_scores(model, permuted)))
        out.append({"group": group, "n_columns": len(cols),
                    "AUC_drop": round(float(np.mean(drops)), 4),
                    "AUC_drop_sd": round(float(np.std(drops)), 4)})
    return out


def bootstrap_against_cosine(features: dict, data: PairData, models: dict) -> list[dict]:
    """Each model against the threshold on the HOG cosine with max aggregation."""
    similarities = pair_similarities(features, data.val_left, data.val_right)
    baseline = aggregate_rows(similarities[:, PAIR_NAMES.index("hog_cosine")], data.n_references, "max")
    masks = condition_masks(data.val_kinds, data.ink_gap)
    rows = []
    for name, (model, val_vectors) in models.items():
        for aggregate in ("mean", "max"):
            scores = decision_scores(model, val_vectors, data.n_references, aggregate)
            for condition, mask in masks.items():
                result = bootstrap_eer_diff(scores, baseline, data.val_labels, data.val_groups, mask)
                rows.append({"model": name, "aggregation": aggregate, "condition": condition,
                             "EER": result["EER"], "EER_ci95": json.dumps(result["EER_ci95"]),
                             "diff_vs_baseline": result["diff"],
                             "diff_ci95": json.dumps(result["diff_ci95"]),
                             "share_not_better": result["p_not_better"]})
    return rows


def main(hog: str = "pca") -> None:
    split = load_split()
    raw_features = add_pair_maps(load_features())
    features = compress_hog(raw_features, train_images(split)) if hog == "pca" else raw_features
    data = load_pair_data(split, features["ink"][:, 0])
    tag = "phase4" if hog == "pca" else "phase4-full-hog"
    model_suffix = "" if hog == "pca" else "_full_hog"
    if hog == "pca":
        print(f"HOG reduced to {HOG_PCA_COMPONENTS} components, explained variance "
              f"{features['hog_pca_explained_variance']:.3f} "
              f"(fitted on {len(train_images(split))} training images)")
    folds = signer_folds(data.train_signers, data.train_left_signer, data.train_right_signer)
    embeddings = [fold_hog_embedding(raw_features, data.train_left, data.train_right, train)
                  if hog == "pca" else None for train, _ in folds]
    print(f"training pairs: {len(data.train_labels)}  validation decisions: {len(data.val_decisions)}  "
          f"validation comparisons: {len(data.val_pair_labels)}")
    for i, (train, held_out) in enumerate(folds):
        print(f"  fold {i}: {len(train)} training pairs, {len(held_out)} held-out pairs")

    for directory in (RESULTS_DIR, MODELS_DIR, MEDIA_DIR):
        directory.mkdir(exist_ok=True)
    result_rows = untrained_baselines(features, data)
    grid_rows: list[dict] = []
    fitted: dict[str, tuple] = {}

    print("\nSVM grid search (CV on 5 signer groups, AUC)")
    for block in BLOCKS:
        train_vectors, names = pair_matrix(features, data.train_left, data.train_right, block)
        val_vectors, _ = pair_matrix(features, data.val_left, data.val_right, block)
        model, best, rows = grid_search(svm_pipeline(), SVM_GRID, train_vectors, names, data, folds,
                                        embeddings, f"svm_{block}")
        grid_rows += rows
        params = json.dumps({k.replace("svc__", ""): v for k, v in best.items()})
        result_rows += validation_rows(f"svm_{block}", block, model, val_vectors, data, params)
        fitted[f"svm_{block}"] = (model, val_vectors, names, best)
        joblib.dump(model, MODELS_DIR / f"svm_{block}{model_suffix}.joblib")

    print("\nRandom Forest grid search (same folds)")
    train_vectors, names = pair_matrix(features, data.train_left, data.train_right, "both")
    val_vectors, _ = pair_matrix(features, data.val_left, data.val_right, "both")
    forest, best, rows = grid_search(rf_model(), RF_GRID, train_vectors, names, data, folds, embeddings,
                                     "rf_both")
    grid_rows += rows
    result_rows += validation_rows("rf_both", "both", forest, val_vectors, data, json.dumps(best))
    joblib.dump(forest, MODELS_DIR / f"rf_both{model_suffix}.joblib")

    _, shape_val_vectors, shape_names, shape_params = fitted["svm_shape"]
    shape_vectors, _ = pair_matrix(features, data.train_left, data.train_right, "shape")
    shape_forest = None
    if hog == "pca":
        print("\nRandom Forest on the shape block (same folds)")
        shape_forest, shape_best, rows = grid_search(rf_model(), RF_GRID, shape_vectors, shape_names, data,
                                                     folds, embeddings, "rf_shape")
        grid_rows += rows
        result_rows += validation_rows("rf_shape", "shape", shape_forest, shape_val_vectors, data,
                                       json.dumps(shape_best))
        joblib.dump(shape_forest, MODELS_DIR / "rf_shape.joblib")

    mask_forest = None
    if hog == "pca":
        print("\nRandom Forest on both blocks without the gray-level columns (same folds)")
        mask_cols = [i for i, n in enumerate(names) if n not in GRAY_LEVEL_NAMES]
        if len(mask_cols) != len(names) - len(GRAY_LEVEL_NAMES):
            raise ValueError(f"gray-level columns {GRAY_LEVEL_NAMES} not found in the pair vector")
        mask_val_vectors = val_vectors[:, mask_cols]
        mask_forest, mask_best, rows = grid_search(rf_model(), RF_GRID, train_vectors[:, mask_cols],
                                                   [names[i] for i in mask_cols], data, folds, embeddings,
                                                   "rf_no_pressure")
        grid_rows += rows
        result_rows += validation_rows("rf_no_pressure", "both_no_pressure", mask_forest, mask_val_vectors,
                                       data, json.dumps(mask_best))
        joblib.dump(mask_forest, MODELS_DIR / "rf_no_pressure.joblib")

    write_csv(compare_cv_protocols(raw_features, train_vectors, names, data, folds, embeddings,
                                   fitted["svm_both"][3]),
              RESULTS_DIR / f"{tag}-controlled-cv.csv")

    # ablation with the svm_shape hyperparameters: subsets compared with the same model
    print("\nablation of the shape block (svm_shape hyperparameters)")
    ablation_rows = []
    for subset_name, groups in ABLATION_SUBSETS.items():
        cols = [i for i, n in enumerate(shape_names) if group_of(n) in groups]
        model = svm_pipeline().set_params(**shape_params).fit(shape_vectors[:, cols], data.train_labels)
        for r in validation_rows(subset_name, "shape", model, shape_val_vectors[:, cols], data):
            r["n_features"] = len(cols)
            ablation_rows.append(r)
        print(f"  {subset_name:30s} {len(cols):4d} features")

    print("\ngroup importance (permutation on validation)")
    svm_both, both_val_vectors, names_both, _ = fitted["svm_both"]
    permutation = {
        "svm_both": group_permutation(svm_both, both_val_vectors, data.val_pair_labels, names_both),
        "rf_both": group_permutation(forest, both_val_vectors, data.val_pair_labels, names_both)}
    importance_rows = [{"model": k, **r} for k, rows in permutation.items() for r in rows]
    for r in importance_rows:
        print(f"  {r['model']:14s} {r['group']:20s} {r['n_columns']:4d} cols  "
              f"AUC drop {r['AUC_drop']:.4f} ± {r['AUC_drop_sd']:.4f}")
    plot_importance(permutation, forest, names_both, MEDIA_DIR / f"{tag}-importances.png")
    print(f"wrote {MEDIA_DIR / f'{tag}-importances.png'}")

    print("\npaired bootstrap on validation signers against the HOG cosine threshold (max)")
    bootstrap_models = {k: (v[0], v[1]) for k, v in fitted.items()}
    bootstrap_models["rf_both"] = (forest, both_val_vectors)
    if shape_forest is not None:
        bootstrap_models["rf_shape"] = (shape_forest, shape_val_vectors)
    if mask_forest is not None:
        bootstrap_models["rf_no_pressure"] = (mask_forest, mask_val_vectors)
    bootstrap_rows = bootstrap_against_cosine(features, data, bootstrap_models)
    for r in bootstrap_rows:
        print(f"  {r['model']:24s} {r['aggregation']:4s} {r['condition']:17s} "
              f"EER {r['EER']:.3f} {r['EER_ci95']:16s} diff {r['diff_vs_baseline']:+.3f} "
              f"{r['diff_ci95']:18s} not better in {r['share_not_better']:.1%}")

    print("\n=== validation: models ===")
    print_validation_table(result_rows)
    print("\n=== validation: shape-block ablation ===")
    print_validation_table(ablation_rows)

    write_csv(result_rows, RESULTS_DIR / f"{tag}-validation.csv")
    write_csv(grid_rows, RESULTS_DIR / f"{tag}-grid-search.csv")
    write_csv(ablation_rows, RESULTS_DIR / f"{tag}-ablation.csv")
    write_csv(importance_rows, RESULTS_DIR / f"{tag}-importances.csv")
    write_csv(bootstrap_rows, RESULTS_DIR / f"{tag}-bootstrap.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Handcrafted features with SVM and Random Forest")
    parser.add_argument("--hog", choices=["pca", "full"], default="pca")
    main(parser.parse_args().hog)
