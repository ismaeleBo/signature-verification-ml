"""Feature esplicite con SVM e Random Forest, su validation.

Tre SVM (blocco forma, spessore e pressione, entrambi) e una Random Forest su
entrambi; grid search con CV sui firmatari; ablation del blocco forma;
importanza per gruppo; bootstrap contro il coseno di HOG; confronto
controllato fra CV sui firmatari e CV sulle coppie.

    python -m src.experiments.classic_models              # HOG compresso con PCA
    python -m src.experiments.classic_models --hog full   # HOG a 648 colonne: file fase4-hog-pieno-*
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import MEDIA_DIR, MODELS_DIR, RESULTS_DIR, SEED
from src.data.pair_data import PairData, load_pair_data
from src.data.splits import load_split, train_images
from src.evaluation.bootstrap import bootstrap_eer_diff
from src.evaluation.metrics import aggregate_rows, condition_masks, validation_report
from src.evaluation.plots import plot_importance
from src.features.handcrafted import HOG_PCA_COMPONENTS, add_pair_maps, compress_hog, load_features
from src.features.pair_features import BLOCKS, PAIR_NAMES, group_of, pair_matrix, pair_similarities
from src.models.classic import (RF_GRID, SVM_GRID, decision_scores, fold_hog_embedding, fold_matrix,
                                grid_search, pair_scores, rf_model, signer_folds, svm_pipeline,
                                validation_rows)
from src.tables import print_validation_table, write_csv

ABLATION_SUBSETS = {"solo geometria": {"geometria"}, "solo HOG": {"hog"},
                    "solo misure di coppia": {"coppia"},
                    "forma senza misure di coppia": {"geometria", "hog"},
                    "forma completa": {"geometria", "hog", "coppia"}}


def untrained_baselines(features: dict, data: PairData) -> list[dict]:
    """Soglia su chamfer, IoU e coseno di HOG, sulle stesse immagini centrate."""
    similarities = pair_similarities(features, data.val_a, data.val_b)
    rows = []
    for j, name in enumerate(PAIR_NAMES):
        for aggregate in ("mean", "max"):
            scores = aggregate_rows(similarities[:, j], data.n_references, aggregate)
            rows.append({"modello": f"soglia su {name}", "blocco": "nessun apprendimento",
                         "aggregazione": aggregate, "parametri": "",
                         "AUC_coppie": round(float(roc_auc_score(data.val_pair_labels,
                                                                 similarities[:, j])), 4),
                         **validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap)})
    return rows


def compare_cv_protocols(raw_features, X, names, data: PairData, folds, embeddings, params):
    """Stessi fold di valutazione; training per firmatario contro training campionato fra le coppie.

    Il training campionato ha gli stessi conteggi per tipo di coppia del fold
    per firmatario, cosi' l'unica differenza e' la sovrapposizione di immagini.
    """
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_pc_")]
    rows = []
    rng = np.random.default_rng(SEED)
    for k, ((train, held_out), embedding) in enumerate(zip(folds, embeddings, strict=True)):
        available = np.setdiff1d(np.arange(len(X)), held_out)
        kinds, counts = np.unique(data.train_kinds[train], return_counts=True)
        sampled = np.concatenate([
            rng.choice(available[data.train_kinds[available] == kind], count, replace=False)
            for kind, count in zip(kinds, counts)])
        rng.shuffle(sampled)
        held_out_masks = condition_masks(data.train_kinds[held_out])
        for protocol, training in (("firmatari", train), ("coppie", sampled)):
            fold_embedding = embedding
            if protocol == "coppie" and hog_cols:
                fold_embedding = fold_hog_embedding(raw_features, data.train_a, data.train_b, training)
            model = svm_pipeline().set_params(**params)
            model.fit(fold_matrix(X, training, data.train_a, data.train_b, hog_cols, fold_embedding),
                      data.train_labels[training])
            scores = pair_scores(model, fold_matrix(X, held_out, data.train_a, data.train_b,
                                                    hog_cols, fold_embedding))
            train_ids = np.union1d(data.train_a[training], data.train_b[training])
            eval_ids = np.union1d(data.train_a[held_out], data.train_b[held_out])
            row = {"fold": k, "protocollo": protocol, "n_train": len(training),
                   "immagini_in_comune": len(np.intersect1d(train_ids, eval_ids))}
            for kind, count in zip(kinds, counts):
                row[f"train_{kind}"] = int(count)
                row[f"val_{kind}"] = int(np.sum(data.train_kinds[held_out] == kind))
            # colonne del CSV: combinata, abili (negativa_abile), pulita (negativa_casuale)
            for column, condition in (("combinata", "combinata"), ("negativa_abile", "abili"),
                                      ("negativa_casuale", "pulita")):
                mask = held_out_masks[condition]
                row[f"AUC_{column}"] = roc_auc_score(data.train_labels[held_out][mask], scores[mask])
            rows.append(row)
    return rows


def group_permutation(model, X_val, val_labels, names, n_repeats: int = 5, seed: int = SEED) -> list[dict]:
    """Calo di AUC su validation permutando insieme tutte le colonne di un gruppo."""
    rng = np.random.default_rng(seed)
    baseline = roc_auc_score(val_labels, pair_scores(model, X_val))
    out = []
    for group in sorted({group_of(n) for n in names}):
        cols = [i for i, n in enumerate(names) if group_of(n) == group]
        drops = []
        for _ in range(n_repeats):
            permuted = X_val.copy()
            permuted[:, cols] = X_val[rng.permutation(len(X_val))][:, cols]
            drops.append(baseline - roc_auc_score(val_labels, pair_scores(model, permuted)))
        out.append({"gruppo": group, "n_colonne": len(cols),
                    "calo_AUC": round(float(np.mean(drops)), 4),
                    "calo_AUC_sd": round(float(np.std(drops)), 4)})
    return out


def bootstrap_against_cosine(features: dict, data: PairData, models: dict) -> list[dict]:
    """Ogni modello contro la soglia sul coseno di HOG con aggregazione per massimo."""
    similarities = pair_similarities(features, data.val_a, data.val_b)
    baseline = aggregate_rows(similarities[:, PAIR_NAMES.index("hog_coseno")], data.n_references, "max")
    masks = condition_masks(data.val_kinds, data.ink_gap)
    rows = []
    for name, (model, X_val) in models.items():
        for aggregate in ("mean", "max"):
            scores = decision_scores(model, X_val, data.n_references, aggregate)
            for condition, mask in masks.items():
                r = bootstrap_eer_diff(scores, baseline, data.val_labels, data.val_groups, mask)
                rows.append({"modello": name, "aggregazione": aggregate, "condizione": condition,
                             "EER": r["EER"], "EER_ic95": json.dumps(r["EER_ic95"]),
                             "diff_vs_pavimento": r["diff"], "diff_ic95": json.dumps(r["diff_ic95"]),
                             "frazione_repliche_non_migliore": r["p_peggiore"]})
    return rows


def main(hog: str = "pca") -> None:
    split = load_split()
    raw_features = add_pair_maps(load_features())
    features = compress_hog(raw_features, train_images(split)) if hog == "pca" else raw_features
    data = load_pair_data(split, features["ink"][:, 0])
    tag = "fase4" if hog == "pca" else "fase4-hog-pieno"
    model_suffix = "" if hog == "pca" else "_hog_pieno"
    if hog == "pca":
        print(f"HOG reduced to {HOG_PCA_COMPONENTS} components, explained variance "
              f"{features['hog_pca_explained_variance']:.3f} "
              f"(fitted on {len(train_images(split))} training images)")
    folds = signer_folds(data.train_signers, data.train_signer_a, data.train_signer_b)
    embeddings = [fold_hog_embedding(raw_features, data.train_a, data.train_b, train)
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
        X, names = pair_matrix(features, data.train_a, data.train_b, block)
        X_val, _ = pair_matrix(features, data.val_a, data.val_b, block)
        model, best, rows = grid_search(svm_pipeline(), SVM_GRID, X, names, data, folds, embeddings,
                                        f"svm_{block}")
        grid_rows += rows
        params = json.dumps({k.replace("svc__", ""): v for k, v in best.items()})
        result_rows += validation_rows(f"svm_{block}", block, model, X_val, data, params)
        fitted[f"svm_{block}"] = (model, X_val, names, best)
        joblib.dump(model, MODELS_DIR / f"svm_{block}{model_suffix}.joblib")

    print("\nRandom Forest grid search (same folds)")
    X, names = pair_matrix(features, data.train_a, data.train_b, "entrambe")
    X_val, _ = pair_matrix(features, data.val_a, data.val_b, "entrambe")
    forest, best, rows = grid_search(rf_model(), RF_GRID, X, names, data, folds, embeddings, "rf_entrambe")
    grid_rows += rows
    result_rows += validation_rows("rf_entrambe", "entrambe", forest, X_val, data, json.dumps(best))
    joblib.dump(forest, MODELS_DIR / f"rf_entrambe{model_suffix}.joblib")

    write_csv(compare_cv_protocols(raw_features, X, names, data, folds, embeddings,
                                   fitted["svm_entrambe"][3]),
              RESULTS_DIR / f"{tag}-cv-controllata.csv")

    # ablation con gli iperparametri di svm_forma: si confrontano i sottoinsiemi a parita' di modello
    print("\nablation of the shape block (svm_forma hyperparameters)")
    _, _, shape_names, shape_params = fitted["svm_forma"]
    X_shape, _ = pair_matrix(features, data.train_a, data.train_b, "forma")
    X_shape_val, _ = pair_matrix(features, data.val_a, data.val_b, "forma")
    ablation_rows = []
    for subset_name, groups in ABLATION_SUBSETS.items():
        cols = [i for i, n in enumerate(shape_names) if group_of(n) in groups]
        model = svm_pipeline().set_params(**shape_params).fit(X_shape[:, cols], data.train_labels)
        for r in validation_rows(subset_name, "forma", model, X_shape_val[:, cols], data):
            r["n_feature"] = len(cols)
            ablation_rows.append(r)
        print(f"  {subset_name:30s} {len(cols):4d} features")

    print("\ngroup importance (permutation on validation)")
    svm_both, X_val_both, names_both, _ = fitted["svm_entrambe"]
    permutation = {"svm_entrambe": group_permutation(svm_both, X_val_both, data.val_pair_labels, names_both),
                   "rf_entrambe": group_permutation(forest, X_val_both, data.val_pair_labels, names_both)}
    importance_rows = [{"modello": k, **r} for k, rows in permutation.items() for r in rows]
    for r in importance_rows:
        print(f"  {r['modello']:14s} {r['gruppo']:20s} {r['n_colonne']:4d} cols  "
              f"AUC drop {r['calo_AUC']:.4f} ± {r['calo_AUC_sd']:.4f}")
    plot_importance(permutation, forest, names_both, MEDIA_DIR / f"{tag}-importanze.png")
    print(f"wrote {MEDIA_DIR / f'{tag}-importanze.png'}")

    print("\npaired bootstrap on validation signers against the HOG cosine threshold (max)")
    bootstrap_models = {k: (v[0], v[1]) for k, v in fitted.items()}
    bootstrap_models["rf_entrambe"] = (forest, X_val_both)
    bootstrap_rows = bootstrap_against_cosine(features, data, bootstrap_models)
    for r in bootstrap_rows:
        print(f"  {r['modello']:24s} {r['aggregazione']:4s} {r['condizione']:17s} "
              f"EER {r['EER']:.3f} {r['EER_ic95']:16s} diff {r['diff_vs_pavimento']:+.3f} "
              f"{r['diff_ic95']:18s} not better in {r['frazione_repliche_non_migliore']:.1%}")

    print("\n=== validation: models ===")
    print_validation_table(result_rows)
    print("\n=== validation: shape-block ablation ===")
    print_validation_table(ablation_rows)

    write_csv(result_rows, RESULTS_DIR / f"{tag}-validation.csv")
    write_csv(grid_rows, RESULTS_DIR / f"{tag}-grid-search.csv")
    write_csv(ablation_rows, RESULTS_DIR / f"{tag}-ablation.csv")
    write_csv(importance_rows, RESULTS_DIR / f"{tag}-importanze.csv")
    write_csv(bootstrap_rows, RESULTS_DIR / f"{tag}-bootstrap.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Handcrafted features with SVM and Random Forest")
    parser.add_argument("--hog", choices=["pca", "full"], default="pca")
    main(parser.parse_args().hog)
