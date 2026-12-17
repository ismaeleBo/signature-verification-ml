"""SVM and Random Forest on pairs, with signer-level cross validation.

The scaler lives inside the pipeline, the HOG PCA is fitted inside each fold,
and a fold never contains pairs that mix signers inside and outside the group.
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import SEED
from src.data.pair_data import PairData
from src.evaluation.metrics import AGGREGATIONS, aggregate_rows, validation_report
from src.features.handcrafted import compress_hog

N_FOLDS = 5
N_JOBS = -1
SVM_GRID = [
    {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1.0]},
    # numeric gamma assumes standardized features; 'scale' is 1 / n_features
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1.0, 10.0, 100.0],
     "svc__gamma": ["scale", 0.1, 0.01]},
]
RF_GRID = {"max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 5]}
RF_TREES = 300


def svm_pipeline() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("svc", SVC(cache_size=2000))])


def rf_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=RF_TREES, n_jobs=N_JOBS, random_state=SEED)


def pair_scores(model, pair_vectors: np.ndarray) -> np.ndarray:
    """Pair score, high = same hand."""
    if hasattr(model, "decision_function"):
        return model.decision_function(pair_vectors)
    return model.predict_proba(pair_vectors)[:, 1]


def decision_scores(model, val_vectors: np.ndarray, n_references: int, aggregate: str) -> np.ndarray:
    return aggregate_rows(pair_scores(model, val_vectors), n_references, aggregate)


def signer_folds(signers: list[int], left_signers: np.ndarray, right_signers: np.ndarray,
                 k: int = N_FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Signer folds in GridSearchCV's `cv` format; mixed pairs are dropped."""
    order = np.random.default_rng(seed).permutation(signers)
    groups = [set(int(s) for s in chunk) for chunk in np.array_split(order, k)]
    folds = []
    for group in groups:
        left_in = np.isin(left_signers, list(group))
        right_in = np.isin(right_signers, list(group))
        train = np.flatnonzero(~left_in & ~right_in)
        held_out = np.flatnonzero(left_in & right_in)
        assert not (set(left_signers[train]) | set(right_signers[train])) & group
        assert (set(left_signers[held_out]) | set(right_signers[held_out])) <= group
        folds.append((train, held_out))
    return folds


def fold_hog_embedding(raw_features: dict, left: np.ndarray, right: np.ndarray,
                       train: np.ndarray) -> np.ndarray:
    """HOG components of every image, with the PCA fitted on the images of the `train` pairs."""
    images = np.unique(np.concatenate([left[train], right[train]]))
    compressed = compress_hog(raw_features, images)
    cols = [i for i, n in enumerate(compressed["shape_names"]) if n.startswith("hog_pc_")]
    return compressed["shape"][:, cols]


def fold_matrix(pair_vectors: np.ndarray, indices: np.ndarray, left: np.ndarray, right: np.ndarray,
                hog_cols: list[int], embedding: np.ndarray | None) -> np.ndarray:
    """Rows `indices` of `pair_vectors` with the HOG columns recomputed from the fold's embedding."""
    subset = pair_vectors[indices]
    if embedding is not None and len(hog_cols):
        subset[:, hog_cols] = np.abs(embedding[left[indices]] - embedding[right[indices]])
    return subset


def grid_search(estimator, grid, pair_vectors, names, data: PairData, folds, embeddings, name):
    """Grid search on AUC over the signer folds, then fit on the whole training set.

    With compressed HOG columns, each fold's features are built only once.
    """
    start = time.time()
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_pc_")]
    cv_vectors, cv_labels, cv_indices = pair_vectors, data.train_labels, folds
    if hog_cols:
        matrices, labels, cv_indices = [], [], []
        offset = 0
        for (train, held_out), embedding in zip(folds, embeddings, strict=True):
            indices = np.concatenate([train, held_out])
            matrices.append(fold_matrix(pair_vectors, indices, data.train_left, data.train_right,
                                        hog_cols, embedding))
            labels.append(data.train_labels[indices])
            boundary = offset + len(train)
            cv_indices.append((np.arange(offset, boundary),
                               np.arange(boundary, boundary + len(held_out))))
            offset += len(indices)
        cv_vectors, cv_labels = np.concatenate(matrices), np.concatenate(labels)
    search = GridSearchCV(estimator, grid, cv=cv_indices, scoring="roc_auc",
                          n_jobs=N_JOBS, refit=False, error_score="raise")
    search.fit(cv_vectors, cv_labels)
    model = clone(estimator).set_params(**search.best_params_).fit(pair_vectors, data.train_labels)
    cv = search.cv_results_
    rows = [{"model": name,
             "params": json.dumps({k.replace("svc__", ""): v for k, v in params.items()}),
             "AUC_cv_mean": round(float(mean), 4), "AUC_cv_sd": round(float(sd), 4),
             "rank": int(rank), "fit_time_s": round(float(fit_time), 1)}
            for params, mean, sd, rank, fit_time in zip(cv["params"], cv["mean_test_score"],
                                                         cv["std_test_score"], cv["rank_test_score"],
                                                         cv["mean_fit_time"])]
    print(f"  {name}: best {search.best_params_}  cv AUC {search.best_score_:.4f}  "
          f"({(time.time() - start) / 60:.1f} min)")
    return model, search.best_params_, rows


def validation_rows(name: str, block: str, model, val_vectors, data: PairData,
                    params: str = "") -> list[dict]:
    """Validation CSV rows for one model, with mean and max aggregation."""
    scores = pair_scores(model, val_vectors)
    pair_auc = roc_auc_score(data.val_pair_labels, scores)
    rows = []
    for aggregate in ("mean", "max"):
        decision = np.array([AGGREGATIONS[aggregate](r) for r in scores.reshape(-1, data.n_references)])
        rows.append({"model": name, "block": block, "aggregation": aggregate,
                     "params": params, "AUC_pairs": round(float(pair_auc), 4),
                     **validation_report(decision, data.val_labels, data.val_kinds, data.ink_gap)})
    return rows
