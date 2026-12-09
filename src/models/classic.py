"""SVM e Random Forest sulle coppie, con cross validation per firmatario.

Lo scaler sta dentro la pipeline, la PCA di HOG si stima dentro ogni fold, e
un fold non contiene mai coppie che mescolano firmatari dentro e fuori dal gruppo.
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
    # gamma numerico vale su feature standardizzate; 'scale' e' 1 / n_feature
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1.0, 10.0, 100.0],
     "svc__gamma": ["scale", 0.1, 0.01]},
]
RF_GRID = {"max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 5]}
RF_TREES = 300


def svm_pipeline() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("svc", SVC(cache_size=2000))])


def rf_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=RF_TREES, n_jobs=N_JOBS, random_state=SEED)


def pair_scores(model, X: np.ndarray) -> np.ndarray:
    """Punteggio di coppia, alto = stessa mano."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def decision_scores(model, X_val: np.ndarray, n_references: int, aggregate: str) -> np.ndarray:
    return aggregate_rows(pair_scores(model, X_val), n_references, aggregate)


def signer_folds(signers: list[int], signer_a: np.ndarray, signer_b: np.ndarray,
                 k: int = N_FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold per firmatario nel formato `cv` di GridSearchCV; le coppie miste sono scartate."""
    order = np.random.default_rng(seed).permutation(signers)
    groups = [set(int(s) for s in g) for g in np.array_split(order, k)]
    folds = []
    for group in groups:
        in_a, in_b = np.isin(signer_a, list(group)), np.isin(signer_b, list(group))
        train = np.flatnonzero(~in_a & ~in_b)
        held_out = np.flatnonzero(in_a & in_b)
        assert not (set(signer_a[train]) | set(signer_b[train])) & group
        assert (set(signer_a[held_out]) | set(signer_b[held_out])) <= group
        folds.append((train, held_out))
    return folds


def fold_hog_embedding(raw_features: dict, pair_a: np.ndarray, pair_b: np.ndarray,
                       train: np.ndarray) -> np.ndarray:
    """Componenti HOG di tutte le immagini, con la PCA stimata sulle immagini delle coppie `train`."""
    images = np.unique(np.concatenate([pair_a[train], pair_b[train]]))
    compressed = compress_hog(raw_features, images)
    cols = [i for i, n in enumerate(compressed["shape_names"]) if n.startswith("hog_pc_")]
    return compressed["shape"][:, cols]


def fold_matrix(X: np.ndarray, indices: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray,
                hog_cols: list[int], embedding: np.ndarray | None) -> np.ndarray:
    """Righe `indices` di X con le colonne HOG ricalcolate dall'embedding del fold."""
    subset = X[indices]
    if embedding is not None and len(hog_cols):
        subset[:, hog_cols] = np.abs(embedding[pair_a[indices]] - embedding[pair_b[indices]])
    return subset


def grid_search(estimator, grid, X, names, data: PairData, folds, embeddings, name):
    """Grid search per AUC sui fold per firmatario, poi fit sull'intero training.

    Con colonne HOG compresse le feature di ciascun fold si costruiscono una volta sola.
    """
    start = time.time()
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_pc_")]
    X_cv, y_cv, cv_indices = X, data.train_labels, folds
    if hog_cols:
        matrices, labels, cv_indices = [], [], []
        offset = 0
        for (train, held_out), embedding in zip(folds, embeddings, strict=True):
            indices = np.concatenate([train, held_out])
            matrices.append(fold_matrix(X, indices, data.train_a, data.train_b, hog_cols, embedding))
            labels.append(data.train_labels[indices])
            boundary = offset + len(train)
            cv_indices.append((np.arange(offset, boundary),
                               np.arange(boundary, boundary + len(held_out))))
            offset += len(indices)
        X_cv, y_cv = np.concatenate(matrices), np.concatenate(labels)
    search = GridSearchCV(estimator, grid, cv=cv_indices, scoring="roc_auc",
                          n_jobs=N_JOBS, refit=False, error_score="raise")
    search.fit(X_cv, y_cv)
    model = clone(estimator).set_params(**search.best_params_).fit(X, data.train_labels)
    cv = search.cv_results_
    rows = [{"modello": name,
             "parametri": json.dumps({k.replace("svc__", ""): v for k, v in p.items()}),
             "AUC_cv_media": round(float(m), 4), "AUC_cv_sd": round(float(s), 4),
             "rango": int(r), "tempo_fit_s": round(float(t), 1)}
            for p, m, s, r, t in zip(cv["params"], cv["mean_test_score"], cv["std_test_score"],
                                     cv["rank_test_score"], cv["mean_fit_time"])]
    print(f"  {name}: best {search.best_params_}  cv AUC {search.best_score_:.4f}  "
          f"({(time.time() - start) / 60:.1f} min)")
    return model, search.best_params_, rows


def validation_rows(name: str, block: str, model, X_val, data: PairData,
                    params: str = "") -> list[dict]:
    """Righe del CSV di validation per un modello, con aggregazione media e massimo."""
    scores = pair_scores(model, X_val)
    pair_auc = roc_auc_score(data.val_pair_labels, scores)
    rows = []
    for aggregate in ("mean", "max"):
        decision = np.array([AGGREGATIONS[aggregate](r) for r in scores.reshape(-1, data.n_references)])
        rows.append({"modello": name, "blocco": block, "aggregazione": aggregate,
                     "parametri": params, "AUC_coppie": round(float(pair_auc), 4),
                     **validation_report(decision, data.val_labels, data.val_kinds, data.ink_gap)})
    return rows
