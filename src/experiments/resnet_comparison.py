"""HOG contro l'embedding di una ResNet-18 congelata, sostituito dentro la stessa catena della Fase 4.

Quattro livelli, su validation salvo il quarto:
  1. il coseno fra descrittori come unico punteggio;
  2. SVM e Random Forest sul blocco `entrambe`, con l'embedding al posto di HOG;
  3. bootstrap appaiato ResNet contro HOG a parita' di livello e classificatore;
  4. predizione dell'etichetta da una firma sola, a 512, 32 e 6 dimensioni,
     sui firmatari di training e validation (test escluso).
Le righe HOG ricalcolate devono coincidere con fase4-validation.csv.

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
from src.features.resnet import EMBEDDINGS_PATH
from src.models.classic import (RF_GRID, SVM_GRID, decision_scores, fold_hog_embedding, grid_search,
                                rf_model, signer_folds, svm_pipeline, validation_rows)
from src.tables import print_rows, read_csv, write_csv

HOG_LABEL = "hog (Fase 4)"


def with_embedding(features: dict, embedding: np.ndarray) -> dict:
    """Copia con HOG sostituito dall'embedding nei suoi due usi: colonne del vettore e coseno."""
    names = [str(n) for n in features["shape_names"]]
    other = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    out = dict(features)
    out["shape"] = np.concatenate([features["shape"][:, other], embedding], axis=1).astype(np.float32)
    out["shape_names"] = np.array([names[i] for i in other] +
                                  [f"hog_{k}" for k in range(embedding.shape[1])])
    out["hog_fine"] = embedding
    return out


def cosine_rows(features: dict, data: PairData, label: str) -> list[dict]:
    """Livello 1: solo il coseno; chamfer e IoU non dipendono dal descrittore."""
    similarities = pair_similarities(features, data.val_a, data.val_b)
    cosine = similarities[:, PAIR_NAMES.index("hog_coseno")]
    return [{"descrittore": label, "modello": "soglia sul coseno", "aggregazione": aggregate,
             "AUC_coppie": round(float(roc_auc_score(data.val_pair_labels, cosine)), 4),
             **validation_report(aggregate_rows(cosine, data.n_references, aggregate),
                                 data.val_labels, data.val_kinds, data.ink_gap)}
            for aggregate in ("mean", "max")]


def trained_rows(raw_features: dict, data: PairData, folds, label: str,
                 train_ids: list[int]) -> tuple[list[dict], dict]:
    """Livello 2: SVM e Random Forest sul blocco `entrambe`, PCA dentro i fold."""
    features = compress_hog(raw_features, train_ids)
    X, names = pair_matrix(features, data.train_a, data.train_b, "entrambe")
    X_val, _ = pair_matrix(features, data.val_a, data.val_b, "entrambe")
    embeddings = [fold_hog_embedding(raw_features, data.train_a, data.train_b, train) for train, _ in folds]
    rows, fitted = [], {}
    for name, estimator, grid in (("svm", svm_pipeline(), SVM_GRID), ("rf", rf_model(), RF_GRID)):
        model, best, _ = grid_search(estimator, grid, X, names, data, folds, embeddings, f"{label}/{name}")
        fitted[name] = (model, X_val)
        params = json.dumps({k.replace("svc__", ""): v for k, v in best.items()})
        rows += [{"descrittore": label, **r}
                 for r in validation_rows(name, "entrambe", model, X_val, data, params)]
    return rows, fitted


def check_hog_reference(rows: list[dict], path: Path) -> None:
    """Le sei righe HOG ricalcolate devono uguagliare fase4-validation.csv alla precisione del CSV."""
    models = {"soglia sul coseno": "soglia su hog_coseno", "svm": "svm_entrambe", "rf": "rf_entrambe"}
    reference = {(r["modello"], r["aggregazione"]): r for r in read_csv(path)}
    expected = {(name, agg) for name in models for agg in ("mean", "max")}
    if {(r["modello"], r["aggregazione"]) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("the check needs six distinct HOG configurations")
    for row in rows:
        key = (models[row["modello"]], row["aggregazione"])
        for field, value in reference[key].items():
            if field.startswith(("AUC_", "EER_")) and float(row[field]) != float(value):
                raise ValueError(f"HOG reference {key}, {field}: {row[field]} vs {value}")


def trained_bootstrap(data: PairData, reference: dict, others: dict[str, dict]) -> list[dict]:
    """Livello 3, modelli addestrati: ResNet contro HOG con lo stesso classificatore e aggregazione."""
    masks = condition_masks(data.val_kinds, data.ink_gap)
    rows = []
    for label, fitted in others.items():
        for name in ("svm", "rf"):
            for aggregate in ("mean", "max"):
                scores = decision_scores(*fitted[name], data.n_references, aggregate)
                baseline = decision_scores(*reference[name], data.n_references, aggregate)
                for condition, mask in masks.items():
                    r = bootstrap_eer_diff(scores, baseline, data.val_labels, data.val_groups, mask)
                    rows.append({"livello": "addestrato", "descrittore": label, "modello": name,
                                 "aggregazione": aggregate, "condizione": condition,
                                 "EER_resnet": r["EER"], "diff_vs_hog": r["diff"],
                                 "diff_ic95": json.dumps(r["diff_ic95"]),
                                 "esito": outcome(r["diff_ic95"], "resnet migliore", "hog migliore")})
    return rows


def cosine_bootstrap(data: PairData, raw_features: dict, variants: dict[str, dict]) -> list[dict]:
    """Livello 3, coseni: ResNet contro HOG con la stessa aggregazione."""
    j = PAIR_NAMES.index("hog_coseno")
    masks = condition_masks(data.val_kinds, data.ink_gap)
    hog_cosine = pair_similarities(raw_features, data.val_a, data.val_b)[:, j]
    rows = []
    for variant, features in variants.items():
        resnet_cosine = pair_similarities(features, data.val_a, data.val_b)[:, j]
        for aggregate in ("mean", "max"):
            scores = aggregate_rows(resnet_cosine, data.n_references, aggregate)
            baseline = aggregate_rows(hog_cosine, data.n_references, aggregate)
            for condition, mask in masks.items():
                r = bootstrap_eer_diff(scores, baseline, data.val_labels, data.val_groups, mask)
                rows.append({"livello": "pavimento", "descrittore": f"resnet {variant}",
                             "modello": "soglia sul coseno", "aggregazione": aggregate,
                             "condizione": condition, "EER_resnet": r["EER"], "diff_vs_hog": r["diff"],
                             "diff_ic95": json.dumps(r["diff_ic95"]),
                             "esito": outcome(r["diff_ic95"], "resnet migliore", "hog migliore")})
    return rows


def single_signature_accuracy(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                              k: int | None) -> tuple[float, float]:
    """Accuratezza e AUC nel predire l'etichetta da una firma, Random Forest in GroupKFold.

    Filtro delle colonne costanti, scaler e PCA a `k` componenti stanno dentro la pipeline.
    """
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("variabili", VarianceThreshold())]
    if k is not None:
        steps.extend([("scaler", StandardScaler()), ("pca", PCA(k, random_state=0))])
    steps.append(("rf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)))
    probability = cross_val_predict(Pipeline(steps), X, y, groups=groups, cv=GroupKFold(n_splits=5),
                                    method="predict_proba", n_jobs=1)[:, 1]
    return accuracy_score(y, (probability >= 0.5).astype(int)), roc_auc_score(y, probability)


def label_prediction(embeddings, raw_features: dict, split: dict) -> list[dict]:
    """Livello 4. In CEDAR etichetta e sessione coincidono: misura quanto ogni ingresso predice
    l'etichetta, non da dove venga il segnale."""
    from sklearn.model_selection import GroupKFold

    manifest = load_manifest()
    test = {int(t) for t in split["signers"]["test"]}
    keep = np.array([int(r["signer"]) not in test for r in manifest])
    y = np.array([1 if r["label"] == "forged" else 0 for r in manifest])[keep]
    groups = np.array([int(r["signer"]) for r in manifest])[keep]

    names = [str(n) for n in raw_features["shape_names"]]
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_")]
    geometry_cols = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    descriptors = [("nostro: hog", raw_features["shape"][:, hog_cols]),
                   ("nostro: geometria", raw_features["shape"][:, geometry_cols]),
                   ("nostro: spessore_pressione", raw_features["ink"])]
    descriptors += [(f"resnet {v}", embeddings[v]) for v in embeddings.files]

    out = []
    for label, X in descriptors:
        X = np.asarray(X, dtype=np.float64)[keep]
        non_constant = int(np.count_nonzero(np.ptp(X, axis=0)))
        fold_sizes = [int(np.count_nonzero(np.ptp(X[train], axis=0)))
                      for train, _ in GroupKFold(5).split(X, groups=groups)]
        smallest, largest = min(fold_sizes), max(fold_sizes)
        for k in (None, 32, 6):
            if k is not None and (k >= non_constant or k > smallest):
                continue                      # non si riduce a piu' dimensioni di quante ce ne sono
            accuracy, auc = single_signature_accuracy(X, y, groups, k)
            out.append({"descrittore": label,
                        "dimensioni_originali": X.shape[1],
                        "dimensioni_non_costanti": non_constant,
                        "dimensioni_usate_min": smallest if k is None else k,
                        "dimensioni_usate_max": largest if k is None else k,
                        "riduzione": "nessuna" if k is None else f"PCA a {k}",
                        "accuratezza": round(accuracy, 4), "auc": round(auc, 4),
                        "firmatari": len(set(groups)), "immagini": int(keep.sum())})
    return out


def level_four(embeddings, raw_features, split) -> None:
    print("label prediction from a single signature, training and validation signers")
    rows = label_prediction(embeddings, raw_features, split)
    print_rows(rows, ("descrittore", "riduzione", "dimensioni_usate_min", "dimensioni_usate_max",
                      "accuratezza", "auc"))
    write_csv(rows, RESULTS_DIR / "resnet-artefatto.csv")


def main(level4_only: bool = False) -> None:
    split = load_split()
    if level4_only:
        with np.load(EMBEDDINGS_PATH) as embeddings:
            level_four(embeddings, load_features(), split)
        return
    train_ids = train_images(split)
    raw_features = add_pair_maps(load_features())
    data = load_pair_data(split, raw_features["ink"][:, 0])
    folds = signer_folds(data.train_signers, data.train_signer_a, data.train_signer_b)
    embeddings = np.load(EMBEDDINGS_PATH)
    variants = list(embeddings.files)
    print(f"validation decisions: {len(data.val_decisions)}   variants: {', '.join(variants)}\n")

    print("level 1: pair cosine as the only score")
    cosine_table = cosine_rows(raw_features, data, HOG_LABEL)
    variant_features = {v: with_embedding(raw_features, embeddings[v]) for v in variants}
    for v in variants:
        cosine_table += cosine_rows(variant_features[v], data, f"resnet {v}")
    print_rows(cosine_table, ("descrittore", "aggregazione", "EER_combinata", "EER_pulita",
                              "EER_abili", "EER_densita_appaiata", "AUC_combinata"))

    # al livello 2: la variante a parita' con HOG, piu' la migliore per AUC combinata
    best = max((r for r in cosine_table if r["descrittore"] != HOG_LABEL),
               key=lambda r: r["AUC_combinata"])["descrittore"]
    chosen = ["resnet bin_nativo"] + ([best] if best != "resnet bin_nativo" else [])
    print(f"\nto level 2: {', '.join(chosen)}")

    print("\nlevel 2: grid search on the `entrambe` block")
    trained, reference = trained_rows(raw_features, data, folds, HOG_LABEL, train_ids)
    check_hog_reference([r for r in cosine_table if r["descrittore"] == HOG_LABEL] + trained,
                        RESULTS_DIR / "fase4-validation.csv")
    others = {}
    for label in chosen:
        rows, fitted = trained_rows(variant_features[label.split()[1]], data, folds, label, train_ids)
        trained += rows
        others[label] = fitted
    print_rows(trained, ("descrittore", "modello", "aggregazione", "EER_combinata",
                         "EER_abili", "EER_densita_appaiata", "AUC_combinata"))

    print("\nlevel 3: paired bootstrap over signers, ResNet vs HOG")
    bootstrap_rows = cosine_bootstrap(data, raw_features, variant_features) + \
        trained_bootstrap(data, reference, others)
    print_rows([r for r in bootstrap_rows if r["condizione"] in ("combinata", "abili")],
               ("descrittore", "livello", "modello", "aggregazione", "condizione",
                "diff_vs_hog", "diff_ic95", "esito"))
    write_csv(bootstrap_rows, RESULTS_DIR / "resnet-congelato-bootstrap.csv")

    level_four(embeddings, raw_features, split)

    RESULTS_DIR.mkdir(exist_ok=True)
    all_rows = [{"livello": "pavimento", **r} for r in cosine_table] + \
               [{"livello": "addestrato", **r} for r in trained]
    fields = ["livello", "descrittore", "modello", "aggregazione", "parametri",
              "AUC_coppie", "EER_combinata", "AUC_combinata", "EER_pulita",
              "AUC_pulita", "EER_abili", "AUC_abili", "EER_densita_appaiata",
              "AUC_densita_appaiata"]
    write_csv(all_rows, RESULTS_DIR / "resnet-congelato.csv", fieldnames=fields, ignore_extra=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HOG vs frozen ResNet-18")
    parser.add_argument("--level4-only", action="store_true")
    main(parser.parse_args().level4_only)
