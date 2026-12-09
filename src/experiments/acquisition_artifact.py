"""Artefatto di acquisizione: una Random Forest su statistiche cieche alla forma predice l'etichetta?

Tre stadi (originali, grigio preprocessato, binario) e, sulle originali, cinque
sottoinsiemi di feature. GroupKFold sui firmatari; il caso vale 0,500.

    python -m src.experiments.acquisition_artifact
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR
from src.data.manifest import load_manifest
from src.tables import write_csv

# Statistiche invarianti a ogni permutazione dei pixel: non descrivono il tratto.
INTENSITY_NAMES = ["media", "dev_std", "p5", "p25", "p50", "p75", "p95",
                   "livelli_distinti", "frazione_inchiostro", "soglia_otsu"]
GEOMETRY_NAMES = ["larghezza", "altezza", "proporzioni", "n_pixel", "byte_file"]
SUBSETS = {
    "tutte": INTENSITY_NAMES + GEOMETRY_NAMES,
    "solo intensita'": INTENSITY_NAMES,
    "solo geometria e byte del file": GEOMETRY_NAMES,
    "solo la media dei pixel": ["media"],
    "solo i livelli di grigio distinti": ["livelli_distinti"],
}


def intensity_features(image: np.ndarray) -> list[float]:
    values = image.ravel()
    if values.min() == values.max():
        threshold, ink = float(values.min()), 0.0
    else:
        threshold = float(threshold_otsu(image))
        ink = float((values < threshold).mean())
    return [float(values.mean()), float(values.std()),
            *(float(np.percentile(values, p)) for p in (5, 25, 50, 75, 95)),
            float(np.unique(values).size), ink, threshold]


def raw_features(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    X = []
    for r in rows:
        path = RAW_DIR / r["path"]
        image = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        w, h = int(r["orig_w"]), int(r["orig_h"])
        X.append(intensity_features(image) + [w, h, w / h, w * h, path.stat().st_size])
    return np.asarray(X, dtype=np.float64), INTENSITY_NAMES + GEOMETRY_NAMES


def processed_features(images: np.ndarray) -> tuple[np.ndarray, list[str]]:
    # dopo il preprocessing la geometria e' uguale per tutte le immagini: esclusa
    return np.asarray([intensity_features(a) for a in images], dtype=np.float64), INTENSITY_NAMES


def cross_validated_accuracy(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                             names: list[str], stage: str) -> dict:
    """Accuratezza e AUC in GroupKFold sui firmatari, piu' le cinque feature piu' usate."""
    keep = X.std(axis=0) > 0
    X_kept, kept_names = X[:, keep], [n for n, k in zip(names, keep) if k]
    if X_kept.shape[1] == 0:
        return {"stage": stage, "accuracy": 0.5, "auc": 0.5, "n_feature": 0, "top": [],
                "note": "all features constant"}
    forest = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    probability = cross_val_predict(forest, X_kept, y, groups=groups, cv=GroupKFold(n_splits=5),
                                    method="predict_proba", n_jobs=1)[:, 1]
    forest.fit(X_kept, y)
    order = np.argsort(forest.feature_importances_)[::-1][:5]
    top = [(kept_names[i], round(float(forest.feature_importances_[i]), 3)) for i in order]
    return {"stage": stage, "accuracy": accuracy_score(y, (probability >= 0.5).astype(int)),
            "auc": roc_auc_score(y, probability), "n_feature": X_kept.shape[1], "top": top, "note": ""}


def _top(result: dict) -> str:
    return "; ".join(f"{n}={v}" for n, v in result["top"])


def main() -> None:
    rows = load_manifest()
    y = np.array([1 if r["label"] == "forged" else 0 for r in rows])
    groups = np.array([int(r["signer"]) for r in rows])
    print(f"images: {len(rows)}   genuine: {(y == 0).sum()}   forged: {(y == 1).sum()}")
    print(f"signers: {len(set(groups))}   -> chance level 0.500\n")

    X_raw, raw_names = raw_features(rows)
    results = [cross_validated_accuracy(X_raw, y, groups, raw_names, "raw (originali)")]
    for file_name, stage in (("images_gray.npy", "gray (preprocessate)"),
                             ("images_bin.npy", "bin (binarizzate)")):
        X, names = processed_features(np.load(PROCESSED_DIR / file_name))
        results.append(cross_validated_accuracy(X, y, groups, names, stage))

    print(f"{'stage':24s} {'accuracy':>12s} {'AUC':>8s} {'features':>8s}")
    for r in results:
        print(f"{r['stage']:24s} {r['accuracy']:12.3f} {r['auc']:8.3f} {r['n_feature']:8d}  {_top(r)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv([{"stadio": r["stage"], "accuratezza": f"{r['accuracy']:.4f}", "auc": f"{r['auc']:.4f}",
                "n_feature": r["n_feature"], "feature_principali": _top(r)} for r in results],
              RESULTS_DIR / "artefatto-acquisizione.csv")

    print("\nwhich statistic carries the artifact (original images)")
    subsets = [cross_validated_accuracy(X_raw[:, [raw_names.index(n) for n in wanted]], y, groups,
                                        list(wanted), label)
               for label, wanted in SUBSETS.items()]
    for r in subsets:
        print(f"{r['stage']:34s} {r['n_feature']:3d} {r['accuracy']:12.3f} {r['auc']:8.3f}")
    write_csv([{"sottoinsieme": r["stage"], "n_feature": r["n_feature"],
                "accuratezza": f"{r['accuracy']:.4f}", "auc": f"{r['auc']:.4f}",
                "feature_principali": _top(r)} for r in subsets],
              RESULTS_DIR / "artefatto-sottoinsiemi.csv")


if __name__ == "__main__":
    main()
