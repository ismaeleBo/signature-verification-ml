"""Acquisition artifact: can a Random Forest on shape-blind statistics predict the label?

Three stages (original, preprocessed gray, binary) and, on the originals, five
feature subsets. GroupKFold on signers; chance level is 0.500.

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

# Statistics invariant to any permutation of the pixels: they do not describe the stroke.
INTENSITY_NAMES = ["mean", "std", "p5", "p25", "p50", "p75", "p95",
                   "distinct_levels", "ink_fraction", "otsu_threshold"]
GEOMETRY_NAMES = ["width", "height", "aspect_ratio", "n_pixels", "file_bytes"]
SUBSETS = {
    "all": INTENSITY_NAMES + GEOMETRY_NAMES,
    "intensity only": INTENSITY_NAMES,
    "geometry and file size only": GEOMETRY_NAMES,
    "pixel mean only": ["mean"],
    "distinct gray levels only": ["distinct_levels"],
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
    image_vectors = []
    for r in rows:
        path = RAW_DIR / r["path"]
        image = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        width, height = int(r["orig_w"]), int(r["orig_h"])
        image_vectors.append(intensity_features(image)
                             + [width, height, width / height, width * height, path.stat().st_size])
    return np.asarray(image_vectors, dtype=np.float64), INTENSITY_NAMES + GEOMETRY_NAMES


def processed_features(images: np.ndarray) -> tuple[np.ndarray, list[str]]:
    # after preprocessing every image has the same geometry: left out
    return np.asarray([intensity_features(image) for image in images], dtype=np.float64), INTENSITY_NAMES


def cross_validated_accuracy(image_vectors: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                             names: list[str], stage: str) -> dict:
    """Accuracy and AUC with GroupKFold on signers, plus the five most used features."""
    keep = image_vectors.std(axis=0) > 0
    kept_vectors = image_vectors[:, keep]
    kept_names = [name for name, kept in zip(names, keep) if kept]
    if kept_vectors.shape[1] == 0:
        return {"stage": stage, "accuracy": 0.5, "auc": 0.5, "n_feature": 0, "top": [],
                "note": "all features constant"}
    forest = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    probability = cross_val_predict(forest, kept_vectors, labels, groups=groups, cv=GroupKFold(n_splits=5),
                                    method="predict_proba", n_jobs=1)[:, 1]
    forest.fit(kept_vectors, labels)
    order = np.argsort(forest.feature_importances_)[::-1][:5]
    top = [(kept_names[i], round(float(forest.feature_importances_[i]), 3)) for i in order]
    return {"stage": stage, "accuracy": accuracy_score(labels, (probability >= 0.5).astype(int)),
            "auc": roc_auc_score(labels, probability), "n_feature": kept_vectors.shape[1], "top": top,
            "note": ""}


def _top(result: dict) -> str:
    return "; ".join(f"{name}={importance}" for name, importance in result["top"])


def main() -> None:
    rows = load_manifest()
    labels = np.array([1 if r["label"] == "forged" else 0 for r in rows])
    groups = np.array([int(r["signer"]) for r in rows])
    print(f"images: {len(rows)}   genuine: {(labels == 0).sum()}   forged: {(labels == 1).sum()}")
    print(f"signers: {len(set(groups))}   -> chance level 0.500\n")

    raw_vectors, raw_names = raw_features(rows)
    results = [cross_validated_accuracy(raw_vectors, labels, groups, raw_names, "raw (original)")]
    for file_name, stage in (("images_gray.npy", "gray (preprocessed)"),
                             ("images_bin.npy", "bin (binarized)")):
        vectors, names = processed_features(np.load(PROCESSED_DIR / file_name))
        results.append(cross_validated_accuracy(vectors, labels, groups, names, stage))

    print(f"{'stage':24s} {'accuracy':>12s} {'AUC':>8s} {'features':>8s}")
    for r in results:
        print(f"{r['stage']:24s} {r['accuracy']:12.3f} {r['auc']:8.3f} {r['n_feature']:8d}  {_top(r)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv([{"stage": r["stage"], "accuracy": f"{r['accuracy']:.4f}", "auc": f"{r['auc']:.4f}",
                "n_features": r["n_feature"], "top_features": _top(r)} for r in results],
              RESULTS_DIR / "acquisition-artifact.csv")

    print("\nwhich statistic carries the artifact (original images)")
    subsets = [cross_validated_accuracy(raw_vectors[:, [raw_names.index(name) for name in wanted]], labels,
                                        groups, list(wanted), label)
               for label, wanted in SUBSETS.items()]
    for r in subsets:
        print(f"{r['stage']:34s} {r['n_feature']:3d} {r['accuracy']:12.3f} {r['auc']:8.3f}")
    write_csv([{"subset": r["stage"], "n_features": r["n_feature"],
                "accuracy": f"{r['accuracy']:.4f}", "auc": f"{r['auc']:.4f}",
                "top_features": _top(r)} for r in subsets],
              RESULTS_DIR / "acquisition-artifact-subsets.csv")


if __name__ == "__main__":
    main()
