"""Due confronti appaiati su validation, con configurazioni fissate prima del run.

1. HOG fine con sfocatura sigma = 0,5 contro senza, come coseno con aggregazione per massimo.
2. Sullo stesso HOG grossolano ridotto a 32 componenti (PCA stimata sul
   training): SVM lineare (C = 1, aggregazione media) sul coseno contro SVM
   sulle 32 differenze assolute. Il coseno qui usa coordinate centrate dalla PCA.

    python -m src.experiments.hog_ablations
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import hog

from src.config import PROCESSED_DIR, RESULTS_DIR
from src.data.pair_data import PairData, load_pair_data
from src.data.splits import load_split, train_images
from src.evaluation.bootstrap import bootstrap_eer_diff
from src.evaluation.metrics import condition_masks, eer
from src.features.alignment import center_on_centroid
from src.features.handcrafted import HOG_FINE, compress_hog, load_features
from src.models.classic import decision_scores, svm_pipeline
from src.tables import write_csv

BLUR_SIGMA = 0.5


def cosines(vectors: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Coseno per coppia in float32; zero se una norma e' nulla."""
    norms = np.linalg.norm(vectors, axis=1)
    scores = np.zeros(len(a), dtype=np.float32)
    for k, (i, j) in enumerate(zip(a, b)):
        denominator = norms[i] * norms[j]
        if denominator:
            scores[k] = (vectors[i] @ vectors[j]) / denominator
    return scores


def paired_comparison(name: str, reference: np.ndarray, alternative: np.ndarray,
                      data: PairData) -> list[dict]:
    rows = []
    for condition, mask in condition_masks(data.val_kinds, data.ink_gap).items():
        estimate = bootstrap_eer_diff(alternative, reference, data.val_labels, data.val_groups, mask)
        rows.append({"confronto": name, "condizione": condition,
                     "EER_riferimento": round(eer(reference[mask], data.val_labels[mask])[0], 4),
                     "EER_alternativa": estimate["EER"], "diff": estimate["diff"],
                     "ic95_inf": estimate["diff_ic95"][0], "ic95_sup": estimate["diff_ic95"][1]})
    return rows


def main() -> None:
    split = load_split()
    features = load_features()
    data = load_pair_data(split, features["ink"][:, 0])

    # solo le firme usate dalle decisioni di validation
    ids, inverse = np.unique(np.concatenate([data.val_a, data.val_b]), return_inverse=True)
    local_a, local_b = np.split(inverse, 2)
    masks = np.load(PROCESSED_DIR / "images_bin.npy", mmap_mode="r")
    blurred = []
    for i in ids:
        centered, _ = center_on_centroid(masks[i] > 127)
        blurred.append(hog(ndimage.gaussian_filter(centered.astype(np.float32), BLUR_SIGMA), **HOG_FINE))
    plain_scores = cosines(features["hog_fine"][ids], local_a, local_b).reshape(-1, data.n_references).max(axis=1)
    blurred_scores = cosines(np.stack(blurred), local_a, local_b).reshape(-1, data.n_references).max(axis=1)
    rows = paired_comparison("HOG fine: sigma 0.5 meno 0, coseno/max", plain_scores, blurred_scores, data)

    compressed = compress_hog(features, train_images(split))
    cols = [i for i, n in enumerate(compressed["shape_names"]) if n.startswith("hog_pc_")]
    components = compressed["shape"][:, cols]

    def linear_svm_scores(X_train, X_val):
        model = svm_pipeline().set_params(svc__kernel="linear", svc__C=1.0)
        model.fit(X_train, data.train_labels)
        return decision_scores(model, X_val, data.n_references, "mean")

    ta, tb = data.train_a, data.train_b
    cosine_scores = linear_svm_scores(cosines(components, ta, tb)[:, None],
                                      cosines(components, data.val_a, data.val_b)[:, None])
    difference_scores = linear_svm_scores(np.abs(components[ta] - components[tb]),
                                          np.abs(components[data.val_a] - components[data.val_b]))
    rows += paired_comparison("HOG PCA32: differenze meno coseno, SVM/media", cosine_scores,
                              difference_scores, data)
    write_csv(rows, RESULTS_DIR / "hog-confronti-validation.csv")


if __name__ == "__main__":
    main()
