"""Quante orientazioni di HOG ricevono voti sulle maschere binarie, e l'effetto di una sfocatura.

Sulle maschere 0/1 il gradiente a differenze centrali ha componenti in
{-1, 0, 1}: solo 4 direzioni possibili. Misura il fatto sulle 2.640
maschere e il rimedio (sfocatura gaussiana) sul solo descrittore, su 300
maschere centrate.

    python -m src.experiments.hog_orientations
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import hog

from src.config import PROCESSED_DIR, RESULTS_DIR
from src.features.alignment import center_on_centroid
from src.features.handcrafted import HOG_COARSE, load_features
from src.tables import write_csv

N_ORIENTATIONS = 9
BIN_DEGREES = 180 // N_ORIENTATIONS
SIGMAS = (0.0, 0.5, 1.0, 2.0)          # 0 = maschera senza sfocatura, come nelle feature
N_SAMPLE = 300


def degree_range(orientation: int) -> str:
    return f"{orientation * BIN_DEGREES}-{(orientation + 1) * BIN_DEGREES}"


def constant_share_by_orientation(hog_matrix: np.ndarray) -> np.ndarray:
    """Quota di posizioni costanti per orientazione; l'orientazione e' l'ultimo asse di skimage."""
    constant = hog_matrix.std(axis=0) == 0
    return constant.reshape(-1, N_ORIENTATIONS).mean(axis=0)


def central_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Differenze centrali con bordi a zero, come nel HOG di skimage."""
    g_row = np.zeros_like(image)
    g_col = np.zeros_like(image)
    g_row[1:-1, :] = image[2:, :] - image[:-2, :]
    g_col[:, 1:-1] = image[:, 2:] - image[:, :-2]
    return g_row, g_col


def angle_histogram(masks: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Quote per numero e per magnitudine dei gradienti, e angoli distinti al millesimo di grado."""
    counts = np.zeros(N_ORIENTATIONS)
    magnitude = np.zeros(N_ORIENTATIONS)
    seen = np.zeros(180_000, dtype=bool)     # direzioni senza verso: 180 gradi coincide con 0
    for mask in masks:
        image = mask.astype(np.float64)
        if sigma > 0:
            image = ndimage.gaussian_filter(image, sigma)
        g_row, g_col = central_gradients(image)
        edge = (g_row != 0) | (g_col != 0)
        angles = np.rad2deg(np.arctan2(g_row[edge], g_col[edge])) % 180
        bins = np.minimum((angles // BIN_DEGREES).astype(int), N_ORIENTATIONS - 1)
        counts += np.bincount(bins, minlength=N_ORIENTATIONS)
        magnitude += np.bincount(bins, weights=np.hypot(g_row[edge], g_col[edge]), minlength=N_ORIENTATIONS)
        seen[np.rint(angles * 1000).astype(int) % 180_000] = True
    return counts / counts.sum(), magnitude / magnitude.sum(), int(seen.sum())


def main() -> None:
    features = load_features()
    names = [str(n) for n in features["shape_names"]]
    coarse = features["shape"][:, [i for i, n in enumerate(names) if n.startswith("hog_")]]
    fine = features["hog_fine"]
    print(f"coarse HOG {coarse.shape}, fine HOG {fine.shape}, images {len(coarse)}")

    coarse_constant, fine_constant = constant_share_by_orientation(coarse), constant_share_by_orientation(fine)
    print(f"constant columns: coarse {int((coarse.std(0) == 0).sum())}/{coarse.shape[1]}, "
          f"fine {int((fine.std(0) == 0).sum())}/{fine.shape[1]}")

    masks = np.load(PROCESSED_DIR / "images_bin.npy") > 127
    pixel_share, magnitude_share, n_angles = angle_histogram(masks, 0.0)
    print(f"distinct gradient angles over {len(masks)} masks: {n_angles}")
    rows = [{"orientazione": o, "gradi": degree_range(o),
             "quota_pixel_con_gradiente": round(float(pixel_share[o]), 6),
             "quota_magnitudine": round(float(magnitude_share[o]), 6),
             "quota_costante_hog_grossolano": round(float(coarse_constant[o]), 4),
             "quota_costante_hog_fine": round(float(fine_constant[o]), 4),
             "mai_popolata": "sì" if pixel_share[o] == 0 else "no"}
            for o in range(N_ORIENTATIONS)]
    print(f"orientations receiving at least one vote: {int((pixel_share > 0).sum())} of {N_ORIENTATIONS}")
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "hog-orientazioni.csv")

    print(f"\nGaussian blur before HOG, on {N_SAMPLE} centred masks (descriptor only)")
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(len(masks), N_SAMPLE, replace=False))
    centered = np.stack([center_on_centroid(masks[i])[0] for i in sample])
    blur_rows = []
    for sigma in SIGMAS:
        shares, magnitudes, n = angle_histogram(centered, sigma)
        hog_matrix = np.stack([hog(ndimage.gaussian_filter(m.astype(np.float32), sigma) if sigma > 0
                                   else m.astype(np.float32), **HOG_COARSE) for m in centered])
        live_columns = int((hog_matrix.std(0) > 0).sum())
        in_four = float(shares[[0, 2, 4, 6]].sum())
        print(f"  sigma {sigma:.1f}: live orientations {int((shares > 0).sum())}, distinct angles {n}, "
              f"share in the 4 classes {in_four:.4f}, live coarse columns {live_columns}/{hog_matrix.shape[1]}")
        blur_rows.append({"sigma": sigma, "orientazioni_vive": int((shares > 0).sum()),
                          "angoli_distinti_al_millesimo": n,
                          "quota_pixel_nelle_4_classi": round(in_four, 4),
                          "quota_magnitudine_nelle_4_classi": round(float(magnitudes[[0, 2, 4, 6]].sum()), 4),
                          "colonne_hog_grossolano_vive": live_columns,
                          "colonne_hog_grossolano_totali": hog_matrix.shape[1],
                          "immagini": N_SAMPLE})
    write_csv(blur_rows, RESULTS_DIR / "hog-sfocatura.csv")


if __name__ == "__main__":
    main()
