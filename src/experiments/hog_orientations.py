"""How many HOG orientations receive votes on binary masks, and the effect of a blur.

On 0/1 masks the central-difference gradient has components in {-1, 0, 1}:
only 4 possible directions. Measures this on the 2,640 masks, and the remedy
(Gaussian blur) on the descriptor alone, on 300 centered masks.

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
SIGMAS = (0.0, 0.5, 1.0, 2.0)          # 0 = unblurred mask, as in the features
N_SAMPLE = 300


def degree_range(orientation: int) -> str:
    return f"{orientation * BIN_DEGREES}-{(orientation + 1) * BIN_DEGREES}"


def constant_share_by_orientation(hog_matrix: np.ndarray) -> np.ndarray:
    """Share of constant positions per orientation; orientation is skimage's last axis."""
    constant = hog_matrix.std(axis=0) == 0
    return constant.reshape(-1, N_ORIENTATIONS).mean(axis=0)


def central_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences with zero borders, as in skimage's HOG."""
    g_row = np.zeros_like(image)
    g_col = np.zeros_like(image)
    g_row[1:-1, :] = image[2:, :] - image[:-2, :]
    g_col[:, 1:-1] = image[:, 2:] - image[:, :-2]
    return g_row, g_col


def angle_histogram(masks: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Gradient shares by count and by magnitude, and distinct angles to a thousandth of a degree."""
    counts = np.zeros(N_ORIENTATIONS)
    magnitude = np.zeros(N_ORIENTATIONS)
    seen = np.zeros(180_000, dtype=bool)     # unsigned directions: 180 degrees equals 0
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
    rows = [{"orientation": orientation, "degrees": degree_range(orientation),
             "pixel_share": round(float(pixel_share[orientation]), 6),
             "magnitude_share": round(float(magnitude_share[orientation]), 6),
             "constant_share_coarse_hog": round(float(coarse_constant[orientation]), 4),
             "constant_share_fine_hog": round(float(fine_constant[orientation]), 4),
             "never_populated": "yes" if pixel_share[orientation] == 0 else "no"}
            for orientation in range(N_ORIENTATIONS)]
    print(f"orientations receiving at least one vote: {int((pixel_share > 0).sum())} of {N_ORIENTATIONS}")
    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "hog-orientations.csv")

    print(f"\nGaussian blur before HOG, on {N_SAMPLE} centred masks (descriptor only)")
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice(len(masks), N_SAMPLE, replace=False))
    centered = np.stack([center_on_centroid(masks[i])[0] for i in sample])
    blur_rows = []
    for sigma in SIGMAS:
        shares, magnitudes, n_distinct_angles = angle_histogram(centered, sigma)
        hog_matrix = np.stack([hog(ndimage.gaussian_filter(mask.astype(np.float32), sigma) if sigma > 0
                                   else mask.astype(np.float32), **HOG_COARSE) for mask in centered])
        live_columns = int((hog_matrix.std(0) > 0).sum())
        in_four = float(shares[[0, 2, 4, 6]].sum())
        print(f"  sigma {sigma:.1f}: live orientations {int((shares > 0).sum())}, "
              f"distinct angles {n_distinct_angles}, share in the 4 classes {in_four:.4f}, live coarse columns {live_columns}/{hog_matrix.shape[1]}")
        blur_rows.append({"sigma": sigma, "live_orientations": int((shares > 0).sum()),
                          "distinct_angles_millidegree": n_distinct_angles,
                          "pixel_share_in_4_bins": round(in_four, 4),
                          "magnitude_share_in_4_bins": round(float(magnitudes[[0, 2, 4, 6]].sum()), 4),
                          "live_coarse_hog_columns": live_columns,
                          "coarse_hog_columns": hog_matrix.shape[1],
                          "images": N_SAMPLE})
    write_csv(blur_rows, RESULTS_DIR / "hog-blur.csv")


if __name__ == "__main__":
    main()
