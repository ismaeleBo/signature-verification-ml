"""Handcrafted features of a single signature, in two blocks, and their cache.

Shape block: coarse HOG, projection profiles and normalized moments (how the
ink is distributed, not how much), bounding-box geometry. Thickness and
pressure block: amount of ink, skeleton length, stroke width, intensity inside
the stroke, connected components.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import hog
from skimage.measure import moments_central, moments_normalized

from src.config import PROCESSED_DIR
from src.features.alignment import center_on_centroid
from src.legacy import feature_name

CACHE = PROCESSED_DIR / "features.npz"

# Fine HOG: only for the pair cosine (9,108 values on the 192x384 canvas).
# On a binary mask the gradient takes only 4 directions.
HOG_FINE = dict(orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), feature_vector=True)
# Coarse HOG: part of the vector, 6 x 12 cells x 9 orientations = 648 values.
HOG_COARSE = dict(orientations=9, pixels_per_cell=(32, 32),
                  cells_per_block=(1, 1), feature_vector=True)
HOG_PCA_COMPONENTS = 32
# Columns of the thickness and pressure block computed from the gray image;
# all the other features come from the binary mask.
GRAY_LEVEL_NAMES = ("pressure", "pressure_sd")

N_ROW_BINS = 16      # row profile: 192 rows -> 16 bands of 12
N_COL_BINS = 32      # column profile: 384 columns -> 32 bands of 12


def _profile(mask: np.ndarray, axis: int, bins: int) -> np.ndarray:
    profile = mask.sum(axis=axis).astype(np.float64)
    profile = profile.reshape(bins, -1).sum(axis=1)
    total = profile.sum()
    return profile / total if total else profile


def _moments(mask: np.ndarray) -> np.ndarray:
    """Normalized central moments of order 2 and 3: 7 values."""
    normalized = moments_normalized(moments_central(mask.astype(np.float64), order=3), order=3)
    orders = ((2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))
    return np.array([normalized[order] for order in orders])


def shape_vector(centered: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Shape block: HOG, profiles and moments on the centered mask, geometry on the original one."""
    names, parts = [], []

    coarse_hog = hog(centered.astype(np.float32), **HOG_COARSE)
    parts.append(coarse_hog)
    names += [f"hog_{i}" for i in range(coarse_hog.size)]

    rows = _profile(centered, axis=1, bins=N_ROW_BINS)
    cols = _profile(centered, axis=0, bins=N_COL_BINS)
    parts += [rows, cols]
    names += [f"row_profile_{i}" for i in range(rows.size)]
    names += [f"col_profile_{i}" for i in range(cols.size)]

    parts.append(_moments(centered))
    names += ["nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"]

    stroke_rows, stroke_columns = np.nonzero(mask)
    if stroke_rows.size:
        box_height = stroke_rows.max() - stroke_rows.min() + 1
        box_width = stroke_columns.max() - stroke_columns.min() + 1
        cy, cx = ndimage.center_of_mass(mask)
        geometry = np.array([box_width / box_height,                     # aspect ratio
                             (cy - stroke_rows.min()) / box_height,      # centroid inside the box
                             (cx - stroke_columns.min()) / box_width])
    else:
        geometry = np.array([0.0, 0.5, 0.5])
    parts.append(geometry)
    names += ["aspect_ratio", "centroid_y", "centroid_x"]
    return np.concatenate(parts), names


def ink_vector(mask: np.ndarray, skeleton: np.ndarray, gray: np.ndarray
               ) -> tuple[np.ndarray, list[str]]:
    """Thickness and pressure block."""
    intensity = gray.astype(np.float64) / 255.0
    ink = intensity[mask] if mask.any() else np.array([0.0])
    n_components = ndimage.label(mask)[1]
    values = np.array([
        mask.mean(),                                # ink fraction
        skeleton.mean(),                            # stroke length
        mask.sum() / max(skeleton.sum(), 1),        # mean stroke width
        ink.mean(),                                 # pressure
        ink.std(),                                  # pressure variability
        float(n_components),
    ])
    return values, ["ink_fraction", "skeleton_length", "stroke_width",
                    "pressure", "pressure_sd", "components"]


def compute_all(verbose: bool = True) -> dict:
    """Features of the 2,640 images; no dataset statistics, so nothing to fit on training."""
    gray = np.load(PROCESSED_DIR / "images_gray.npy")
    binary = np.load(PROCESSED_DIR / "images_bin.npy")
    skeleton = np.load(PROCESSED_DIR / "images_skel.npy")
    n_images = len(binary)

    shape_rows, ink_rows, hog_fine, centered_all, shifts = [], [], [], [], []
    shape_names = ink_names = None
    for i in range(n_images):
        mask = binary[i] > 127
        skel = skeleton[i] > 127
        centered, shift = center_on_centroid(mask)
        shifts.append(shift)
        shape, shape_names = shape_vector(centered, mask)
        ink, ink_names = ink_vector(mask, skel, gray[i])
        shape_rows.append(shape)
        ink_rows.append(ink)
        hog_fine.append(hog(centered.astype(np.float32), **HOG_FINE).astype(np.float32))
        centered_all.append(centered)
        if verbose and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n_images}")

    centered_all = np.stack(centered_all)
    lost = (binary > 127).sum(axis=(1, 2)) - centered_all.sum(axis=(1, 2))
    assert (lost == 0).all(), f"margin too small: {int((lost > 0).sum())} signatures lose ink"
    return {
        "shape": np.stack(shape_rows).astype(np.float32),
        "ink": np.stack(ink_rows).astype(np.float32),
        "hog_fine": np.stack(hog_fine),
        "masks_c": centered_all,
        "shape_names": np.array(shape_names),
        "ink_names": np.array(ink_names),
        "shifts": np.array(shifts, dtype=np.int16),
    }


def load_features(recompute: bool = False) -> dict:
    """From the cache, or compute and save. Masks and distance maps stay in memory.

    Feature names in caches written before the English translation are translated on load.
    """
    if CACHE.exists() and not recompute:
        cached = np.load(CACHE)
        out = {k: cached[k] for k in cached.files}
        for key in ("shape_names", "ink_names"):
            out[key] = np.array([feature_name(str(n)) for n in out[key]])
        return out
    features = compute_all()
    np.savez_compressed(CACHE, **{k: v for k, v in features.items() if k != "masks_c"})
    return features


def add_pair_maps(features: dict) -> dict:
    """Add centered masks and distance transforms if missing."""
    if "edt" in features:
        return features
    if "masks_c" not in features:
        binary = np.load(PROCESSED_DIR / "images_bin.npy")
        features["masks_c"] = np.stack([center_on_centroid(image > 127)[0] for image in binary])
    features["edt"] = np.stack([ndimage.distance_transform_edt(~mask).astype(np.float32)
                                for mask in features["masks_c"]])
    return features


def compress_hog(features: dict, train_images, n_components: int = HOG_PCA_COMPONENTS) -> dict:
    """Copy with the HOG columns replaced by a PCA fitted on `train_images` only."""
    from sklearn.decomposition import PCA
    names = [str(n) for n in features["shape_names"]]
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_")]
    other_cols = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    hog_values = features["shape"][:, hog_cols]
    pca = PCA(n_components, random_state=0).fit(hog_values[sorted(train_images)])
    projected = pca.transform(hog_values).astype(np.float32)
    out = dict(features)
    out["shape"] = np.concatenate([features["shape"][:, other_cols], projected], axis=1)
    out["shape_names"] = np.array([names[i] for i in other_cols] +
                                  [f"hog_pc_{k}" for k in range(n_components)])
    out["hog_pca_explained_variance"] = float(pca.explained_variance_ratio_.sum())
    return out
