"""Pair representation: |f(left) - f(right)| of the chosen blocks, plus three direct similarities.

The representation is symmetric in the pair order and does not contain the
signer's identity.
"""
from __future__ import annotations

import numpy as np

from src.features.handcrafted import add_pair_maps

PAIR_NAMES = ["chamfer", "iou", "hog_cosine"]
BLOCKS = ("shape", "thickness_pressure", "both")
GEOMETRY_NAMES = ("aspect_ratio", "centroid_y", "centroid_x")
# Order of the groups in the importance tables.
GROUPS = ("pair", "geometry", "hog", "thickness_pressure")


def group_of(name: str) -> str:
    """Group of a pair-vector column, for ablations and importances."""
    if name.startswith("hog_") and name != "hog_cosine":
        return "hog"
    if name.startswith(("row_profile_", "col_profile_", "nu")) or name in GEOMETRY_NAMES:
        return "geometry"
    if name in PAIR_NAMES:
        return "pair"
    return "thickness_pressure"


def block_of(name: str) -> str:
    return "thickness_pressure" if group_of(name) == "thickness_pressure" else "shape"


def pair_similarities(features: dict, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Negated chamfer, IoU and fine-HOG cosine on the centered masks; high = similar (float32)."""
    features = add_pair_maps(features)
    out = np.empty((len(left), 3), dtype=np.float32)
    masks, distances, hog_fine = features["masks_c"], features["edt"], features["hog_fine"]
    norms = np.linalg.norm(hog_fine, axis=1)
    for k, (i, j) in enumerate(zip(left, right)):
        mask_i, mask_j = masks[i], masks[j]
        if mask_i.any() and mask_j.any():
            out[k, 0] = -(distances[j][mask_i].mean() + distances[i][mask_j].mean()) / 2.0
        else:
            out[k, 0] = -1e3
        union = np.logical_or(mask_i, mask_j).sum()
        out[k, 1] = np.logical_and(mask_i, mask_j).sum() / union if union else 0.0
        norm = norms[i] * norms[j]
        out[k, 2] = hog_fine[i] @ hog_fine[j] / norm if norm else 0.0
    return out


def pair_matrix(features: dict, left, right, block: str = "both") -> tuple[np.ndarray, list[str]]:
    """Pair vectors for the 'shape', 'thickness_pressure' or 'both' block.

    The direct similarities measure shape: they enter only with the blocks that include it.
    """
    left, right = np.asarray(left), np.asarray(right)
    parts, names = [], []
    if block in ("shape", "both"):
        parts.append(np.abs(features["shape"][left] - features["shape"][right]))
        names += [str(n) for n in features["shape_names"]]
        parts.append(pair_similarities(features, left, right))
        names += PAIR_NAMES
    if block in ("thickness_pressure", "both"):
        parts.append(np.abs(features["ink"][left] - features["ink"][right]))
        names += [str(n) for n in features["ink_names"]]
    return np.concatenate(parts, axis=1), names
