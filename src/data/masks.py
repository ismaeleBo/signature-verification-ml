"""Cache of the centered binary masks fed to the siamese network."""
from __future__ import annotations

import numpy as np

from src.config import PROCESSED_DIR
from src.features.alignment import center_on_centroid
from src.legacy import existing

CACHE = PROCESSED_DIR / "centered_masks.npy"     # untracked


def centered_masks(recompute: bool = False) -> np.ndarray:
    """(N, 192, 384) uint8 in {0, 1}, ink = 1; each mask depends only on its own image."""
    cache = existing(CACHE)
    if cache.exists() and not recompute:
        return np.load(cache)
    binary = np.load(PROCESSED_DIR / "images_bin.npy")
    out = np.stack([center_on_centroid(image > 127)[0] for image in binary]).astype(np.uint8)
    assert ((binary > 127).sum(axis=(1, 2)) == out.sum(axis=(1, 2))).all(), "ink lost while centering"
    np.save(CACHE, out)
    return out
