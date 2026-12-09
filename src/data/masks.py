"""Cache delle maschere binarie centrate, ingresso della CNN."""
from __future__ import annotations

import numpy as np

from src.config import PROCESSED_DIR
from src.features.alignment import center_on_centroid

CACHE = PROCESSED_DIR / "maschere_centrate.npy"     # nome storico, non versionato


def centered_masks(recompute: bool = False) -> np.ndarray:
    """(N, 192, 384) uint8 in {0, 1}, inchiostro = 1; ogni maschera dipende solo dalla sua immagine."""
    if CACHE.exists() and not recompute:
        return np.load(CACHE)
    binary = np.load(PROCESSED_DIR / "images_bin.npy")
    out = np.stack([center_on_centroid(b > 127)[0] for b in binary]).astype(np.uint8)
    assert ((binary > 127).sum(axis=(1, 2)) == out.sum(axis=(1, 2))).all(), "ink lost while centering"
    np.save(CACHE, out)
    return out
