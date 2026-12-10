"""Access to the manifest and the preprocessed images."""
from __future__ import annotations

import csv

import numpy as np

from src.config import PROCESSED_DIR


def load_manifest() -> list[dict]:
    """One row per image: index, path, signer, label and preprocessing measures."""
    with open(PROCESSED_DIR / "manifest.csv") as fh:
        return list(csv.DictReader(fh))


def load_images(variant: str) -> np.ndarray:
    """uint8 array (N, 128, 256); `variant` is 'gray', 'bin' or 'skel'."""
    return np.load(PROCESSED_DIR / f"images_{variant}.npy")
