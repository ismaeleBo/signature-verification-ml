"""Accesso al manifest e alle immagini preprocessate."""
from __future__ import annotations

import csv

import numpy as np

from src.config import PROCESSED_DIR


def load_manifest() -> list[dict]:
    """Una riga per immagine: indice, percorso, firmatario, etichetta e misure del preprocessing."""
    with open(PROCESSED_DIR / "manifest.csv") as fh:
        return list(csv.DictReader(fh))


def load_images(variant: str) -> np.ndarray:
    """Array uint8 (N, 128, 256); `variant` e' 'gray', 'bin' o 'skel'."""
    return np.load(PROCESSED_DIR / f"images_{variant}.npy")
