"""Rappresentazione di una coppia: |f_a - f_b| dei blocchi scelti, piu' tre somiglianze dirette.

La rappresentazione e' simmetrica nell'ordine della coppia e non contiene
l'identita' del firmatario.
"""
from __future__ import annotations

import numpy as np

from src.features.handcrafted import add_pair_maps

PAIR_NAMES = ["chamfer", "iou", "hog_coseno"]
BLOCKS = ("forma", "spessore_pressione", "entrambe")


def group_of(name: str) -> str:
    """Gruppo di una colonna del vettore di coppia, per ablation e importanze."""
    if name.startswith("hog_") and name != "hog_coseno":
        return "hog"
    if name.startswith("prof_") or name.startswith("nu") or name in (
            "aspetto", "centroide_y", "centroide_x"):
        return "geometria"
    if name in PAIR_NAMES:
        return "coppia"
    return "spessore_pressione"


def block_of(name: str) -> str:
    return "spessore_pressione" if group_of(name) == "spessore_pressione" else "forma"


def pair_similarities(features: dict, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Chamfer negato, IoU e coseno di HOG fine sulle maschere centrate: alto = simile (float32)."""
    features = add_pair_maps(features)
    out = np.empty((len(a), 3), dtype=np.float32)
    masks, distances, hog_fine = features["masks_c"], features["edt"], features["hog_fine"]
    norms = np.linalg.norm(hog_fine, axis=1)
    for k, (i, j) in enumerate(zip(a, b)):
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


def pair_matrix(features: dict, a, b, block: str = "entrambe") -> tuple[np.ndarray, list[str]]:
    """Vettori di coppia per il blocco 'forma', 'spessore_pressione' o 'entrambe'.

    Le somiglianze dirette sono misure di forma: entrano solo con i blocchi che la includono.
    """
    a, b = np.asarray(a), np.asarray(b)
    parts, names = [], []
    if block in ("forma", "entrambe"):
        parts.append(np.abs(features["shape"][a] - features["shape"][b]))
        names += [str(n) for n in features["shape_names"]]
        parts.append(pair_similarities(features, a, b))
        names += PAIR_NAMES
    if block in ("spessore_pressione", "entrambe"):
        parts.append(np.abs(features["ink"][a] - features["ink"][b]))
        names += [str(n) for n in features["ink_names"]]
    return np.concatenate(parts, axis=1), names
