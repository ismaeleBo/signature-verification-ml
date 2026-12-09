"""Diagnosi su validation di comparatori di forma, scheletro, spessore e pressione.

A: comparatori di forma sull'immagine piena. B: le stesse misure sullo
scheletro, dove lo spessore vale 1 px ovunque. C: spessore e pressione da soli
e HOG su grigio, binaria e scheletro. Aggregazione per massimo.

    python -m src.experiments.shape_diagnostics
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import hog

from src.config import PROCESSED_DIR, RESULTS_DIR
from src.data.pairs import eval_decisions
from src.data.splits import load_split
from src.evaluation.metrics import auc_roc, condition_masks, eer, kinds_of, labels_of, score_decisions
from src.tables import write_csv

HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                  feature_vector=True)
# Nomi delle condizioni come compaiono in fase3-diagnosi-forma.csv.
CONDITION_NAMES = {"combinata": "combinata", "pulita": "pulita (pos vs casuali)",
                   "abili": "contaminata (pos vs abili)"}


def precompute(indices: list[int]) -> dict:
    """Maschere, scheletri, mappe di distanza, HOG e misure scalari delle immagini indicate."""
    gray = np.load(PROCESSED_DIR / "images_gray.npy")
    binary = np.load(PROCESSED_DIR / "images_bin.npy")
    skeleton = np.load(PROCESSED_DIR / "images_skel.npy")
    cache = {}
    for i in indices:
        mask = binary[i] > 127
        skel = skeleton[i] > 127
        intensity = gray[i].astype(np.float32) / 255.0
        ink_pixels = intensity[mask] if mask.any() else np.array([0.0], dtype=np.float32)
        centroid = ndimage.center_of_mass(mask) if mask.any() else (mask.shape[0] / 2, mask.shape[1] / 2)
        cache[i] = {
            "mask": mask, "skel": skel, "centroid": centroid,
            "edt": ndimage.distance_transform_edt(~mask).astype(np.float32),
            "edt_skel": ndimage.distance_transform_edt(~skel).astype(np.float32),
            "ink": float(mask.mean()),
            "ink_skel": float(skel.mean()),
            "spessore": float(mask.sum()) / max(float(skel.sum()), 1.0),
            "pressione": float(ink_pixels.mean()),        # quanto e' scuro il tratto
            "pressione_sd": float(ink_pixels.std()),
            "hog_gray": hog(intensity, **HOG_PARAMS),
            "hog_bin": hog(mask.astype(np.float32), **HOG_PARAMS),
            "hog_skel": hog(skel.astype(np.float32), **HOG_PARAMS),
        }
    return cache


def cosine(key: str):
    def score(cache, a, b):
        u, v = cache[a][key], cache[b][key]
        norm = np.linalg.norm(u) * np.linalg.norm(v)
        return float(u @ v / norm) if norm else 0.0
    return score


def scalar_gap(key: str):
    """Differenza assoluta di una grandezza scalare, negata."""
    return lambda cache, a, b: -float(abs(cache[a][key] - cache[b][key]))


def iou(cache, a, b, aligned: bool = False):
    x, y = cache[a]["mask"], cache[b]["mask"]
    if aligned:
        dy = int(round(cache[a]["centroid"][0] - cache[b]["centroid"][0]))
        dx = int(round(cache[a]["centroid"][1] - cache[b]["centroid"][1]))
        y = ndimage.shift(y.astype(np.uint8), (dy, dx), order=0, cval=0) > 0
    union = np.logical_or(x, y).sum()
    return float(np.logical_and(x, y).sum() / union) if union else 0.0


def chamfer(cache, a, b, key: str = "mask", edt: str = "edt"):
    """Distanza di chamfer simmetrica, negata: uno scostamento di pochi pixel costa poco."""
    mask_a, mask_b = cache[a][key], cache[b][key]
    if not mask_a.any() or not mask_b.any():
        return -1e3
    return -float((cache[b][edt][mask_a].mean() + cache[a][edt][mask_b].mean()) / 2.0)


def run_block(title: str, scorers: dict, cache: dict, val, labels, kinds,
              density_key: str = "ink", density_column: bool = True) -> list[dict]:
    masks = {CONDITION_NAMES[k]: m for k, m in condition_masks(kinds).items()}
    gap = np.array([np.mean([abs(cache[d.query][density_key] - cache[r][density_key])
                             for r in d.references]) for d in val])
    matched = gap <= np.quantile(gap, 1 / 3)

    print(f"\n{title}")
    rows = []
    for name, scorer in scorers.items():
        scores = score_decisions(val, lambda a, b, f=scorer: f(cache, a, b), "max")
        row = {"esperimento": title, "comparatore": name}
        for condition, mask in masks.items():
            row[f"EER {condition}"] = round(eer(scores[mask], labels[mask])[0], 4)
            row[f"AUC {condition}"] = round(auc_roc(scores[mask], labels[mask]), 4)
        matched_eer = eer(scores[matched], labels[matched])[0]
        row["EER densita appaiata"] = round(matched_eer, 4)
        row["scarto densita"] = round(matched_eer - row["EER combinata"], 4)
        rows.append(row)
        line = (f"{name:34s} comb {row['EER combinata']:.3f}  clean "
                f"{row['EER pulita (pos vs casuali)']:.3f}  skilled "
                f"{row['EER contaminata (pos vs abili)']:.3f}  AUC clean "
                f"{row['AUC pulita (pos vs casuali)']:.3f}")
        if density_column:
            line += f"  dens.matched {row['EER densita appaiata']:.3f}"
        print(line)
    return rows


def main() -> None:
    split = load_split()
    val = eval_decisions(split, "val", seed=42)
    labels, kinds = labels_of(val), kinds_of(val)
    indices = sorted({d.query for d in val} | {r for d in val for r in d.references})
    print(f"validation: {len(val)} decisions, {len(indices)} images")
    cache = precompute(indices)

    thickness = np.array([cache[i]["spessore"] for i in indices])
    pressure = np.array([cache[i]["pressione"] for i in indices])
    print(f"stroke thickness: median {np.median(thickness):.2f} px, "
          f"range {thickness.min():.2f}-{thickness.max():.2f}")
    print(f"pressure (intensity inside the stroke): median {np.median(pressure):.3f}, "
          f"range {pressure.min():.3f}-{pressure.max():.3f}")

    rows = run_block("A. Comparatori di forma, su immagine piena", {
        "ink (nessuna forma)": scalar_gap("ink"),
        "iou": lambda c, a, b: iou(c, a, b, aligned=False),
        "iou con centroidi allineati": lambda c, a, b: iou(c, a, b, aligned=True),
        "chamfer": chamfer,
        "hog coseno": cosine("hog_bin"),
    }, cache, val, labels, kinds)
    rows += run_block("B. Le stesse misure sullo scheletro (spessore = 1 px ovunque)", {
        "ink su scheletro": scalar_gap("ink_skel"),
        "chamfer su scheletro": lambda c, a, b: chamfer(c, a, b, "skel", "edt_skel"),
        "hog coseno su scheletro": cosine("hog_skel"),
    }, cache, val, labels, kinds, density_key="ink_skel")
    rows += run_block("C. Spessore e pressione da soli, e le tre varianti a confronto", {
        "solo spessore del tratto": scalar_gap("spessore"),
        "solo pressione (int. nel tratto)": scalar_gap("pressione"),
        "solo variabilita' della pressione": scalar_gap("pressione_sd"),
        "hog su grigio": cosine("hog_gray"),
        "hog su binaria": cosine("hog_bin"),
        "hog su scheletro": cosine("hog_skel"),
    }, cache, val, labels, kinds)

    RESULTS_DIR.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("esperimento", "comparatore"), k))
    write_csv(rows, RESULTS_DIR / "fase3-diagnosi-forma.csv", fieldnames=keys)


if __name__ == "__main__":
    main()
