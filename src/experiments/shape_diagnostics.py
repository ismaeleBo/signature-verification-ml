"""Validation diagnostics of shape comparators, skeleton, stroke width and pressure.

A: shape comparators on the full image. B: the same measures on the skeleton,
where the stroke is 1 px wide everywhere. C: stroke width and pressure alone,
and HOG on gray, binary and skeleton images. Max aggregation.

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
COLUMNS = ["comparator", "experiment", "AUC_combined", "AUC_skilled", "AUC_clean", "EER_combined",
           "EER_skilled", "EER_density_matched", "EER_clean", "density_shift"]


def precompute(indices: list[int]) -> dict:
    """Masks, skeletons, distance maps, HOG and scalar measures of the given images."""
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
            "stroke_width": float(mask.sum()) / max(float(skel.sum()), 1.0),
            "pressure": float(ink_pixels.mean()),        # how dark the stroke is
            "pressure_sd": float(ink_pixels.std()),
            "hog_gray": hog(intensity, **HOG_PARAMS),
            "hog_bin": hog(mask.astype(np.float32), **HOG_PARAMS),
            "hog_skel": hog(skel.astype(np.float32), **HOG_PARAMS),
        }
    return cache


def cosine(key: str):
    def score(cache, left, right):
        left_vector, right_vector = cache[left][key], cache[right][key]
        norm = np.linalg.norm(left_vector) * np.linalg.norm(right_vector)
        return float(left_vector @ right_vector / norm) if norm else 0.0
    return score


def scalar_gap(key: str):
    """Negated absolute difference of a scalar measure."""
    return lambda cache, left, right: -float(abs(cache[left][key] - cache[right][key]))


def iou(cache, left, right, aligned: bool = False):
    left_mask, right_mask = cache[left]["mask"], cache[right]["mask"]
    if aligned:
        dy = int(round(cache[left]["centroid"][0] - cache[right]["centroid"][0]))
        dx = int(round(cache[left]["centroid"][1] - cache[right]["centroid"][1]))
        right_mask = ndimage.shift(right_mask.astype(np.uint8), (dy, dx), order=0, cval=0) > 0
    union = np.logical_or(left_mask, right_mask).sum()
    return float(np.logical_and(left_mask, right_mask).sum() / union) if union else 0.0


def chamfer(cache, left, right, key: str = "mask", edt: str = "edt"):
    """Negated symmetric chamfer distance: a shift of a few pixels costs little."""
    left_mask, right_mask = cache[left][key], cache[right][key]
    if not left_mask.any() or not right_mask.any():
        return -1e3
    return -float((cache[right][edt][left_mask].mean() + cache[left][edt][right_mask].mean()) / 2.0)


def run_block(title: str, scorers: dict, cache: dict, val, labels, kinds,
              density_key: str = "ink", density_column: bool = True) -> list[dict]:
    masks = condition_masks(kinds)
    gap = np.array([np.mean([abs(cache[d.query][density_key] - cache[r][density_key])
                             for r in d.references]) for d in val])
    matched = gap <= np.quantile(gap, 1 / 3)

    print(f"\n{title}")
    rows = []
    for name, scorer in scorers.items():
        scores = score_decisions(val, lambda left, right, scorer=scorer: scorer(cache, left, right), "max")
        row = {"experiment": title, "comparator": name}
        for condition, mask in masks.items():
            row[f"EER_{condition}"] = round(eer(scores[mask], labels[mask])[0], 4)
            row[f"AUC_{condition}"] = round(auc_roc(scores[mask], labels[mask]), 4)
        matched_eer = eer(scores[matched], labels[matched])[0]
        row["EER_density_matched"] = round(matched_eer, 4)
        row["density_shift"] = round(matched_eer - row["EER_combined"], 4)
        rows.append(row)
        line = (f"{name:34s} comb {row['EER_combined']:.3f}  clean "
                f"{row['EER_clean']:.3f}  skilled "
                f"{row['EER_skilled']:.3f}  AUC clean "
                f"{row['AUC_clean']:.3f}")
        if density_column:
            line += f"  dens.matched {row['EER_density_matched']:.3f}"
        print(line)
    return rows


def main() -> None:
    split = load_split()
    val = eval_decisions(split, "val", seed=42)
    labels, kinds = labels_of(val), kinds_of(val)
    indices = sorted({d.query for d in val} | {r for d in val for r in d.references})
    print(f"validation: {len(val)} decisions, {len(indices)} images")
    cache = precompute(indices)

    thickness = np.array([cache[i]["stroke_width"] for i in indices])
    pressure = np.array([cache[i]["pressure"] for i in indices])
    print(f"stroke thickness: median {np.median(thickness):.2f} px, "
          f"range {thickness.min():.2f}-{thickness.max():.2f}")
    print(f"pressure (intensity inside the stroke): median {np.median(pressure):.3f}, "
          f"range {pressure.min():.3f}-{pressure.max():.3f}")

    rows = run_block("A. Shape comparators on the full image", {
        "ink (no shape)": scalar_gap("ink"),
        "iou": lambda cache, left, right: iou(cache, left, right, aligned=False),
        "iou with aligned centroids": lambda cache, left, right: iou(cache, left, right, aligned=True),
        "chamfer": chamfer,
        "hog cosine": cosine("hog_bin"),
    }, cache, val, labels, kinds)
    rows += run_block("B. The same measures on the skeleton (stroke width = 1 px everywhere)", {
        "ink on skeleton": scalar_gap("ink_skel"),
        "chamfer on skeleton": lambda cache, left, right: chamfer(cache, left, right, "skel", "edt_skel"),
        "hog cosine on skeleton": cosine("hog_skel"),
    }, cache, val, labels, kinds, density_key="ink_skel")
    rows += run_block("C. Stroke width and pressure alone, and the three HOG variants", {
        "stroke width only": scalar_gap("stroke_width"),
        "pressure only (intensity inside the stroke)": scalar_gap("pressure"),
        "pressure variability only": scalar_gap("pressure_sd"),
        "hog on gray": cosine("hog_gray"),
        "hog on binary": cosine("hog_bin"),
        "hog on skeleton": cosine("hog_skel"),
    }, cache, val, labels, kinds)

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(rows, RESULTS_DIR / "phase3-shape-diagnostics.csv", fieldnames=COLUMNS)


if __name__ == "__main__":
    main()
