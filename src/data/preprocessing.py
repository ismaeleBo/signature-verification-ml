"""Per-image preprocessing: grayscale, Otsu threshold, cleaning, crop, resize.

Every step uses only the image itself, never dataset statistics.
"""
from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, skeletonize

TARGET_H = 128
TARGET_W = 256
MIN_BLOB = 16          # pixels; smaller objects are scanning specks
INK_PERCENTILE = 5.0   # dark core of the stroke, used to normalize intensity

_FILE_NAME = re.compile(r"(?:original|forgeries)_(\d+)_(\d+)\.png$", re.I)


@dataclass
class ImageRecord:
    """One manifest row."""
    index: int
    path: str
    signer: int
    label: str          # "genuine" | "forged"
    orig_w: int
    orig_h: int
    otsu: float
    ink_frac: float     # share of pixels below the threshold, before cropping
    crop_w: int
    crop_h: int
    n_blobs_kept: int
    n_edge_lines: int
    warning: str


def to_gray(path: Path) -> np.ndarray:
    """Grayscale, palette or RGBA PNG -> 2D uint8 (CEDAR's alpha is always 255)."""
    with Image.open(path) as opened:
        return np.asarray(opened.convert("L"), dtype=np.uint8)


def ink_mask(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Ink mask from this image's Otsu threshold."""
    if gray.min() == gray.max():
        return np.zeros_like(gray, dtype=bool), float(gray.min())
    threshold = float(threshold_otsu(gray))
    return gray < threshold, threshold


def drop_edge_lines(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove scanner lines: components on the border, <= 5 px thick, >= 80% of the side long."""
    height, width = mask.shape
    labels, n_components = ndimage.label(mask)
    if n_components == 0:
        return mask, 0
    out = mask.copy()
    removed = 0
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        extent_y, extent_x = rows.stop - rows.start, cols.stop - cols.start
        touches = (rows.start <= 2 or cols.start <= 2
                   or rows.stop >= height - 2 or cols.stop >= width - 2)
        if touches and ((extent_y >= 0.8 * height and extent_x <= 5)
                        or (extent_x >= 0.8 * width and extent_y <= 5)):
            out[labels == i] = False
            removed += 1
    return (out, removed) if out.any() else (mask, 0)


def bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(top, left, bottom, right), inclusive; None for an empty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return int(rows[0]), int(cols[0]), int(rows[-1]), int(cols[-1])


def normalize_crop(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Gray crop -> float32 in [0, 1] with ink = 1; paper and ink levels estimated on the crop."""
    if mask.any():
        paper = float(np.median(crop[~mask])) if (~mask).any() else 255.0
        ink = float(np.percentile(crop[mask], INK_PERCENTILE))
    else:
        paper, ink = 255.0, 0.0
    span = max(paper - ink, 1.0)
    out = (paper - crop.astype(np.float32)) / span
    return np.clip(out, 0.0, 1.0)


def fit_pad(image: np.ndarray, height: int = TARGET_H, width: int = TARGET_W) -> np.ndarray:
    """Resize keeping the aspect ratio and center on a height x width canvas with background 0."""
    image_height, image_width = image.shape
    scale = min(height / image_height, width / image_width)
    new_height = max(1, int(round(image_height * scale)))
    new_width = max(1, int(round(image_width * scale)))
    small = np.asarray(
        Image.fromarray((image * 255).astype(np.uint8)).resize((new_width, new_height), Image.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    canvas = np.zeros((height, width), dtype=np.float32)
    top, left = (height - new_height) // 2, (width - new_width) // 2
    canvas[top:top + new_height, left:left + new_width] = small
    return canvas


def preprocess(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """One file -> (normalized gray, binary mask, skeleton, manifest measures)."""
    gray = to_gray(path)
    mask, threshold = ink_mask(gray)
    ink_frac = float(mask.mean())
    warnings = []

    if ink_frac > 0.5:
        warnings.append("ink>50%: suspicious polarity")

    clean = remove_small_objects(mask, min_size=MIN_BLOB) if mask.any() else mask
    if not clean.any():
        clean = mask                      # thin stroke: keep it rather than lose everything
        if mask.any():
            warnings.append("all blobs below MIN_BLOB")

    clean, n_lines = drop_edge_lines(clean)
    if n_lines:
        warnings.append(f"{n_lines} edge line(s) removed")

    box = bounding_box(clean)
    if box is None:
        warnings.append("no ink found")
        empty = np.zeros((TARGET_H, TARGET_W), np.float32)
        return (empty, empty.copy(), empty.copy(),
                {"otsu": threshold, "ink_frac": ink_frac, "crop_w": 0, "crop_h": 0,
                 "n_blobs_kept": 0, "n_edge_lines": 0, "warning": "; ".join(warnings)})

    top, left, bottom, right = box
    gray_crop = gray[top:bottom + 1, left:right + 1]
    mask_crop = clean[top:bottom + 1, left:right + 1]
    n_blobs = int(ndimage.label(mask_crop)[1])

    gray_out = fit_pad(normalize_crop(gray_crop, mask_crop))
    binary_out = fit_pad(mask_crop.astype(np.float32))
    skeleton_out = skeletonize(fit_pad(mask_crop.astype(np.float32)) > 0.5).astype(np.float32)

    return gray_out, binary_out, skeleton_out, {
        "otsu": threshold, "ink_frac": ink_frac,
        "crop_w": int(right - left + 1), "crop_h": int(bottom - top + 1),
        "n_blobs_kept": n_blobs, "n_edge_lines": n_lines,
        "warning": "; ".join(warnings),
    }


def discover(raw_root: Path) -> list[tuple[Path, int, str]]:
    """(path, signer, label) from the file names; non-PNG files are ignored."""
    items = []
    for folder, label in (("full_org", "genuine"), ("full_forg", "forged")):
        directory = raw_root / folder
        if not directory.is_dir():
            raise FileNotFoundError(f"expected folder not found: {directory}")
        for path in sorted(directory.glob("*.png")):
            match = _FILE_NAME.search(path.name)
            if not match:
                raise ValueError(f"unrecognized file name: {path.name}")
            items.append((path, int(match.group(1)), label))
    return items


def run(raw_root: Path, out_dir: Path) -> None:
    """Write images_{gray,bin,skel}.npy and manifest.csv to `out_dir`."""
    items = discover(raw_root)
    n_images = len(items)
    print(f"images found: {n_images}")

    gray_all = np.zeros((n_images, TARGET_H, TARGET_W), dtype=np.uint8)
    binary_all = np.zeros((n_images, TARGET_H, TARGET_W), dtype=np.uint8)
    skeleton_all = np.zeros((n_images, TARGET_H, TARGET_W), dtype=np.uint8)
    records: list[ImageRecord] = []

    for i, (path, signer, label) in enumerate(items):
        gray, binary, skeleton, info = preprocess(path)
        gray_all[i] = np.round(gray * 255).astype(np.uint8)
        binary_all[i] = (binary > 0.5).astype(np.uint8) * 255
        skeleton_all[i] = (skeleton > 0.5).astype(np.uint8) * 255
        with Image.open(path) as opened:
            width, height = opened.size
        records.append(ImageRecord(index=i, path=str(path.relative_to(raw_root)), signer=signer,
                                   label=label, orig_w=width, orig_h=height, **info))
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{n_images}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "images_gray.npy", gray_all)
    np.save(out_dir / "images_bin.npy", binary_all)
    np.save(out_dir / "images_skel.npy", skeleton_all)
    with open(out_dir / "manifest.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))

    warned = [r for r in records if r.warning]
    print(f"\nwrote to {out_dir}: images_gray.npy, images_bin.npy, images_skel.npy "
          f"{gray_all.shape} uint8, manifest.csv {len(records)} rows")
    print(f"images with warnings: {len(warned)}")
    for r in warned[:10]:
        print(f"  {r.path}: {r.warning}")
