"""Preprocessing per-immagine: grigio, soglia di Otsu, pulizia, ritaglio, ridimensionamento.

Ogni operazione usa solo la singola immagine, mai statistiche del dataset.
Le motivazioni sono in docs/architettura-del-codice.md.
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
MIN_BLOB = 16          # pixel: oggetti piu' piccoli sono granelli di scansione
INK_PERCENTILE = 5.0   # "cuore scuro" del tratto per la normalizzazione

# I testi di `warning` finiscono nel manifest: restano invariati per compatibilita'.
_FILE_NAME = re.compile(r"(?:original|forgeries)_(\d+)_(\d+)\.png$", re.I)


@dataclass
class ImageRecord:
    """Una riga del manifest."""
    index: int
    path: str
    signer: int
    label: str          # "genuine" | "forged"
    orig_w: int
    orig_h: int
    otsu: float
    ink_frac: float     # frazione di pixel sotto la soglia, prima del ritaglio
    crop_w: int
    crop_h: int
    n_blobs_kept: int
    n_edge_lines: int
    warning: str


def to_gray(path: Path) -> np.ndarray:
    """PNG in scala di grigi, palette o RGBA -> uint8 2D (l'alpha di CEDAR e' sempre 255)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def ink_mask(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Maschera dell'inchiostro con la soglia di Otsu di questa immagine."""
    if gray.min() == gray.max():
        return np.zeros_like(gray, dtype=bool), float(gray.min())
    threshold = float(threshold_otsu(gray))
    return gray < threshold, threshold


def drop_edge_lines(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Toglie le righe di scansione: componenti sul bordo, spesse <= 5 px, lunghe >= 80% del lato."""
    height, width = mask.shape
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask, 0
    out = mask.copy()
    removed = 0
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        h, w = rows.stop - rows.start, cols.stop - cols.start
        touches = (rows.start <= 2 or cols.start <= 2
                   or rows.stop >= height - 2 or cols.stop >= width - 2)
        if touches and ((h >= 0.8 * height and w <= 5) or (w >= 0.8 * width and h <= 5)):
            out[labels == i] = False
            removed += 1
    return (out, removed) if out.any() else (mask, 0)


def bounding_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(top, left, bottom, right), estremi inclusi; None se la maschera e' vuota."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return int(rows[0]), int(cols[0]), int(rows[-1]), int(cols[-1])


def normalize_crop(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Ritaglio grigio -> float32 in [0, 1] con inchiostro = 1; carta e inchiostro stimati sul ritaglio."""
    if mask.any():
        paper = float(np.median(crop[~mask])) if (~mask).any() else 255.0
        ink = float(np.percentile(crop[mask], INK_PERCENTILE))
    else:
        paper, ink = 255.0, 0.0
    span = max(paper - ink, 1.0)
    out = (paper - crop.astype(np.float32)) / span
    return np.clip(out, 0.0, 1.0)


def fit_pad(img: np.ndarray, h: int = TARGET_H, w: int = TARGET_W) -> np.ndarray:
    """Ridimensiona conservando le proporzioni e centra su una tela h x w con fondo 0."""
    ih, iw = img.shape
    scale = min(h / ih, w / iw)
    nh, nw = max(1, int(round(ih * scale))), max(1, int(round(iw * scale)))
    small = np.asarray(
        Image.fromarray((img * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    canvas = np.zeros((h, w), dtype=np.float32)
    top, left = (h - nh) // 2, (w - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    return canvas


def preprocess(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Un file -> (grigio normalizzato, maschera binaria, scheletro, misure per il manifest)."""
    gray = to_gray(path)
    mask, threshold = ink_mask(gray)
    ink_frac = float(mask.mean())
    warnings = []

    if ink_frac > 0.5:
        warnings.append("inchiostro>50%: polarita' sospetta")

    clean = remove_small_objects(mask, min_size=MIN_BLOB) if mask.any() else mask
    if not clean.any():
        clean = mask                      # tratto sottile: meglio non buttare tutto
        if mask.any():
            warnings.append("tutti i blob sotto MIN_BLOB")

    clean, n_lines = drop_edge_lines(clean)
    if n_lines:
        warnings.append(f"{n_lines} linea/e di bordo rimossa/e")

    box = bounding_box(clean)
    if box is None:
        warnings.append("nessun inchiostro rilevato")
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
    """(percorso, firmatario, etichetta) dai nomi dei file; ignora file che non sono PNG."""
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
    """Scrive images_{gray,bin,skel}.npy e manifest.csv in `out_dir`."""
    items = discover(raw_root)
    n = len(items)
    print(f"images found: {n}")

    gray_all = np.zeros((n, TARGET_H, TARGET_W), dtype=np.uint8)
    binary_all = np.zeros((n, TARGET_H, TARGET_W), dtype=np.uint8)
    skeleton_all = np.zeros((n, TARGET_H, TARGET_W), dtype=np.uint8)
    records: list[ImageRecord] = []

    for i, (path, signer, label) in enumerate(items):
        gray, binary, skeleton, info = preprocess(path)
        gray_all[i] = np.round(gray * 255).astype(np.uint8)
        binary_all[i] = (binary > 0.5).astype(np.uint8) * 255
        skeleton_all[i] = (skeleton > 0.5).astype(np.uint8) * 255
        with Image.open(path) as im:
            width, height = im.size
        records.append(ImageRecord(index=i, path=str(path.relative_to(raw_root)), signer=signer,
                                   label=label, orig_w=width, orig_h=height, **info))
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{n}")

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
