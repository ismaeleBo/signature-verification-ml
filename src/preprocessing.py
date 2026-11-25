"""Preprocessing delle firme — Fase 1.

Obiettivo dichiarato: rendere due immagini confrontabili eliminando tutto
cio' che dipende dall'acquisizione invece che dalla mano che ha firmato.

CEDAR ha un problema documentato in results/inventario-cedar.md: le 1320
autentiche sono state digitalizzate a dicembre 2003 e le 1320 falsificate a
gennaio 2004, quindi la sessione di scansione e' correlata al 100% con
l'etichetta. Ogni operazione qui sotto e' calcolata **sulla singola
immagine**, mai su statistiche globali del dataset: e' questo che impedisce
a una differenza sistematica fra le due sessioni di sopravvivere al
preprocessing.

Catena:
  1. conversione in scala di grigi      -> uniforma grayscale / palette / RGBA
  2. soglia di Otsu per-immagine        -> elimina luminosita' e contrasto assoluti
  3. ritaglio al bounding box           -> elimina il margine di carta, variabile
  4. ridimensionamento con proporzioni  -> elimina la dimensione come indizio
  5. normalizzazione per-immagine       -> inchiostro alto, carta bassa, contrasto fisso

Uso come script:
    python -m src.preprocessing --raw data/raw/cedar/signatures --out data/processed
"""
from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, skeletonize

# Altezza x larghezza dell'immagine finale. Le firme sono piu' larghe che alte.
TARGET_H = 128
TARGET_W = 256

# Oggetti piu' piccoli di questo (in pixel) non contano per il bounding box:
# sono granelli di scanner, non tratto.
MIN_BLOB = 16

# Percentile che definisce "il cuore scuro del tratto" per la normalizzazione.
INK_PCT = 5.0


@dataclass
class Meta:
    """Cio' che il preprocessing osserva su una singola immagine."""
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
    """PNG grayscale, palette o RGBA -> array uint8 2D.

    `convert('L')` normalizza i tre tipi presenti in CEDAR. Il canale alpha
    delle 144 immagini RGBA vale 255 su tutti i pixel (verificato in Fase 0),
    quindi scartarlo non perde nulla.
    """
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def ink_mask(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Maschera booleana dell'inchiostro e soglia di Otsu usata.

    La soglia e' calcolata su QUESTA immagine. Una scansione piu' chiara o
    piu' scura produce una soglia diversa e la stessa maschera: e' il primo
    punto in cui l'artefatto di sessione viene annullato.
    """
    if gray.min() == gray.max():          # immagine piatta, nessun inchiostro
        return np.zeros_like(gray, dtype=bool), float(gray.min())
    thr = float(threshold_otsu(gray))
    return gray < thr, thr


def drop_edge_lines(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Toglie le linee di bordo lasciate dallo scanner.

    Una componente che tocca il bordo, e' spessa al massimo 5 px ed e' lunga
    almeno l'80% del lato dell'immagine e' una riga di scansione, non un
    tratto: nessuna penna produce un segmento rettilineo di quella forma.
    Il criterio e' volutamente stretto, per non mangiare svolazzi lunghi.

    Riguarda 10 immagini su 2640 in CEDAR, 8 delle quali falsificate: poche,
    ma correlate con l'etichetta, quindi vanno tolte.
    """
    from scipy import ndimage
    H, W = mask.shape
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask, 0
    out = mask.copy()
    removed = 0
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        ys, xs = sl
        h, w = ys.stop - ys.start, xs.stop - xs.start
        touches = ys.start <= 2 or xs.start <= 2 or ys.stop >= H - 2 or xs.stop >= W - 2
        if touches and ((h >= 0.8 * H and w <= 5) or (w >= 0.8 * W and h <= 5)):
            out[lab == i] = False
            removed += 1
    return (out, removed) if out.any() else (mask, 0)


def bbox_of(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(top, left, bottom, right) estremi inclusi, oppure None se vuota."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return int(rows[0]), int(cols[0]), int(rows[-1]), int(cols[-1])


def normalize_crop(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Ritaglio in scala di grigi -> float32 in [0, 1], inchiostro = 1.

    `paper` e `ink` sono stimati dentro questo ritaglio. Due scansioni della
    stessa firma con luminosita' diverse danno lo stesso risultato, che e'
    esattamente la proprieta' che serve.
    """
    if mask.any():
        paper = float(np.median(crop[~mask])) if (~mask).any() else 255.0
        ink = float(np.percentile(crop[mask], INK_PCT))
    else:
        paper, ink = 255.0, 0.0
    span = max(paper - ink, 1.0)          # evita divisione per zero
    out = (paper - crop.astype(np.float32)) / span
    return np.clip(out, 0.0, 1.0)


def fit_pad(img: np.ndarray, h: int = TARGET_H, w: int = TARGET_W) -> np.ndarray:
    """Ridimensiona conservando le proporzioni e centra su una tela h x w.

    Il padding vale 0, cioe' "carta" nella convenzione invertita. Conservare
    le proporzioni e' cio' che impedisce alla forma dell'immagine originale
    (1937 dimensioni distinte in CEDAR) di deformare la firma in modo diverso
    da immagine a immagine.
    """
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
    """Esegue la catena su un file. Ritorna (grigio normalizzato, binaria, info).

    Le due uscite servono a scopi diversi:
      - `gray` conserva la texture del tratto, utile per distinguere una
        falsificazione abile, con l'intensita' assoluta pero' rimossa;
      - `binary` butta via anche la texture ed e' immune per costruzione a
        qualunque differenza di intensita'. E' il controllo: se un modello
        va bene sulla grigia e male sulla binaria, la differenza misura
        quanto stava usando l'intensita';
      - `skeleton` butta via anche lo spessore del tratto. La densita' di
        inchiostro di una firma binaria e' lunghezza x spessore: sullo
        scheletro lo spessore vale 1 ovunque, quindi resta solo la geometria.
        E' il controllo sul canale "quanto inchiostro c'e'".
    """
    gray = to_gray(path)
    mask, thr = ink_mask(gray)
    ink_frac = float(mask.mean())
    warn = []

    if ink_frac > 0.5:
        warn.append("inchiostro>50%: polarita' sospetta")

    clean = remove_small_objects(mask, min_size=MIN_BLOB) if mask.any() else mask
    if not clean.any():
        clean = mask                      # non buttare tutto se il tratto e' sottile
        if mask.any():
            warn.append("tutti i blob sotto MIN_BLOB")

    clean, n_lines = drop_edge_lines(clean)
    if n_lines:
        warn.append(f"{n_lines} linea/e di bordo rimossa/e")

    box = bbox_of(clean)
    if box is None:
        warn.append("nessun inchiostro rilevato")
        return (np.zeros((TARGET_H, TARGET_W), np.float32),
                np.zeros((TARGET_H, TARGET_W), np.float32),
                np.zeros((TARGET_H, TARGET_W), np.float32),
                {"otsu": thr, "ink_frac": ink_frac, "crop_w": 0, "crop_h": 0,
                 "n_blobs_kept": 0, "n_edge_lines": 0, "warning": "; ".join(warn)})

    t, l, b, r = box
    g_crop = gray[t:b + 1, l:r + 1]
    m_crop = clean[t:b + 1, l:r + 1]

    from scipy import ndimage
    n_blobs = int(ndimage.label(m_crop)[1])

    gray_out = fit_pad(normalize_crop(g_crop, m_crop))
    bin_out = fit_pad(m_crop.astype(np.float32))
    # scheletro: lo spessore del tratto diventa 1 px ovunque, resta solo la
    # geometria. Serve a separare la forma dallo spessore, che varia di circa
    # quattro volte fra le immagini (mediana 2,08 px) ed e' in parte un effetto
    # della penna e della pressione piu' che della mano.
    skel_out = skeletonize(fit_pad(m_crop.astype(np.float32)) > 0.5).astype(np.float32)

    return gray_out, bin_out, skel_out, {
        "otsu": thr, "ink_frac": ink_frac,
        "crop_w": int(r - l + 1), "crop_h": int(b - t + 1),
        "n_blobs_kept": n_blobs, "n_edge_lines": n_lines,
        "warning": "; ".join(warn),
    }


_NAME = re.compile(r"(?:original|forgeries)_(\d+)_(\d+)\.png$", re.I)


def discover(raw_root: Path) -> list[tuple[Path, int, str]]:
    """Trova le immagini e ne ricava firmatario ed etichetta dal nome file.

    Filtra per estensione: l'archivio CEDAR contiene anche Readme.txt e due
    Thumbs.db, che non vanno caricati come immagini.
    """
    items = []
    for folder, label in (("full_org", "genuine"), ("full_forg", "forged")):
        d = raw_root / folder
        if not d.is_dir():
            raise FileNotFoundError(f"cartella attesa non trovata: {d}")
        for p in sorted(d.glob("*.png")):
            m = _NAME.search(p.name)
            if not m:
                raise ValueError(f"nome file non riconosciuto: {p.name}")
            items.append((p, int(m.group(1)), label))
    return items


def run(raw_root: Path, out_dir: Path) -> None:
    items = discover(raw_root)
    n = len(items)
    print(f"immagini trovate: {n}")

    gray_all = np.zeros((n, TARGET_H, TARGET_W), dtype=np.uint8)
    bin_all = np.zeros((n, TARGET_H, TARGET_W), dtype=np.uint8)
    skel_all = np.zeros((n, TARGET_H, TARGET_W), dtype=np.uint8)
    metas: list[Meta] = []

    for i, (p, signer, label) in enumerate(items):
        g, bw, sk, info = preprocess(p)
        gray_all[i] = np.round(g * 255).astype(np.uint8)
        bin_all[i] = (bw > 0.5).astype(np.uint8) * 255
        skel_all[i] = (sk > 0.5).astype(np.uint8) * 255
        with Image.open(p) as im:
            ow, oh = im.size
        metas.append(Meta(index=i, path=str(p.relative_to(raw_root)), signer=signer,
                          label=label, orig_w=ow, orig_h=oh, **info))
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{n}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "images_gray.npy", gray_all)
    np.save(out_dir / "images_bin.npy", bin_all)
    np.save(out_dir / "images_skel.npy", skel_all)
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(metas[0]).keys()))
        w.writeheader()
        for m in metas:
            w.writerow(asdict(m))

    warned = [m for m in metas if m.warning]
    print(f"\nscritti in {out_dir}:")
    print(f"  images_gray.npy  {gray_all.shape} uint8")
    print(f"  images_bin.npy   {bin_all.shape} uint8")
    print(f"  images_skel.npy  {skel_all.shape} uint8")
    print(f"  manifest.csv     {len(metas)} righe")
    print(f"\nimmagini con avvisi: {len(warned)}")
    for m in warned[:10]:
        print(f"  {m.path}: {m.warning}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocessing delle firme (Fase 1)")
    ap.add_argument("--raw", type=Path, default=Path("data/raw/cedar/signatures"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    a = ap.parse_args()
    run(a.raw, a.out)


if __name__ == "__main__":
    main()
