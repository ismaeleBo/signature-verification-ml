"""Figure della Fase 1, per il controllo visivo e per la relazione.

1. prima/dopo        griglia di firme originali e preprocessate
2. istogrammi        distribuzione delle intensita' per classe, prima e dopo
3. dimensioni        variabilita' delle dimensioni originali

Uso:
    python -m src.figures
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

RAW = Path("data/raw/cedar/signatures")
PROC = Path("data/processed")
MEDIA = Path("media")

PAIRS = 6   # quante coppie firmatario (autentica, falsificata) mostrare


def manifest() -> list[dict]:
    with open(PROC / "manifest.csv") as fh:
        return list(csv.DictReader(fh))


def fig_before_after(rows: list[dict], gray: np.ndarray) -> None:
    """Controllo visivo: la binarizzazione non deve mangiare il tratto."""
    sel = []
    for signer in (1, 7, 23, 29, 41, 55):       # 29 e' uno dei tre RGBA
        for label in ("genuine", "forged"):
            r = next(x for x in rows if int(x["signer"]) == signer and x["label"] == label)
            sel.append(r)

    n = len(sel)
    fig, axes = plt.subplots(2, n, figsize=(2.0 * n, 4.6))
    for j, r in enumerate(sel):
        orig = np.asarray(Image.open(RAW / r["path"]).convert("L"), dtype=np.uint8)
        axes[0, j].imshow(orig, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(f"f.{r['signer']} {'aut' if r['label']=='genuine' else 'fals'}\n"
                             f"{r['orig_w']}x{r['orig_h']}", fontsize=8)
        axes[1, j].imshow(gray[int(r["index"])], cmap="gray_r", vmin=0, vmax=255)
        for i in (0, 1):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    axes[0, 0].set_ylabel("originale", fontsize=9)
    axes[1, 0].set_ylabel("preprocessata\n128x256", fontsize=9)
    fig.suptitle("Preprocessing: originali (sopra) e uscita normalizzata (sotto)", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / "preprocessing-prima-dopo.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("scritto media/preprocessing-prima-dopo.png")


def fig_histograms(rows: list[dict], gray: np.ndarray) -> None:
    """Il grafico che mostra l'artefatto e la sua rimozione.

    A sinistra le intensita' delle immagini originali per classe: se le due
    sessioni di scansione differiscono, le due curve sono separate.
    A destra le stesse immagini dopo il preprocessing: le curve dovrebbero
    sovrapporsi, perche' la normalizzazione e' per-immagine.
    """
    idx_g = [int(r["index"]) for r in rows if r["label"] == "genuine"]
    idx_f = [int(r["index"]) for r in rows if r["label"] == "forged"]
    rng = np.random.default_rng(0)
    sub_g = rng.choice(idx_g, 250, replace=False)
    sub_f = rng.choice(idx_f, 250, replace=False)
    by_i = {int(r["index"]): r for r in rows}

    def raw_levels(idxs):
        out = []
        for i in idxs:
            a = np.asarray(Image.open(RAW / by_i[i]["path"]).convert("L"), dtype=np.uint8)
            out.append(a.ravel())
        return np.concatenate(out)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.arange(0, 257, 4)

    for idxs, label, color in ((sub_g, "autentiche (dic 2003)", "#1f77b4"),
                               (sub_f, "falsificate (gen 2004)", "#d62728")):
        axes[0].hist(raw_levels(idxs), bins=bins, density=True, histtype="step",
                     linewidth=1.8, label=label, color=color)
        axes[1].hist(gray[idxs].ravel(), bins=bins, density=True, histtype="step",
                     linewidth=1.8, label=label, color=color)

    axes[0].set_title("Originali: intensita' assoluta")
    axes[1].set_title("Dopo il preprocessing: normalizzata per-immagine")
    for ax in axes:
        ax.set_xlabel("valore del pixel"); ax.set_ylabel("densita'")
        ax.set_yscale("log"); ax.legend(fontsize=9)
    fig.suptitle("Artefatto di acquisizione: le due classi vengono da sessioni di scansione diverse",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / "artefatto-istogrammi.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("scritto media/artefatto-istogrammi.png")


def fig_sizes(rows: list[dict]) -> None:
    w = np.array([int(r["orig_w"]) for r in rows])
    h = np.array([int(r["orig_h"]) for r in rows])
    lab = np.array([r["label"] for r in rows])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for l, c, n in (("genuine", "#1f77b4", "autentiche"), ("forged", "#d62728", "falsificate")):
        m = lab == l
        ax.scatter(w[m], h[m], s=6, alpha=0.35, c=c, label=n)
    ax.set_xlabel("larghezza originale (px)"); ax.set_ylabel("altezza originale (px)")
    ax.set_title(f"Dimensioni originali: {len(set(zip(w, h)))} formati distinti su {len(rows)} immagini")
    ax.legend()
    fig.tight_layout()
    fig.savefig(MEDIA / "dimensioni-originali.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("scritto media/dimensioni-originali.png")


def main() -> None:
    MEDIA.mkdir(exist_ok=True)
    rows = manifest()
    gray = np.load(PROC / "images_gray.npy")
    fig_before_after(rows, gray)
    fig_histograms(rows, gray)
    fig_sizes(rows)


if __name__ == "__main__":
    main()
