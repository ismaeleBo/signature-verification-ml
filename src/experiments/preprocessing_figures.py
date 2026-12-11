"""Preprocessing figures: before and after, intensity histograms per class, original sizes.

Figure text is in Italian, like the report.

    python -m src.experiments.preprocessing_figures
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import MEDIA_DIR as MEDIA, PROCESSED_DIR as PROC, RAW_DIR as RAW  # noqa: E402
from src.data.manifest import load_manifest  # noqa: E402


def figure_before_after(rows: list[dict], gray: np.ndarray) -> None:
    """Six signers, genuine and forged: original on top, preprocessed below."""
    selected = []
    for signer in (1, 7, 23, 29, 41, 55):       # 29 is one of the signers with RGBA PNGs
        for label in ("genuine", "forged"):
            selected.append(next(row for row in rows
                                 if int(row["signer"]) == signer and row["label"] == label))

    n_columns = len(selected)
    fig, axes = plt.subplots(2, n_columns, figsize=(2.0 * n_columns, 4.6))
    for j, r in enumerate(selected):
        original = np.asarray(Image.open(RAW / r["path"]).convert("L"), dtype=np.uint8)
        axes[0, j].imshow(original, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(f"f.{r['signer']} {'aut' if r['label']=='genuine' else 'fals'}\n"
                             f"{r['orig_w']}x{r['orig_h']}", fontsize=8)
        axes[1, j].imshow(gray[int(r["index"])], cmap="gray_r", vmin=0, vmax=255)
        for i in (0, 1):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    axes[0, 0].set_ylabel("originale", fontsize=9)
    axes[1, 0].set_ylabel("preprocessata\n128x256", fontsize=9)
    fig.suptitle("Preprocessing: originali (sopra) e uscita normalizzata (sotto)", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / "preprocessing-before-after.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote media/preprocessing-before-after.png")


def figure_histograms(rows: list[dict], gray: np.ndarray) -> None:
    """Intensity histograms per class on 250 + 250 images: original and preprocessed."""
    genuine_indices = [int(r["index"]) for r in rows if r["label"] == "genuine"]
    forged_indices = [int(r["index"]) for r in rows if r["label"] == "forged"]
    rng = np.random.default_rng(0)
    genuine_sample = rng.choice(genuine_indices, 250, replace=False)
    forged_sample = rng.choice(forged_indices, 250, replace=False)
    row_by_index = {int(r["index"]): r for r in rows}

    def raw_levels(indices):
        out = []
        for i in indices:
            image = np.asarray(Image.open(RAW / row_by_index[i]["path"]).convert("L"), dtype=np.uint8)
            out.append(image.ravel())
        return np.concatenate(out)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.arange(0, 257, 4)

    for indices, label, color in ((genuine_sample, "autentiche (dic 2003)", "#1f77b4"),
                                  (forged_sample, "falsificate (gen 2004)", "#d62728")):
        axes[0].hist(raw_levels(indices), bins=bins, density=True, histtype="step",
                     linewidth=1.8, label=label, color=color)
        axes[1].hist(gray[indices].ravel(), bins=bins, density=True, histtype="step",
                     linewidth=1.8, label=label, color=color)

    axes[0].set_title("Originali: intensita' assoluta")
    axes[1].set_title("Dopo il preprocessing: normalizzata per-immagine")
    for ax in axes:
        ax.set_xlabel("valore del pixel"); ax.set_ylabel("densita'")
        ax.set_yscale("log"); ax.legend(fontsize=9)
    fig.suptitle("Artefatto di acquisizione: le due classi vengono da sessioni di scansione diverse",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / "artifact-histograms.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote media/artifact-histograms.png")


def figure_sizes(rows: list[dict]) -> None:
    widths = np.array([int(r["orig_w"]) for r in rows])
    heights = np.array([int(r["orig_h"]) for r in rows])
    labels = np.array([r["label"] for r in rows])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, color, legend in (("genuine", "#1f77b4", "autentiche"), ("forged", "#d62728", "falsificate")):
        mask = labels == label
        ax.scatter(widths[mask], heights[mask], s=6, alpha=0.35, c=color, label=legend)
    ax.set_xlabel("larghezza originale (px)"); ax.set_ylabel("altezza originale (px)")
    n_sizes = len(set(zip(widths, heights)))
    ax.set_title(f"Dimensioni originali: {n_sizes} formati distinti su {len(rows)} immagini")
    ax.legend()
    fig.tight_layout()
    fig.savefig(MEDIA / "original-sizes.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote media/original-sizes.png")


def main() -> None:
    MEDIA.mkdir(exist_ok=True)
    rows = load_manifest()
    gray = np.load(PROC / "images_gray.npy")
    figure_before_after(rows, gray)
    figure_histograms(rows, gray)
    figure_sizes(rows)


if __name__ == "__main__":
    main()
