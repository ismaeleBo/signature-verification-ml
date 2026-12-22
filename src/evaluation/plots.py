"""Figures for the report. Figure text is in Italian, like the report."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import MEDIA_DIR, RESULTS_DIR
from src.evaluation.metrics import eer, sweep
from src.features.pair_features import block_of
from src.tables import read_csv


def _pyplot():
    """Headless backend, chosen only when drawing: importing this module leaves the backend alone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_far_frr(scores, labels, threshold, title: str, path: Path) -> None:
    plt = _pyplot()
    curve = sweep(scores, labels)
    error, error_threshold = eer(scores, labels)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(curve["threshold"], curve["far"], label="FAR — falsificazioni accettate")
    ax.plot(curve["threshold"], curve["frr"], label="FRR — autentiche rifiutate")
    ax.axvline(threshold, ls="--", c="gray", lw=1, label=f"soglia scelta su val = {threshold:.3f}")
    ax.plot([error_threshold], [error], "o", c="crimson", label=f"EER = {error:.3f}")
    ax.set_xlabel("soglia")
    ax.set_ylabel("tasso di errore")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_importance(permutation: dict[str, list[dict]], forest, names, path: Path) -> None:
    """Left: AUC drop per permuted group. Right: the 15 columns the forest uses most."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    groups = [r["group"] for r in next(iter(permutation.values()))]
    width = 0.8 / len(permutation)
    for k, (model_name, rows) in enumerate(permutation.items()):
        ax.barh(np.arange(len(groups)) + k * width, [r["AUC_drop"] for r in rows], width,
                xerr=[r["AUC_drop_sd"] for r in rows], label=model_name)
    ax.set_yticks(np.arange(len(groups)) + width * (len(permutation) - 1) / 2)
    ax.set_yticklabels(groups)
    ax.set_xlabel("calo di AUC su validation permutando il gruppo")
    ax.set_title("Importanza per gruppo di feature")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3, axis="x")

    ax = axes[1]
    importance = forest.feature_importances_
    top = np.argsort(importance)[::-1][:15][::-1]
    ax.barh(range(len(top)), importance[top],
            color=["tab:orange" if block_of(names[i]) == "thickness_pressure" else "tab:blue"
                   for i in top])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([names[i] for i in top], fontsize=8)
    ax.set_xlabel("importanza (riduzione di impurita')")
    ax.set_title("Random Forest: 15 feature piu' usate\n(blu forma, arancio spessore/pressione)")
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _curve(axis, rows: list[dict], key: str, label: str, offset: int = 0) -> None:
    # a run of one epoch is one point: without a marker its line would not show,
    # and the automatic ticks would be fractions of an epoch
    epochs = [r["epoch"] + offset for r in rows]
    axis.plot(epochs, [r[key] for r in rows], label=label, marker="o" if len(rows) == 1 else None)
    if len(rows) == 1:
        axis.set_xticks(epochs)


def plot_training_curves(rows: list[dict], chosen_epoch: int, path: Path) -> None:
    """Loss per epoch: epoch selection on the left, final training on the right."""
    plt = _pyplot()
    selection = [r for r in rows if r["run"] == "A selection"]
    final = [r for r in rows if r["run"] == "B final"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    _curve(ax[0], selection, "loss_training", "training (26 firmatari)")
    _curve(ax[0], selection, "loss_selection", "selezione (7 firmatari di training)")
    ax[0].axvline(chosen_epoch, ls="--", c="grey", lw=1)
    ax[0].set_title(f"A. scelta dell'epoca: {chosen_epoch}")
    _curve(ax[1], final, "loss_training", "training (33 firmatari)")
    _curve(ax[1], final, "loss_validation", "validation (solo curva)")
    ax[1].set_title("B. addestramento finale")
    for axis in ax:
        axis.set_xlabel("epoca")
        axis.set_ylabel("BCE per coppia")
        axis.legend()
        axis.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def plot_two_stage_curves(rows: list[dict], head_epochs: int, finetune_epochs: int, path: Path) -> None:
    """Loss per epoch of the two-stage ResNet; the fine-tuning starts after the chosen head epochs."""
    from matplotlib.ticker import MaxNLocator
    plt = _pyplot()
    runs = {label: [r for r in rows if r["run"] == label]
            for label in ("A1 selection, head", "A2 selection, fine-tuning", "B1 final, head",
                          "B2 final, fine-tuning")}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for axis, (head, finetune), (selection_key, selection_label), signers in (
            (ax[0], ("A1 selection, head", "A2 selection, fine-tuning"),
             ("loss_selection", "selezione (7 firmatari di training)"), 26),
            (ax[1], ("B1 final, head", "B2 final, fine-tuning"),
             ("loss_validation", "validation (solo curva)"), 33)):
        for label, offset, stage in ((head, 0, "testa"), (finetune, head_epochs, "fine-tuning")):
            if runs[label]:
                _curve(axis, runs[label], "loss_training", f"training ({signers} firmatari), {stage}", offset)
                _curve(axis, runs[label], selection_key, f"{selection_label}, {stage}", offset)
        axis.axvline(head_epochs, ls="--", c="grey", lw=1)
        if finetune_epochs:
            axis.axvline(head_epochs + finetune_epochs, ls=":", c="grey", lw=1)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_xlabel("epoca")
        axis.set_ylabel("BCE per coppia")
        axis.legend(fontsize=7)
        axis.grid(alpha=.3)
    ax[0].set_title(f"A. scelta: {head_epochs} epoche di testa, {finetune_epochs} di fine-tuning")
    ax[1].set_title("B. addestramento finale")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def redraw_training_curves(prefix: str) -> None:
    """The figure of results/<prefix>curves.csv, without training; the final run lasts the chosen epochs."""
    rows = read_csv(RESULTS_DIR / f"{prefix}curves.csv")
    for r in rows:
        r["epoch"] = int(r["epoch"])
        for key in ("loss_training", "loss_selection", "loss_validation"):
            if r.get(key):
                r[key] = float(r[key])
    chosen = max(r["epoch"] for r in rows if r["run"] == "B final")
    plot_training_curves(rows, chosen, MEDIA_DIR / f"{prefix}curves.png")
