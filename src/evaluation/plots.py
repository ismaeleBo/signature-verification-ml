"""Figure per la relazione. I testi delle figure restano in italiano."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation.metrics import eer, sweep
from src.features.pair_features import block_of


def _pyplot():
    """Backend senza finestre, scelto solo quando si disegna: importare il modulo non cambia il backend."""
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
    """A sinistra il calo di AUC per gruppo permutato, a destra le 15 colonne piu' usate dalla foresta."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    groups = [r["gruppo"] for r in next(iter(permutation.values()))]
    width = 0.8 / len(permutation)
    for k, (model_name, rows) in enumerate(permutation.items()):
        ax.barh(np.arange(len(groups)) + k * width, [r["calo_AUC"] for r in rows], width,
                xerr=[r["calo_AUC_sd"] for r in rows], label=model_name)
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
            color=["tab:orange" if block_of(names[i]) == "spessore_pressione" else "tab:blue"
                   for i in top])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([names[i] for i in top], fontsize=8)
    ax.set_xlabel("importanza (riduzione di impurita')")
    ax.set_title("Random Forest: 15 feature piu' usate\n(blu forma, arancio spessore/pressione)")
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(rows: list[dict], chosen_epoch: int, path: Path) -> None:
    """Loss per epoca: scelta dell'epoca a sinistra, addestramento finale a destra."""
    plt = _pyplot()
    selection = [r for r in rows if r["addestramento"] == "A selezione"]
    final = [r for r in rows if r["addestramento"] == "B finale"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot([r["epoca"] for r in selection], [r["loss_training"] for r in selection],
               label="training (26 firmatari)")
    ax[0].plot([r["epoca"] for r in selection], [r["loss_selezione"] for r in selection],
               label="selezione (7 firmatari di training)")
    ax[0].axvline(chosen_epoch, ls="--", c="grey", lw=1)
    ax[0].set_title(f"A. scelta dell'epoca: {chosen_epoch}")
    ax[1].plot([r["epoca"] for r in final], [r["loss_training"] for r in final],
               label="training (33 firmatari)")
    ax[1].plot([r["epoca"] for r in final], [r["loss_validation"] for r in final],
               label="validation (solo curva)")
    ax[1].set_title("B. addestramento finale")
    for a in ax:
        a.set_xlabel("epoca")
        a.set_ylabel("BCE per coppia")
        a.legend()
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")
