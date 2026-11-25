"""Baseline a soglia — Fase 3.

Nessun apprendimento: una distanza fra due immagini preprocessate e una
soglia scelta su validation.

A COSA SERVE. Stabilisce il pavimento. Un modello che non batte una soglia
su una distanza non ha imparato niente, e saperlo *prima* di presentare una
CNN e' cio' che distingue una relazione con un metro di giudizio da una che
riporta numeri senza riferimento.

E' anche la prima volta che la catena completa gira da un capo all'altro:
dati, coppie, punteggi, soglia, metriche. Se qualcosa nel protocollo non
torna, si scopre qui, al costo di mezza giornata invece che dopo aver
addestrato una rete.

LE DISTANZE
  mad        differenza media assoluta fra i pixel
  iou        1 - Jaccard fra le maschere di inchiostro (solo binarie)
  ink        |differenza di densita' di inchiostro|, una sola cifra per immagine

`ink` e' deliberatamente stupida: guarda solo quanto inchiostro c'e', non
dove. Serve come pavimento del pavimento. Se un modello non la batte in
modo netto, c'e' un problema.

Uso:
    python -m src.baseline
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.evaluation import (evaluate, print_report, plot_far_frr, labels_of,
                            kinds_of, score_decisions, pick_threshold)
from src.pairs import eval_decisions

PROC = Path("data/processed")
RESULTS = Path("results")
MEDIA = Path("media")


def load(variant: str) -> np.ndarray:
    """Immagini come float32 in [0,1]. `variant` e' 'bin' o 'gray'."""
    arr = np.load(PROC / f"images_{variant}.npy").astype(np.float32) / 255.0
    return arr


def make_scorers(img: np.ndarray) -> dict:
    """Funzioni punteggio: piu' alto = piu' simile. Le distanze sono negate."""
    flat = img.reshape(len(img), -1)
    ink = flat.mean(axis=1)                      # densita' di inchiostro per immagine

    def mad(a: int, b: int) -> float:
        return -float(np.abs(flat[a] - flat[b]).mean())

    def iou(a: int, b: int) -> float:
        x, y = flat[a] > 0.5, flat[b] > 0.5
        u = np.logical_or(x, y).sum()
        return float(np.logical_and(x, y).sum() / u) if u else 0.0

    def inkdiff(a: int, b: int) -> float:
        return -float(abs(ink[a] - ink[b]))

    return {"mad": mad, "iou": iou, "ink": inkdiff}


def main() -> None:
    split = json.loads(Path("data/splits/split_seed42.json").read_text())
    val = eval_decisions(split, "val", seed=42)
    test = eval_decisions(split, "test", seed=42)
    yv, yt, kt = labels_of(val), labels_of(test), kinds_of(test)

    # divario di densita' di inchiostro per decisione, per il controllo standard
    _bin = np.load(PROC / "images_bin.npy").astype(np.float32) / 255.0
    _ink = _bin.reshape(len(_bin), -1).mean(axis=1)
    gap_t = np.array([np.mean([abs(_ink[d.query] - _ink[r]) for r in d.references])
                      for d in test])

    print(f"validation: {len(val)} decisioni   test: {len(test)} decisioni")

    rows = []
    best = None
    for variant in ("bin", "gray"):
        img = load(variant)
        scorers = make_scorers(img)
        for dname, fn in scorers.items():
            if dname == "iou" and variant == "gray":
                continue                          # IoU ha senso solo sulle binarie
            for agg in ("mean", "max", "min"):
                name = f"{dname} su {variant} ({agg})"
                sv = score_decisions(val, fn, agg)
                st = score_decisions(test, fn, agg)
                res = evaluate(name, sv, yv, st, yt, kt, aggregate=agg,
                               test_density_gap=gap_t)
                comb = res["condizioni"]["combinata"]
                rows.append({"modello": f"{dname}_{variant}", "aggregazione": agg,
                             "soglia": res["soglia"],
                             **{f"{k}_{c}": res["condizioni"][c][k]
                                for c in ("combinata", "solo_abili", "solo_casuali",
                                          "densita_appaiata")
                                for k in ("accuracy", "f1", "FAR", "FRR", "EER", "AUC")}})
                if best is None or comb["EER"] < best[0]:
                    best = (comb["EER"], name, res, sv, yv, st, yt)

    # tabella completa
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "fase3-baseline.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print(f"\n{'modello':16s} {'agg':6s} {'EER comb':>9s} {'EER abili':>10s} "
          f"{'EER casuali':>12s} {'AUC comb':>9s} {'EER dens.app.':>14s}")
    print("-" * 84)
    for r in sorted(rows, key=lambda x: x["EER_combinata"]):
        print(f"{r['modello']:16s} {r['aggregazione']:6s} {r['EER_combinata']:9.3f} "
              f"{r['EER_solo_abili']:10.3f} {r['EER_solo_casuali']:12.3f} "
              f"{r['AUC_combinata']:9.3f} {r['EER_densita_appaiata']:14.3f}")

    _, name, res, sv, yv, st, yt = best
    print_report(res)

    MEDIA.mkdir(exist_ok=True)
    thr = pick_threshold(sv, yv)
    plot_far_frr(st, yt, thr, f"Baseline migliore: {name}", MEDIA / "fase3-far-frr.png")
    print(f"\nscritto {out}")
    print(f"scritto {MEDIA / 'fase3-far-frr.png'}")


if __name__ == "__main__":
    main()
