"""Diagnosi: la forma non serve, o IoU la misura male? — approfondimento di Fase 3.

L'osservazione da cui si parte: sulle falsificazioni abili, `ink` (che
confronta solo la densita' di inchiostro, senza sapere nulla di forma)
arriva a EER 0,326 contro lo 0,296 di IoU. Tre punti.

Due letture possibili, molto diverse:

  A) la forma non distingue le falsificazioni abili, e il poco che si
     ottiene viene dalla densita';
  B) la forma distingue eccome, ma **IoU e' un cattivo strumento** per
     misurarla, perche' pretende sovrapposizione pixel-esatta fra tratti
     spessi pochi pixel che la mano non riproduce mai identici.

Si distinguono sperimentalmente: se comparatori di forma piu' tolleranti
al disallineamento battono nettamente IoU, vale B.

Il secondo esperimento misura quanto ciascun comparatore dipenda davvero
dalla densita': si valuta sul solo sottoinsieme di decisioni in cui le due
immagini hanno densita' di inchiostro quasi identica. Li' la densita' non
puo' aiutare nessuno, e chi regge sta usando altro.

TUTTO SU VALIDATION. Il test set e' stato aperto in Fase 3 e non si
riapre per una diagnosi: sarebbe esattamente il riuso ripetuto del test
che il piano elenca fra le fonti di leakage.

Uso:
    python -m src.shape_check
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.feature import hog

from src.evaluation import eer, auc_roc, labels_of, kinds_of, score_decisions
from src.pairs import eval_decisions

PROC = Path("data/processed")
RESULTS = Path("results")


def precompute(idxs: list[int]) -> dict:
    """Per ogni immagine di validation: maschera, centroide, mappa di distanza, HOG."""
    arr = np.load(PROC / "images_bin.npy")
    out = {}
    for i in idxs:
        m = arr[i] > 127
        if m.any():
            cy, cx = ndimage.center_of_mass(m)
        else:
            cy, cx = m.shape[0] / 2, m.shape[1] / 2
        out[i] = {
            "mask": m,
            "centroid": (cy, cx),
            # distanza di ogni pixel dal tratto piu' vicino
            "edt": ndimage.distance_transform_edt(~m).astype(np.float32),
            "ink": float(m.mean()),
            "hog": hog(arr[i].astype(np.float32) / 255.0, orientations=9,
                       pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                       feature_vector=True),
        }
    return out


def make_scorers(P: dict):
    """Comparatori. Convenzione: piu' alto = piu' simile."""

    def iou(a, b):
        x, y = P[a]["mask"], P[b]["mask"]
        u = np.logical_or(x, y).sum()
        return float(np.logical_and(x, y).sum() / u) if u else 0.0

    def iou_aligned(a, b):
        """IoU dopo aver allineato i centroidi. Isola l'effetto del disallineamento."""
        x, y = P[a]["mask"], P[b]["mask"]
        dy = int(round(P[a]["centroid"][0] - P[b]["centroid"][0]))
        dx = int(round(P[a]["centroid"][1] - P[b]["centroid"][1]))
        y2 = ndimage.shift(y.astype(np.uint8), (dy, dx), order=0, cval=0) > 0
        u = np.logical_or(x, y2).sum()
        return float(np.logical_and(x, y2).sum() / u) if u else 0.0

    def chamfer(a, b):
        """Distanza di chamfer simmetrica: da' credito parziale ai quasi-centri.

        Per ogni pixel di inchiostro di A, quanto dista dal tratto piu'
        vicino di B, e viceversa. A differenza di IoU, uno scostamento di
        due pixel costa poco invece di costare tutto.
        """
        xm, ym = P[a]["mask"], P[b]["mask"]
        if not xm.any() or not ym.any():
            return -1e3
        d1 = P[b]["edt"][xm].mean()
        d2 = P[a]["edt"][ym].mean()
        return -float((d1 + d2) / 2.0)

    def hog_cos(a, b):
        """Similarita' coseno fra descrittori HOG: orientazione locale del tratto."""
        u, v = P[a]["hog"], P[b]["hog"]
        n = np.linalg.norm(u) * np.linalg.norm(v)
        return float(u @ v / n) if n else 0.0

    def ink(a, b):
        return -float(abs(P[a]["ink"] - P[b]["ink"]))

    return {"ink (nessuna forma)": ink, "iou": iou, "iou allineato": iou_aligned,
            "chamfer": chamfer, "hog coseno": hog_cos}


def main() -> None:
    split = json.loads(Path("data/splits/split_seed42.json").read_text())
    val = eval_decisions(split, "val", seed=42)
    y, kinds = labels_of(val), kinds_of(val)

    idxs = sorted({d.query for d in val} | {r for d in val for r in d.references})
    print(f"validation: {len(val)} decisioni, {len(idxs)} immagini")
    print("precalcolo maschere, centroidi, mappe di distanza e HOG...")
    P = precompute(idxs)

    pos = kinds == "positiva"
    cond = {
        "combinata": np.ones(len(y), bool),
        "solo casuali": pos | (kinds == "negativa_casuale"),
        "solo abili": pos | (kinds == "negativa_abile"),
    }

    # controllo a densita' appaiata: terzile con la minore differenza di densita'
    ink_gap = np.array([np.mean([abs(P[d.query]["ink"] - P[r]["ink"]) for r in d.references])
                        for d in val])
    thr_gap = np.quantile(ink_gap, 1 / 3)
    matched = ink_gap <= thr_gap
    print(f"sottoinsieme a densita' appaiata: {matched.sum()} decisioni "
          f"(differenza di densita' <= {thr_gap:.4f})")
    print(f"   di cui stessa mano {int((y[matched]==1).sum())}, "
          f"mano diversa {int((y[matched]==0).sum())}\n")

    rows = []
    print(f"{'comparatore':22s} {'EER comb':>9s} {'EER abili':>10s} "
          f"{'EER casuali':>12s} {'AUC comb':>9s} {'EER dens.app.':>14s}")
    print("-" * 82)
    for name, fn in make_scorers(P).items():
        s = score_decisions(val, fn, "max")
        r = {"comparatore": name}
        for cname, mask in cond.items():
            e, _ = eer(s[mask], y[mask])
            r[f"EER {cname}"] = round(e, 4)
            r[f"AUC {cname}"] = round(auc_roc(s[mask], y[mask]), 4)
        e_m, _ = eer(s[matched], y[matched])
        r["EER densita appaiata"] = round(e_m, 4)
        rows.append(r)
        print(f"{name:22s} {r['EER combinata']:9.3f} {r['EER solo abili']:10.3f} "
              f"{r['EER solo casuali']:12.3f} {r['AUC combinata']:9.3f} "
              f"{r['EER densita appaiata']:14.3f}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "fase3-diagnosi-forma.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nscritto {out}")


if __name__ == "__main__":
    main()
