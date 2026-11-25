"""Che cosa distingue due firme: forma, spessore o densita'? — studio di Fase 3.

Nasce da un'osservazione della baseline: `ink`, che confronta solo la densita'
di inchiostro senza sapere nulla di forma, non sembrava molto distante da IoU
sulle falsificazioni abili. La domanda che ne seguiva era se i modelli
rischiassero di cavarsela contando pixel invece di confrontare forme.

Tre esperimenti, tutti su VALIDATION. Il test set e' stato aperto una volta in
Fase 3 e non si riapre per una diagnosi: sarebbe il riuso ripetuto del test che
il piano elenca fra le fonti di leakage.

  A  comparatori         IoU e' un cattivo metro di forma, o la forma non serve?
  B  scheletrizzazione   quanto di cio' che misuriamo e' spessore del tratto?
  C  condizione pulita   spessore e pressione sono segnale vero o artefatto?

L'esperimento C e' quello che decide, e sfrutta una proprieta' dell'artefatto di
acquisizione documentato in results/inventario-cedar.md. L'artefatto e' un
effetto di SESSIONE: tutte le autentiche sono di dicembre 2003, tutte le
falsificate di gennaio 2004. Quindi:

    positive         autentica-autentica    dic vs dic    PULITA
    negative casuali autentica-autentica    dic vs dic    PULITA
    negative abili   autentica-falsific.    dic vs gen    CONTAMINATA

La condizione "positive contro negative casuali" e' libera dall'artefatto per
costruzione. Cio' che aiuta li' e' informazione sullo scrivente, non scanner.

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

HOG_KW = dict(orientations=9, pixels_per_cell=(16, 16),
              cells_per_block=(2, 2), feature_vector=True)


# --------------------------------------------------------------------------

def precompute(idxs: list[int]) -> dict:
    """Tutto cio' che serve ai tre esperimenti, calcolato una volta sola."""
    gray = np.load(PROC / "images_gray.npy")
    binr = np.load(PROC / "images_bin.npy")
    skel = np.load(PROC / "images_skel.npy")

    P = {}
    for i in idxs:
        m = binr[i] > 127
        sk = skel[i] > 127
        g = gray[i].astype(np.float32) / 255.0
        ink_px = g[m] if m.any() else np.array([0.0], dtype=np.float32)
        cy, cx = ndimage.center_of_mass(m) if m.any() else (m.shape[0] / 2, m.shape[1] / 2)
        P[i] = {
            "mask": m, "skel": sk, "centroid": (cy, cx),
            "edt": ndimage.distance_transform_edt(~m).astype(np.float32),
            "edt_skel": ndimage.distance_transform_edt(~sk).astype(np.float32),
            "ink": float(m.mean()),
            "ink_skel": float(sk.mean()),
            # spessore medio = pixel pieni / pixel di scheletro
            "spessore": float(m.sum()) / max(float(sk.sum()), 1.0),
            # proxy della pressione: quanto e' scuro il tratto, non la carta
            "pressione": float(ink_px.mean()),
            "pressione_sd": float(ink_px.std()),
            "hog_gray": hog(g, **HOG_KW),
            "hog_bin": hog(m.astype(np.float32), **HOG_KW),
            "hog_skel": hog(sk.astype(np.float32), **HOG_KW),
        }
    return P


def cosine(key: str):
    def f(P, a, b):
        u, v = P[a][key], P[b][key]
        n = np.linalg.norm(u) * np.linalg.norm(v)
        return float(u @ v / n) if n else 0.0
    return f


def scalar_gap(key: str):
    """Differenza assoluta di una grandezza scalare, negata."""
    return lambda P, a, b: -float(abs(P[a][key] - P[b][key]))


def iou(P, a, b, aligned: bool = False):
    x, y = P[a]["mask"], P[b]["mask"]
    if aligned:
        dy = int(round(P[a]["centroid"][0] - P[b]["centroid"][0]))
        dx = int(round(P[a]["centroid"][1] - P[b]["centroid"][1]))
        y = ndimage.shift(y.astype(np.uint8), (dy, dx), order=0, cval=0) > 0
    u = np.logical_or(x, y).sum()
    return float(np.logical_and(x, y).sum() / u) if u else 0.0


def chamfer(P, a, b, key: str = "mask", edt: str = "edt"):
    """Distanza di chamfer simmetrica: credito parziale ai quasi-centri.

    A differenza di IoU, uno scostamento di due pixel costa poco invece di
    costare tutto. E' il rimedio naturale al fatto che una mano non riproduce
    mai due volte la stessa firma pixel per pixel.
    """
    xm, ym = P[a][key], P[b][key]
    if not xm.any() or not ym.any():
        return -1e3
    return -float((P[b][edt][xm].mean() + P[a][edt][ym].mean()) / 2.0)


# --------------------------------------------------------------------------

def conditions(kinds: np.ndarray) -> dict[str, np.ndarray]:
    pos = kinds == "positiva"
    return {
        "combinata": np.ones(len(kinds), bool),
        "pulita (pos vs casuali)": pos | (kinds == "negativa_casuale"),
        "contaminata (pos vs abili)": pos | (kinds == "negativa_abile"),
    }


def run_block(title: str, scorers: dict, P: dict, val, y, kinds,
              density_key: str = "ink", extra_cols: bool = True) -> list[dict]:
    cond = conditions(kinds)
    gap = np.array([np.mean([abs(P[d.query][density_key] - P[r][density_key])
                             for r in d.references]) for d in val])
    matched = gap <= np.quantile(gap, 1 / 3)

    rows = []
    print(f"\n{title}")
    hdr = (f"{'comparatore':34s} {'EER comb':>9s} {'EER pulita':>11s} "
           f"{'EER contam':>11s} {'AUC pulita':>11s}")
    if extra_cols:
        hdr += f" {'EER dens.app':>13s}"
    print(hdr); print("-" * len(hdr))

    for name, fn in scorers.items():
        s = score_decisions(val, lambda a, b, f=fn: f(P, a, b), "max")
        r = {"esperimento": title, "comparatore": name}
        for cname, mask in cond.items():
            e, _ = eer(s[mask], y[mask])
            r[f"EER {cname}"] = round(e, 4)
            r[f"AUC {cname}"] = round(auc_roc(s[mask], y[mask]), 4)
        em, _ = eer(s[matched], y[matched])
        r["EER densita appaiata"] = round(em, 4)
        r["scarto densita"] = round(em - r["EER combinata"], 4)
        rows.append(r)
        line = (f"{name:34s} {r['EER combinata']:9.3f} "
                f"{r['EER pulita (pos vs casuali)']:11.3f} "
                f"{r['EER contaminata (pos vs abili)']:11.3f} "
                f"{r['AUC pulita (pos vs casuali)']:11.3f}")
        if extra_cols:
            line += f" {r['EER densita appaiata']:13.3f}"
        print(line)
    return rows


def main() -> None:
    split = json.loads(Path("data/splits/split_seed42.json").read_text())
    val = eval_decisions(split, "val", seed=42)
    y, kinds = labels_of(val), kinds_of(val)
    idxs = sorted({d.query for d in val} | {r for d in val for r in d.references})

    print(f"validation: {len(val)} decisioni, {len(idxs)} immagini")
    print("precalcolo maschere, scheletri, mappe di distanza, HOG...")
    P = precompute(idxs)

    th = np.array([P[i]["spessore"] for i in idxs])
    pr = np.array([P[i]["pressione"] for i in idxs])
    print(f"\nspessore medio del tratto: mediana {np.median(th):.2f} px, "
          f"intervallo {th.min():.2f}-{th.max():.2f}")
    print(f"pressione (intensita' nel tratto): mediana {np.median(pr):.3f}, "
          f"intervallo {pr.min():.3f}-{pr.max():.3f}")

    rows = []

    # A — IoU e' un cattivo metro, o la forma non serve?
    rows += run_block("A. Comparatori di forma, su immagine piena", {
        "ink (nessuna forma)": scalar_gap("ink"),
        "iou": lambda P, a, b: iou(P, a, b, aligned=False),
        "iou con centroidi allineati": lambda P, a, b: iou(P, a, b, aligned=True),
        "chamfer": chamfer,
        "hog coseno": cosine("hog_bin"),
    }, P, val, y, kinds)

    # B — quanto di cio' che misuriamo e' spessore?
    rows += run_block("B. Le stesse misure sullo scheletro (spessore = 1 px ovunque)", {
        "ink su scheletro": scalar_gap("ink_skel"),
        "chamfer su scheletro": lambda P, a, b: chamfer(P, a, b, "skel", "edt_skel"),
        "hog coseno su scheletro": cosine("hog_skel"),
    }, P, val, y, kinds, density_key="ink_skel")

    # C — spessore e pressione: segnale o artefatto?
    rows += run_block("C. Spessore e pressione da soli, e le tre varianti a confronto", {
        "solo spessore del tratto": scalar_gap("spessore"),
        "solo pressione (int. nel tratto)": scalar_gap("pressione"),
        "solo variabilita' della pressione": scalar_gap("pressione_sd"),
        "hog su grigio": cosine("hog_gray"),
        "hog su binaria": cosine("hog_bin"),
        "hog su scheletro": cosine("hog_skel"),
    }, P, val, y, kinds)

    print("\nLettura dell'esperimento C: la colonna 'EER pulita' e' l'unica in cui "
          "l'artefatto\ndi sessione non puo' agire, perche' entrambe le immagini di "
          "ogni coppia sono\nautentiche e quindi di dicembre 2003. Cio' che funziona "
          "li' e' informazione\nsullo scrivente.")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "fase3-diagnosi-forma.csv"
    keys = sorted({k for r in rows for k in r},
                  key=lambda k: (k not in ("esperimento", "comparatore"), k))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"\nscritto {out}  ({len(rows)} righe)")


if __name__ == "__main__":
    main()
