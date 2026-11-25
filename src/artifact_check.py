"""Misura l'artefatto di acquisizione — esperimento E6.

CEDAR ha le autentiche digitalizzate a dicembre 2003 e le falsificate a
gennaio 2004 (results/inventario-cedar.md). La sessione e' quindi correlata
al 100% con l'etichetta, e un modello potrebbe separare le classi sfruttando
differenze di scanner invece della scrittura.

Questo script lo quantifica. Addestra un classificatore su feature
**deliberatamente cieche alla forma**: statistiche globali di intensita',
geometria dell'immagine, dimensione del file. Nessuna informazione su come
e' fatto il tratto. Se separa le classi meglio del caso, quella accuratezza
e' la dimensione dell'artefatto.

Lo stesso test viene eseguito su tre stadi:
  raw   immagini originali
  gray  uscita del preprocessing, grigio normalizzato per-immagine
  bin   uscita del preprocessing, binaria

La differenza fra "raw" e gli altri due e' quanto artefatto il preprocessing
ha rimosso.

Validazione con GroupKFold sui firmatari: il classificatore non puo'
memorizzare un firmatario visto in addestramento.

Uso:
    python -m src.artifact_check
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, roc_auc_score
from skimage.filters import threshold_otsu

RAW = Path("data/raw/cedar/signatures")
PROC = Path("data/processed")
OUT = Path("results")

# Feature puramente statistiche: nessuna descrive la FORMA del tratto.
INTENSITY_NAMES = ["media", "dev_std", "p5", "p25", "p50", "p75", "p95",
                   "livelli_distinti", "frazione_inchiostro", "soglia_otsu"]
GEOM_NAMES = ["larghezza", "altezza", "proporzioni", "n_pixel", "byte_file"]


def intensity_feats(a: np.ndarray) -> list[float]:
    """Statistiche globali su un array 2D uint8. Invarianti a ogni permutazione
    dei pixel: per costruzione non possono descrivere la scrittura."""
    f = a.ravel()
    if f.min() == f.max():
        thr = float(f.min())
        ink = 0.0
    else:
        thr = float(threshold_otsu(a))
        ink = float((f < thr).mean())
    return [float(f.mean()), float(f.std()),
            *(float(np.percentile(f, p)) for p in (5, 25, 50, 75, 95)),
            float(np.unique(f).size), ink, thr]


def load_manifest() -> list[dict]:
    with open(PROC / "manifest.csv") as fh:
        return list(csv.DictReader(fh))


def build_raw(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    X = []
    for r in rows:
        p = RAW / r["path"]
        a = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        w, h = int(r["orig_w"]), int(r["orig_h"])
        X.append(intensity_feats(a) +
                 [w, h, w / h, w * h, p.stat().st_size])
    return np.asarray(X, dtype=np.float64), INTENSITY_NAMES + GEOM_NAMES


def build_proc(arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    # geometria esclusa: dopo il preprocessing e' identica per tutte le immagini,
    # quindi non porta informazione nemmeno in principio
    return (np.asarray([intensity_feats(a) for a in arr], dtype=np.float64),
            INTENSITY_NAMES)


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
             names: list[str], stage: str) -> dict:
    """Accuratezza e AUC in GroupKFold sui firmatari, piu' le feature piu' usate."""
    keep = X.std(axis=0) > 0            # scarta le colonne costanti
    Xk, nk = X[:, keep], [n for n, k in zip(names, keep) if k]
    if Xk.shape[1] == 0:
        return {"stage": stage, "accuracy": 0.5, "auc": 0.5,
                "n_feature": 0, "top": [], "nota": "tutte le feature costanti"}

    clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    cv = GroupKFold(n_splits=5)
    prob = cross_val_predict(clf, Xk, y, groups=groups, cv=cv,
                             method="predict_proba", n_jobs=1)[:, 1]
    acc = accuracy_score(y, (prob >= 0.5).astype(int))
    auc = roc_auc_score(y, prob)

    clf.fit(Xk, y)
    order = np.argsort(clf.feature_importances_)[::-1][:5]
    top = [(nk[i], round(float(clf.feature_importances_[i]), 3)) for i in order]
    return {"stage": stage, "accuracy": acc, "auc": auc,
            "n_feature": Xk.shape[1], "top": top, "nota": ""}


def main() -> None:
    rows = load_manifest()
    y = np.array([1 if r["label"] == "forged" else 0 for r in rows])
    groups = np.array([int(r["signer"]) for r in rows])
    print(f"immagini: {len(rows)}   autentiche: {(y==0).sum()}   falsificate: {(y==1).sum()}")
    print(f"firmatari: {len(set(groups))}   -> il caso vale 0.500\n")

    results = []
    Xr, nr = build_raw(rows)
    results.append(evaluate(Xr, y, groups, nr, "raw (originali)"))

    for fname, stage in (("images_gray.npy", "gray (preprocessate)"),
                         ("images_bin.npy", "bin (binarizzate)")):
        arr = np.load(PROC / fname)
        Xp, npn = build_proc(arr)
        results.append(evaluate(Xp, y, groups, npn, stage))

    print(f"{'stadio':24s} {'accuratezza':>12s} {'AUC':>8s} {'feature':>8s}")
    print("-" * 56)
    for r in results:
        print(f"{r['stage']:24s} {r['accuracy']:12.3f} {r['auc']:8.3f} {r['n_feature']:8d}")
    print()
    for r in results:
        print(f"{r['stage']}: feature piu' usate")
        for n, v in r["top"]:
            print(f"    {n:22s} {v}")
        if r["nota"]:
            print(f"    ({r['nota']})")
        print()

    OUT.mkdir(exist_ok=True)
    with open(OUT / "artefatto-acquisizione.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stadio", "accuratezza", "auc", "n_feature", "feature_principali"])
        for r in results:
            w.writerow([r["stage"], f"{r['accuracy']:.4f}", f"{r['auc']:.4f}",
                        r["n_feature"], "; ".join(f"{n}={v}" for n, v in r["top"])])
    print(f"scritto {OUT / 'artefatto-acquisizione.csv'}")


if __name__ == "__main__":
    main()
