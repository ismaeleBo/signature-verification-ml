"""Mac contro RTX 3070: la stessa CNN, lo stesso codice, due macchine — Fase 5.

LA DOMANDA
Quanto si spostano i numeri della CNN cambiando SOLO la macchina? Il codice,
il seed, lo split, le immagini e il modello di riferimento della Fase 4 sono
gli stessi. Cambiano l'hardware, le librerie di calcolo della GPU e il
generatore casuale da cui il dropout pesca: anche con lo stesso seed, la GPU
Apple e quella NVIDIA producono sequenze diverse. Quindi l'addestramento
prende un'altra traiettoria, e cambiare macchina somiglia a cambiare seed.

CHE COSA CONFRONTA, PER CIASCUNO DEI DUE TENTATIVI
  - i controlli del piano: ripetibilita' dentro la stessa macchina, velocita'
  - la scelta dell'epoca e le loss epoca per epoca
  - i canali che si spengono, misurati sulle immagini di training
  - l'EER su validation nelle quattro condizioni
  - il bootstrap APPAIATO sulle stesse 737 decisioni: la differenza fra le
    due macchine si puo' affermare, o sta dentro il rumore di 11 firmatari?

Non addestra niente: legge i file `fase5-*` (Mac) e `fase5-cuda-*` (3070)
scritti da `src/train.py`, quindi gira anche senza GPU e senza i dati.
Scrive results/piattaforme-confronto.csv.

Uso:
    python -m src.confronto_piattaforme
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from src.evaluation import bootstrap_eer_diff, eer, validation_masks
from src.train import prefisso

RESULTS = Path("results")
PIATTAFORME = {"mac": "mps", "3070": "cuda"}
COLONNE = ("cnn_media", "cnn_max", "iniziale_media", "iniziale_max")


def leggi(nome: str) -> list[dict]:
    with open(RESULTS / nome, newline="") as fh:
        return list(csv.DictReader(fh))


def file_di(piattaforma: str, tentativo: int, cosa: str) -> str:
    return f"{prefisso(PIATTAFORME[piattaforma], tentativo)}{cosa}.csv"


def mancanti(cose=("curve", "punteggi", "canali-morti")) -> list[str]:
    """I file senza cui il confronto non si fa. Controlli e ambiente sono
    informativi: se mancano lo si dice, ma il confronto dei numeri regge."""
    attesi = [file_di(p, t, c) for p in PIATTAFORME for t in (1, 2) for c in cose]
    return [f for f in attesi if not (RESULTS / f).exists()]


def leggi_se_c_e(nome: str) -> list[dict]:
    return leggi(nome) if (RESULTS / nome).exists() else [{"controllo": "FILE MANCANTE", "voce": "FILE MANCANTE",
                                                          "valore": nome}]


def allinea(mac: list[dict], cuda: list[dict]) -> None:
    """Le due macchine devono aver valutato le stesse decisioni, nello stesso ordine."""
    chiavi = ("decisione", "query", "firmatario_dichiarato", "tipo", "etichetta")
    if len(mac) != len(cuda) or any(tuple(a[k] for k in chiavi) != tuple(b[k] for k in chiavi)
                                    for a, b in zip(mac, cuda)):
        raise ValueError("le due piattaforme non hanno valutato le stesse decisioni")
    if any(a["divario_inchiostro"] != b["divario_inchiostro"] for a, b in zip(mac, cuda)):
        raise ValueError("divario di inchiostro diverso: le feature non sono le stesse "
                         "sulle due macchine; copiare features.npz dal Mac")


def confronto_punteggi(mac: list[dict], cuda: list[dict], tentativo: int) -> list[dict]:
    allinea(mac, cuda)
    y = np.array([int(r["etichetta"]) for r in mac])
    tipi = np.array([r["tipo"] for r in mac], dtype=object)
    gap = np.array([float(r["divario_inchiostro"]) for r in mac])
    gruppi = np.array([int(r["firmatario_dichiarato"]) for r in mac])
    righe = []
    for col in COLONNE:
        s_mac = np.array([float(r[col]) for r in mac])
        s_cuda = np.array([float(r[col]) for r in cuda])
        # quanto differiscono i punteggi, e se ordinano le decisioni allo stesso modo
        max_diff = float(np.abs(s_mac - s_cuda).max())
        rango = float(np.corrcoef(np.argsort(np.argsort(s_mac)), np.argsort(np.argsort(s_cuda)))[0, 1])
        for cond, m in validation_masks(tipi, gap).items():
            b = bootstrap_eer_diff(s_cuda, s_mac, y, gruppi, m)
            lo, hi = b["diff_ic95"]
            righe.append({
                "tentativo": tentativo, "punteggio": col, "condizione": cond,
                "EER_mac": round(eer(s_mac[m], y[m])[0], 4), "EER_3070": b["EER"],
                "diff_3070_meno_mac": b["diff"], "ic95_inf": lo, "ic95_sup": hi,
                "esito": "3070 piu' bassa" if hi < 0 else "mac piu' bassa" if lo > 0
                         else "non affermabile",
                "punteggi_identici": bool(np.array_equal(s_mac, s_cuda)),
                "massima_differenza_punteggi": float(f"{max_diff:.3g}"),
                "correlazione_di_rango": round(rango, 4),
            })
    return righe


def epoca_scelta(curve: list[dict]) -> int:
    a = [r for r in curve if r["addestramento"] == "A selezione"]
    return int(min(a, key=lambda r: float(r["loss_selezione"]))["epoca"])


def stampa_affiancati(titolo: str, mac: list[dict], cuda: list[dict], chiave: str, valore: str) -> None:
    print(f"\n{titolo}")
    dm = {r[chiave]: r[valore] for r in mac}
    dc = {r[chiave]: r[valore] for r in cuda}
    for k in dict.fromkeys(list(dm) + list(dc)):
        print(f"  {k[:62]:62s} {str(dm.get(k, '—'))[:24]:>24s}  {str(dc.get(k, '—'))[:24]:>24s}")


def main() -> None:
    manca = mancanti()
    if manca:
        print("Mancano i file di una delle due piattaforme:")
        for f in manca:
            print(f"  results/{f}")
        print("Il Mac li scrive con `python -m src.train --controlli` e `python -m src.train`, "
              "con e senza `--tentativo 1`; la 3070 con gli stessi comandi.")
        sys.exit(1)

    for f in mancanti(("controlli", "ambiente")):
        print(f"ATTENZIONE: manca results/{f}; il confronto dei numeri si fa lo stesso")
    righe = []
    for t in (2, 1):
        stampa_affiancati(f"tentativo {t}: ambiente{' ' * 47}mac{' ' * 22}3070",
                          leggi_se_c_e(file_di("mac", t, "ambiente")),
                          leggi_se_c_e(file_di("3070", t, "ambiente")), "voce", "valore")
        stampa_affiancati(f"tentativo {t}: controlli", leggi_se_c_e(file_di("mac", t, "controlli")),
                          leggi_se_c_e(file_di("3070", t, "controlli")), "controllo", "valore")
        cm, cc = leggi(file_di("mac", t, "curve")), leggi(file_di("3070", t, "curve"))
        print(f"  epoca scelta: mac {epoca_scelta(cm)}, 3070 {epoca_scelta(cc)}")
        km = {(r["rete"], r["strato"]): r["mai_attivi"] for r in leggi(file_di("mac", t, "canali-morti"))}
        kc = {(r["rete"], r["strato"]): r["mai_attivi"] for r in leggi(file_di("3070", t, "canali-morti"))}
        print("  canali mai attivi (rete, strato): " + "; ".join(
            f"{k[0]} {k[1]}: {km[k]} contro {kc.get(k, '—')}" for k in km))
        rr = confronto_punteggi(leggi(file_di("mac", t, "punteggi")),
                                leggi(file_di("3070", t, "punteggi")), t)
        rr = [{**r, "epoca_mac": epoca_scelta(cm), "epoca_3070": epoca_scelta(cc)} for r in rr]
        for r in rr:
            print(f"  {r['punteggio']:15s} {r['condizione']:16s} mac {r['EER_mac']:.4f}  "
                  f"3070 {r['EER_3070']:.4f}  diff {r['diff_3070_meno_mac']:+.4f} "
                  f"[{r['ic95_inf']:+.4f}; {r['ic95_sup']:+.4f}]  {r['esito']}")
        righe += rr

    out = RESULTS / "piattaforme-confronto.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(righe[0]))
        w.writeheader(); w.writerows(righe)
    print(f"\nscritto {out}  ({len(righe)} righe)")


if __name__ == "__main__":
    main()
