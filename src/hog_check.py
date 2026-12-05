"""Quante orientazioni usa davvero il nostro HOG sulle maschere binarie?

Trovato il 2026-12-05 rileggendo il confronto col ResNet congelato: delle 648
colonne del HOG grossolano, 399 sono costanti su tutte le 2.640 immagini. Il
documento di quell'esperimento le attribuiva a celle della tela dove non passa
mai inchiostro, ed era sbagliato: le celle vuote sono una decina. Il resto
sono CINQUE ORIENTAZIONI SU NOVE che non ricevono mai un voto.

LA RAGIONE E' ARITMETICA, NON UN'IPOTESI
skimage calcola il gradiente con differenze centrali, g = I[x+1] - I[x-1].
Su una maschera binaria I vale 0 o 1, quindi ciascuna delle due componenti
del gradiente vale -1, 0 o +1. La direzione atan2(g_riga, g_colonna), presa
modulo 180 gradi perche' HOG non distingue il verso del bordo, puo' allora
valere solo 0, 45, 90 o 135 gradi. Con 9 classi da 20 gradi cadono nelle
classi 0, 2, 4 e 6; le classi 1, 3, 5, 7 e 8 restano vuote ovunque.

Il nostro HOG sulle maschere binarie e' quindi un descrittore a QUATTRO
orientazioni, che spreca 5/9 delle sue dimensioni. Vale per il HOG grossolano
che entra nel vettore e per il HOG fine del coseno di coppia, che in Fase 4 e'
la feature singola piu' usata dalla Random Forest.

COSA FA LO SCRIPT
1. Conta le colonne costanti per orientazione, nel HOG grossolano e nel fine,
   dalla cache delle feature di Fase 4: e' il fatto osservato.
2. Misura la distribuzione degli angoli del gradiente su tutte le maschere,
   ricalcolando le differenze centrali come le calcola skimage: e' la causa.
3. Dimostra il rimedio SUL SOLO DESCRITTORE: con una sfocatura gaussiana
   leggera prima di HOG il gradiente prende angoli continui e le orientazioni
   si popolano tutte. NON riesegue la Fase 4. Quanto il rimedio cambi le
   prestazioni e' un esperimento a parte, non ancora fatto: questo script
   dice solo che il rimedio agisce sulla causa.

Non stima niente e non usa etichette: nessun rischio di fuga, nessun insieme
da dichiarare. Usa tutte le 2.640 immagini perche' misura una proprieta' del
descrittore, come l'inventario di Fase 0 misura una proprieta' del dataset.

Uso:
    python -m src.hog_check
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.feature import hog

from src import features as fe

PROC = Path("data/processed")
OUT = Path("results")

N_OR = 9
LARG = 180 // N_OR                       # 20 gradi per classe
SIGMA = (0.0, 0.5, 1.0, 2.0)            # 0 = la maschera cosi' com'e', come in Fase 4
N_DEMO = 300                            # immagini per la dimostrazione del rimedio


def intervallo(o: int) -> str:
    return f"{o * LARG}-{(o + 1) * LARG}"


def costanti_per_orientazione(H: np.ndarray) -> np.ndarray:
    """Quota di posizioni (cella o cella-di-blocco) costanti, per orientazione.

    In skimage con feature_vector=True l'orientazione e' l'ultimo asse, quindi
    ogni gruppo consecutivo di 9 valori e' un istogramma.
    """
    const = H.std(axis=0) == 0
    return const.reshape(-1, N_OR).mean(axis=0)


def gradienti_come_skimage(I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Differenze centrali, bordi a zero: il gradiente che HOG usa davvero."""
    gr = np.zeros_like(I)
    gc = np.zeros_like(I)
    gr[1:-1, :] = I[2:, :] - I[:-2, :]
    gc[:, 1:-1] = I[:, 2:] - I[:, :-2]
    return gr, gc


def istogramma_angoli(masks: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Quote per numero e magnitudine dei gradienti e angoli al millesimo di grado."""
    conta = np.zeros(N_OR)
    magnitudine = np.zeros(N_OR)
    # Direzioni senza verso: 180 gradi arrotondati coincidono con zero.
    angoli_presenti = np.zeros(180_000, dtype=bool)
    for m in masks:
        I = m.astype(np.float64)
        if sigma > 0:
            I = ndimage.gaussian_filter(I, sigma)
        gr, gc = gradienti_come_skimage(I)
        bordo = (gr != 0) | (gc != 0)
        ang = np.rad2deg(np.arctan2(gr[bordo], gc[bordo])) % 180
        bins = np.minimum((ang // LARG).astype(int), N_OR - 1)
        conta += np.bincount(bins, minlength=N_OR)
        pesi = np.hypot(gr[bordo], gc[bordo])
        magnitudine += np.bincount(bins, weights=pesi, minlength=N_OR)
        angoli_presenti[np.rint(ang * 1000).astype(int) % 180_000] = True
    return conta / conta.sum(), magnitudine / magnitudine.sum(), int(angoli_presenti.sum())


def main() -> None:
    F = fe.load()
    nomi = [str(n) for n in F["shape_names"]]
    Hc = F["shape"][:, [i for i, n in enumerate(nomi) if n.startswith("hog_")]]
    Hf = F["hog_fine"]
    print(f"HOG grossolano {Hc.shape}, HOG fine {Hf.shape}, immagini {len(Hc)}\n")

    # ---- 1. il fatto: colonne costanti per orientazione ----
    qc, qf = costanti_per_orientazione(Hc), costanti_per_orientazione(Hf)
    print(f"colonne costanti: grossolano {int((Hc.std(0) == 0).sum())}/{Hc.shape[1]}, "
          f"fine {int((Hf.std(0) == 0).sum())}/{Hf.shape[1]}")

    # ---- 2. la causa: gli angoli del gradiente sulle maschere ----
    binr = np.load(PROC / "images_bin.npy")
    masks = binr > 127
    quota, massa, n_ang = istogramma_angoli(masks, 0.0)
    print(f"angoli distinti del gradiente su {len(masks)} maschere: {n_ang}\n")

    print(f"{'orientazione':>13s} {'gradi':>8s} {'pixel':>8s} "
          f"{'costante (gross.)':>18s} {'costante (fine)':>16s}")
    righe = []
    for o in range(N_OR):
        print(f"{o:>13d} {intervallo(o):>8s} {quota[o]:>8.4f} "
              f"{qc[o]:>18.3f} {qf[o]:>16.3f}")
        righe.append({"orientazione": o, "gradi": intervallo(o),
                      "quota_pixel_con_gradiente": round(float(quota[o]), 6),
                      "quota_magnitudine": round(float(massa[o]), 6),
                      "quota_costante_hog_grossolano": round(float(qc[o]), 4),
                      "quota_costante_hog_fine": round(float(qf[o]), 4),
                      "mai_popolata": "sì" if quota[o] == 0 else "no"})
    vive = int((quota > 0).sum())
    print(f"\norientazioni che ricevono almeno un voto: {vive} su {N_OR}")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "hog-orientazioni.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(righe[0]))
        w.writeheader(); w.writerows(righe)
    print(f"scritto {OUT / 'hog-orientazioni.csv'}")

    # ---- 3. il rimedio, sul solo descrittore ----
    print(f"\nsfocatura gaussiana prima di HOG, su {N_DEMO} maschere centrate"
          f" (Fase 4 NON rieseguita)")
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(masks), N_DEMO, replace=False))
    centrate = np.stack([fe.center_on_centroid(masks[i])[0] for i in idx])
    print(f"{'sigma':>6s} {'orientazioni vive':>18s} {'angoli distinti':>16s} "
          f"{'pixel nelle 4 classi di Fase 4':>30s} {'colonne HOG vive':>17s}")
    sf = []
    for s in SIGMA:
        q, massa, n = istogramma_angoli(centrate, s)
        H = np.stack([hog(ndimage.gaussian_filter(m.astype(np.float32), s) if s > 0
                          else m.astype(np.float32), **fe.HOG_COARSE) for m in centrate])
        nelle4 = float(q[[0, 2, 4, 6]].sum())
        colvive = int((H.std(0) > 0).sum())
        print(f"{s:>6.1f} {int((q > 0).sum()):>18d} {n:>16d} {nelle4:>30.4f} "
              f"{colvive:>13d}/{H.shape[1]}")
        sf.append({"sigma": s, "orientazioni_vive": int((q > 0).sum()),
                   "angoli_distinti_al_millesimo": n,
                   "quota_pixel_nelle_4_classi": round(nelle4, 4),
                   "quota_magnitudine_nelle_4_classi": round(float(massa[[0, 2, 4, 6]].sum()), 4),
                   "colonne_hog_grossolano_vive": colvive,
                   "colonne_hog_grossolano_totali": H.shape[1],
                   "immagini": N_DEMO})
    with open(OUT / "hog-sfocatura.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sf[0]))
        w.writeheader(); w.writerows(sf)
    print(f"scritto {OUT / 'hog-sfocatura.csv'}")


if __name__ == "__main__":
    main()
