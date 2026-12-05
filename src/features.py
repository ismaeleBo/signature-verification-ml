"""Feature esplicite per singola firma e per coppia — Fase 4.

Ogni firma diventa un vettore di numeri; ogni coppia diventa la differenza
assoluta dei due vettori (dichotomy transformation) piu' tre misure di
somiglianza calcolate direttamente sulla coppia.

I DUE BLOCCHI
La divisione viene dallo studio di Fase 3 (results/fase3-diagnosi-forma.md):
spessore e pressione valgono da soli AUC 0,862 nella condizione in cui
l'artefatto di sessione non puo' agire, quindi sono segnale dello scrivente e
non vanno ne' nascosti dentro un vettore unico ne' rimossi. Tenerli in un
blocco separato permette di addestrare tre modelli e sapere quale parte del
segnale produce il risultato.

  forma                 HOG grossolano, profili di proiezione normalizzati,
                        momenti centrali normalizzati, rapporto d'aspetto,
                        posizione del centroide nel riquadro
                        + per la coppia: chamfer, IoU, coseno di HOG fine
  spessore/pressione    frazione di inchiostro, lunghezza dello scheletro,
                        spessore medio del tratto, media e deviazione
                        standard dell'intensita' DENTRO il tratto, numero
                        di componenti connesse

ALLINEAMENTO
Ogni immagine viene traslata in modo che il centroide dell'inchiostro cada al
centro del riquadro, PRIMA di calcolare HOG, profili e misure di coppia.
Centrare ogni immagine su un punto canonico equivale ad allineare ogni coppia
sui centroidi, ma si fa una volta per immagine invece che una per coppia.
In Fase 3 l'allineamento valeva 2 punti di EER sulle falsificazioni abili.

PERCHE' LE FEATURE DI FORMA SONO "NORMALIZZATE"
I profili sono divisi per l'inchiostro totale e i momenti sono quelli
normalizzati per scala: descrivono come l'inchiostro e' distribuito, non
quanto ce n'e'. La quantita' sta tutta nel secondo blocco. E' cio' che rende
interpretabile il confronto fra le tre SVM.

LE DUE PROPRIETA' DELLA RAPPRESENTAZIONE DI COPPIA
  - simmetrica: |f_a - f_b| = |f_b - f_a|, e chamfer, IoU e coseno sono
    simmetrici, quindi la decisione non dipende dall'ordine delle immagini;
  - senza identita': nessuna feature dice CHI ha firmato, quindi il modello
    non puo' memorizzare i firmatari di training. E' per questo che fa da
    controllo nell'esperimento E1.

Uso:
    python -m src.features        # calcola e salva data/processed/features.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.feature import hog
from skimage.measure import moments_central, moments_normalized

PROC = Path("data/processed")
CACHE = PROC / "features.npz"

# HOG fine: gli stessi parametri dello studio di Fase 3, usato solo per il
# coseno di coppia (9108 valori sulla tela 192x384 — erano 3780 sulla 128x256
# della Fase 3 — troppi per entrare nel vettore della SVM).
#
# LIMITE NOTO, documentato in results/hog-orientazioni.md: calcolato su una
# maschera BINARIA, il gradiente a differenze centrali ha componenti in
# {-1, 0, 1} e prende solo 4 direzioni (0, 45, 90, 135 gradi). Delle 9
# orientazioni ne vivono 4, in entrambi i HOG: 5734 colonne su 9108 del fine e
# 399 su 648 del grossolano sono sempre zero. Una sfocatura leggera prima di
# HOG lo risolve sul descrittore; il suo effetto sulle prestazioni NON e'
# misurato, ed e' la proposta 5 di docs/contesto-progetto.md.
HOG_FINE = dict(orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), feature_vector=True)
# HOG grossolano: entra nel vettore. Celle 32x32, nessun blocco, 9 orientazioni
# -> sulla tela 192x384, 6 x 12 x 9 = 648 valori. Celle piu' piccole
# moltiplicherebbero le dimensioni e i tempi della grid search.
HOG_COARSE = dict(orientations=9, pixels_per_cell=(32, 32),
                  cells_per_block=(1, 1), feature_vector=True)

# Tela su cui si centra: l'immagine 128x256 con un margine di carta vuota.
# Lo spostamento massimo osservato su CEDAR e' 32 px in verticale e 56 in
# orizzontale, quindi con questo margine nessuna firma perde inchiostro.
# `compute_all` lo verifica e si ferma se non e' vero.
PAD_Y, PAD_X = 32, 64            # tela 192 x 384

N_ROW_BINS = 16      # profilo orizzontale: 192 righe   -> 16 fasce da 12
N_COL_BINS = 32      # profilo verticale:   384 colonne -> 32 fasce da 12


# --------------------------------------------------------------------------
# allineamento
# --------------------------------------------------------------------------

def shift_zero(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Traslazione intera che riempie di zero (carta) invece di arrotolare.

    np.roll farebbe rientrare dal lato opposto l'inchiostro che esce dal
    bordo, inventando tratto. Con la tela allargata non esce comunque niente,
    ma la funzione resta corretta anche se il margine non bastasse.
    """
    H, W = a.shape
    out = np.zeros_like(a)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = a[ys, xs]
    return out


def center_on_centroid(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Mette la maschera su una tela allargata con il centroide al centro."""
    mask = np.pad(mask, ((PAD_Y, PAD_Y), (PAD_X, PAD_X)))
    H, W = mask.shape
    if not mask.any():
        return mask, (0, 0)
    cy, cx = ndimage.center_of_mass(mask)
    dy, dx = int(round(H / 2 - cy)), int(round(W / 2 - cx))
    return shift_zero(mask, dy, dx), (dy, dx)


# --------------------------------------------------------------------------
# feature per singola immagine
# --------------------------------------------------------------------------

def _profile(mask: np.ndarray, axis: int, bins: int) -> np.ndarray:
    p = mask.sum(axis=axis).astype(np.float64)
    p = p.reshape(bins, -1).sum(axis=1)
    s = p.sum()
    return p / s if s else p


def _moments(mask: np.ndarray) -> np.ndarray:
    """Momenti centrali normalizzati di ordine 2 e 3: 7 valori."""
    mu = moments_central(mask.astype(np.float64), order=3)
    nu = moments_normalized(mu, order=3)
    return np.array([nu[2, 0], nu[1, 1], nu[0, 2],
                     nu[3, 0], nu[2, 1], nu[1, 2], nu[0, 3]])


def shape_vector(mask_c: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Blocco forma. `mask_c` e' centrata, `mask` e' quella originale."""
    H, W = mask.shape
    names, parts = [], []

    h = hog(mask_c.astype(np.float32), **HOG_COARSE)
    parts.append(h); names += [f"hog_{i}" for i in range(h.size)]

    pr = _profile(mask_c, axis=1, bins=N_ROW_BINS)
    pc = _profile(mask_c, axis=0, bins=N_COL_BINS)
    parts += [pr, pc]
    names += [f"prof_riga_{i}" for i in range(pr.size)]
    names += [f"prof_col_{i}" for i in range(pc.size)]

    mo = _moments(mask_c)
    parts.append(mo); names += ["nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"]

    ys, xs = np.nonzero(mask)
    if ys.size:
        bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        cy, cx = ndimage.center_of_mass(mask)
        geo = np.array([bw / bh,                     # rapporto d'aspetto
                        (cy - ys.min()) / bh,        # centroide nel riquadro
                        (cx - xs.min()) / bw])
    else:
        geo = np.array([0.0, 0.5, 0.5])
    parts.append(geo); names += ["aspetto", "centroide_y", "centroide_x"]
    return np.concatenate(parts), names


def ink_vector(mask: np.ndarray, skel: np.ndarray, gray: np.ndarray
               ) -> tuple[np.ndarray, list[str]]:
    """Blocco spessore, pressione e densita'."""
    g = gray.astype(np.float64) / 255.0
    ink = g[mask] if mask.any() else np.array([0.0])
    n_cc = ndimage.label(mask)[1]
    v = np.array([
        mask.mean(),                                       # frazione di inchiostro
        skel.mean(),                                       # lunghezza del tratto
        mask.sum() / max(skel.sum(), 1),                   # spessore medio
        ink.mean(),                                        # pressione
        ink.std(),                                         # variabilita' della pressione
        float(n_cc),                                       # componenti connesse
    ])
    return v, ["frazione_inchiostro", "lunghezza_scheletro", "spessore",
               "pressione", "pressione_sd", "componenti"]


def compute_all(verbose: bool = True) -> dict:
    """Feature per tutte le 2640 immagini. Nessuna statistica globale.

    Ogni numero e' calcolato sulla singola immagine: niente qui dipende da
    quali firme stanno in training, quindi non c'e' niente da stimare sul
    solo training e niente che possa trasportare informazione fra gli split.
    Lo scaler, che invece una statistica globale la stima, sta nel modello.
    """
    gray = np.load(PROC / "images_gray.npy")
    binr = np.load(PROC / "images_bin.npy")
    skel = np.load(PROC / "images_skel.npy")
    n = len(binr)

    shape_rows, ink_rows, hog_fine, masks_c, shifts = [], [], [], [], []
    shape_names = ink_names = None
    for i in range(n):
        m = binr[i] > 127
        sk = skel[i] > 127
        m_c, d = center_on_centroid(m)
        shifts.append(d)
        s, shape_names = shape_vector(m_c, m)
        k, ink_names = ink_vector(m, sk, gray[i])
        shape_rows.append(s); ink_rows.append(k)
        hog_fine.append(hog(m_c.astype(np.float32), **HOG_FINE).astype(np.float32))
        masks_c.append(m_c)
        if verbose and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n}")

    masks_c = np.stack(masks_c)
    lost = (binr > 127).sum(axis=(1, 2)) - masks_c.sum(axis=(1, 2))
    assert (lost == 0).all(), f"il margine non basta: {int((lost > 0).sum())} firme perdono inchiostro"
    return {
        "shape": np.stack(shape_rows).astype(np.float32),
        "ink": np.stack(ink_rows).astype(np.float32),
        "hog_fine": np.stack(hog_fine),
        "masks_c": masks_c,
        "shape_names": np.array(shape_names),
        "ink_names": np.array(ink_names),
        # spostamento applicato e inchiostro perso uscendo dal bordo: servono
        # a dichiarare in relazione quanto costa l'allineamento
        "shifts": np.array(shifts, dtype=np.int16),
    }


def load(recompute: bool = False) -> dict:
    """Carica dalla cache, o calcola e salva.

    Le maschere centrate e le mappe di distanza non vanno su disco (quasi un
    gigabyte): si ricostruiscono in memoria, in pochi secondi, con
    `with_pair_maps`, solo quando servono le misure di coppia.
    """
    if CACHE.exists() and not recompute:
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    F = compute_all()
    np.savez_compressed(CACHE, **{k: v for k, v in F.items() if k != "masks_c"})
    return F


def with_pair_maps(F: dict) -> dict:
    """Aggiunge maschere centrate e trasformata di distanza, se mancano."""
    if "edt" in F:
        return F
    if "masks_c" not in F:
        binr = np.load(PROC / "images_bin.npy")
        F["masks_c"] = np.stack([center_on_centroid(b > 127)[0] for b in binr])
    F["edt"] = np.stack([ndimage.distance_transform_edt(~m).astype(np.float32)
                         for m in F["masks_c"]])
    return F


# --------------------------------------------------------------------------
# HOG compresso
# --------------------------------------------------------------------------

# Il primo tentativo di Fase 4 usava le 648 colonne di HOG cosi' com'erano.
# Standardizzate, pesano nel kernel RBF piu' di cento volte le 6 colonne di
# spessore e pressione, e le annegano: in CV sui firmatari aggiungere la forma
# ABBASSAVA l'AUC rispetto al solo spessore (0,878 contro 0,893). Ridotte a 32
# componenti principali l'AUC sale a 0,903. Vedi results/fase4-svm.md.
HOG_PCA = 32


def compact(F: dict, train_images: list[int], n_components: int = HOG_PCA) -> dict:
    """Copia di F con le colonne HOG del blocco forma sostituite dalla PCA.

    La PCA e' stimata SOLO sulle immagini dei firmatari di training: e' una
    statistica globale, come lo scaler, e vale la stessa regola. Non usa
    etichette. Il chiamante passa gli indici del training del fold o del fit finale.
    """
    from sklearn.decomposition import PCA
    names = [str(n) for n in F["shape_names"]]
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_")]
    keep = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    H = F["shape"][:, hog_cols]
    pca = PCA(n_components, random_state=0).fit(H[sorted(train_images)])
    Z = pca.transform(H).astype(np.float32)
    G = dict(F)
    G["shape"] = np.concatenate([F["shape"][:, keep], Z], axis=1)
    G["shape_names"] = np.array([names[i] for i in keep] +
                                [f"hog_pc_{k}" for k in range(n_components)])
    G["hog_pca_varianza"] = float(pca.explained_variance_ratio_.sum())
    return G


# --------------------------------------------------------------------------
# feature di coppia
# --------------------------------------------------------------------------

PAIR_NAMES = ["chamfer", "iou", "hog_coseno"]

# Gruppi usati da ablation e importanze. Ogni nome di colonna del vettore di
# coppia appartiene a esattamente un gruppo.
def group_of(name: str) -> str:
    if name.startswith("hog_") and name != "hog_coseno":
        return "hog"
    if name.startswith("prof_") or name.startswith("nu") or name in (
            "aspetto", "centroide_y", "centroide_x"):
        return "geometria"
    if name in PAIR_NAMES:
        return "coppia"
    return "spessore_pressione"


def block_of(name: str) -> str:
    return "spessore_pressione" if group_of(name) == "spessore_pressione" else "forma"


def pair_similarities(F: dict, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Chamfer, IoU e coseno di HOG fine, sulle immagini centrate.

    Sono somiglianze: alto = simile. Chamfer e' negato per questo.
    """
    F = with_pair_maps(F)
    out = np.empty((len(a), 3), dtype=np.float32)
    M, E, Hf = F["masks_c"], F["edt"], F["hog_fine"]
    norms = np.linalg.norm(Hf, axis=1)
    for k, (i, j) in enumerate(zip(a, b)):
        x, y = M[i], M[j]
        if x.any() and y.any():
            out[k, 0] = -(E[j][x].mean() + E[i][y].mean()) / 2.0
        else:
            out[k, 0] = -1e3
        u = np.logical_or(x, y).sum()
        out[k, 1] = np.logical_and(x, y).sum() / u if u else 0.0
        n = norms[i] * norms[j]
        out[k, 2] = Hf[i] @ Hf[j] / n if n else 0.0
    return out


def pair_matrix(F: dict, a, b, block: str = "entrambe") -> tuple[np.ndarray, list[str]]:
    """Vettore di coppia: |f_a - f_b| dei blocchi scelti, piu' le somiglianze.

    `block` e' 'forma', 'spessore_pressione' o 'entrambe'. Le somiglianze di
    coppia sono misure di forma e vanno solo con i blocchi che la includono.
    """
    a, b = np.asarray(a), np.asarray(b)
    parts, names = [], []
    if block in ("forma", "entrambe"):
        parts.append(np.abs(F["shape"][a] - F["shape"][b]))
        names += [str(n) for n in F["shape_names"]]
        parts.append(pair_similarities(F, a, b))
        names += PAIR_NAMES
    if block in ("spessore_pressione", "entrambe"):
        parts.append(np.abs(F["ink"][a] - F["ink"][b]))
        names += [str(n) for n in F["ink_names"]]
    return np.concatenate(parts, axis=1), names


if __name__ == "__main__":
    F = load(recompute=True)
    print(f"forma: {F['shape'].shape}  spessore/pressione: {F['ink'].shape}  "
          f"hog fine: {F['hog_fine'].shape}")
    sh = np.abs(F["shifts"])
    print(f"spostamento per centrare: mediana dy={np.median(sh[:,0]):.0f} dx={np.median(sh[:,1]):.0f} px, "
          f"massimo dy={sh[:,0].max()} dx={sh[:,1].max()} (margine {PAD_Y} e {PAD_X}); "
          f"inchiostro perso: zero, verificato")
    print(f"salvato {CACHE}")
