"""Feature esplicite per singola firma, in due blocchi, e loro cache.

Blocco "forma": HOG grossolano, profili di proiezione e momenti normalizzati
(descrivono come e' distribuito l'inchiostro, non quanto), geometria del
riquadro. Blocco "spessore e pressione": quantita' di inchiostro, lunghezza
dello scheletro, spessore, intensita' dentro il tratto, componenti connesse.
I nomi delle colonne compaiono nei CSV e restano in italiano.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import hog
from skimage.measure import moments_central, moments_normalized

from src.config import PROCESSED_DIR
from src.features.alignment import center_on_centroid

CACHE = PROCESSED_DIR / "features.npz"

# HOG fine: solo per il coseno di coppia (9.108 valori sulla tela 192x384).
# Su una maschera binaria il gradiente prende solo 4 direzioni: vedi
# results/hog-orientazioni.md.
HOG_FINE = dict(orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), feature_vector=True)
# HOG grossolano: entra nel vettore, 6 x 12 celle x 9 orientazioni = 648 valori.
HOG_COARSE = dict(orientations=9, pixels_per_cell=(32, 32),
                  cells_per_block=(1, 1), feature_vector=True)
HOG_PCA_COMPONENTS = 32

N_ROW_BINS = 16      # profilo orizzontale: 192 righe -> 16 fasce da 12
N_COL_BINS = 32      # profilo verticale: 384 colonne -> 32 fasce da 12


def _profile(mask: np.ndarray, axis: int, bins: int) -> np.ndarray:
    profile = mask.sum(axis=axis).astype(np.float64)
    profile = profile.reshape(bins, -1).sum(axis=1)
    total = profile.sum()
    return profile / total if total else profile


def _moments(mask: np.ndarray) -> np.ndarray:
    """Momenti centrali normalizzati di ordine 2 e 3: 7 valori."""
    nu = moments_normalized(moments_central(mask.astype(np.float64), order=3), order=3)
    return np.array([nu[2, 0], nu[1, 1], nu[0, 2], nu[3, 0], nu[2, 1], nu[1, 2], nu[0, 3]])


def shape_vector(centered: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Blocco forma: HOG, profili e momenti sulla maschera centrata, geometria su quella originale."""
    names, parts = [], []

    h = hog(centered.astype(np.float32), **HOG_COARSE)
    parts.append(h)
    names += [f"hog_{i}" for i in range(h.size)]

    rows = _profile(centered, axis=1, bins=N_ROW_BINS)
    cols = _profile(centered, axis=0, bins=N_COL_BINS)
    parts += [rows, cols]
    names += [f"prof_riga_{i}" for i in range(rows.size)]
    names += [f"prof_col_{i}" for i in range(cols.size)]

    parts.append(_moments(centered))
    names += ["nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"]

    ys, xs = np.nonzero(mask)
    if ys.size:
        box_h, box_w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        cy, cx = ndimage.center_of_mass(mask)
        geometry = np.array([box_w / box_h,              # rapporto d'aspetto
                             (cy - ys.min()) / box_h,    # centroide nel riquadro
                             (cx - xs.min()) / box_w])
    else:
        geometry = np.array([0.0, 0.5, 0.5])
    parts.append(geometry)
    names += ["aspetto", "centroide_y", "centroide_x"]
    return np.concatenate(parts), names


def ink_vector(mask: np.ndarray, skeleton: np.ndarray, gray: np.ndarray
               ) -> tuple[np.ndarray, list[str]]:
    """Blocco spessore e pressione."""
    intensity = gray.astype(np.float64) / 255.0
    ink = intensity[mask] if mask.any() else np.array([0.0])
    n_components = ndimage.label(mask)[1]
    values = np.array([
        mask.mean(),                                # frazione di inchiostro
        skeleton.mean(),                            # lunghezza del tratto
        mask.sum() / max(skeleton.sum(), 1),        # spessore medio
        ink.mean(),                                 # pressione
        ink.std(),                                  # variabilita' della pressione
        float(n_components),
    ])
    return values, ["frazione_inchiostro", "lunghezza_scheletro", "spessore",
                    "pressione", "pressione_sd", "componenti"]


def compute_all(verbose: bool = True) -> dict:
    """Feature delle 2.640 immagini; nessuna statistica globale, quindi niente da stimare sul training."""
    gray = np.load(PROCESSED_DIR / "images_gray.npy")
    binary = np.load(PROCESSED_DIR / "images_bin.npy")
    skeleton = np.load(PROCESSED_DIR / "images_skel.npy")
    n = len(binary)

    shape_rows, ink_rows, hog_fine, centered_all, shifts = [], [], [], [], []
    shape_names = ink_names = None
    for i in range(n):
        mask = binary[i] > 127
        skel = skeleton[i] > 127
        centered, shift = center_on_centroid(mask)
        shifts.append(shift)
        shape, shape_names = shape_vector(centered, mask)
        ink, ink_names = ink_vector(mask, skel, gray[i])
        shape_rows.append(shape)
        ink_rows.append(ink)
        hog_fine.append(hog(centered.astype(np.float32), **HOG_FINE).astype(np.float32))
        centered_all.append(centered)
        if verbose and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n}")

    centered_all = np.stack(centered_all)
    lost = (binary > 127).sum(axis=(1, 2)) - centered_all.sum(axis=(1, 2))
    assert (lost == 0).all(), f"margin too small: {int((lost > 0).sum())} signatures lose ink"
    return {
        "shape": np.stack(shape_rows).astype(np.float32),
        "ink": np.stack(ink_rows).astype(np.float32),
        "hog_fine": np.stack(hog_fine),
        "masks_c": centered_all,
        "shape_names": np.array(shape_names),
        "ink_names": np.array(ink_names),
        "shifts": np.array(shifts, dtype=np.int16),
    }


def load_features(recompute: bool = False) -> dict:
    """Dalla cache, oppure calcola e salva. Maschere e mappe di distanza restano in memoria."""
    if CACHE.exists() and not recompute:
        cached = np.load(CACHE)
        return {k: cached[k] for k in cached.files}
    features = compute_all()
    np.savez_compressed(CACHE, **{k: v for k, v in features.items() if k != "masks_c"})
    return features


def add_pair_maps(features: dict) -> dict:
    """Aggiunge maschere centrate e trasformata di distanza, se mancano."""
    if "edt" in features:
        return features
    if "masks_c" not in features:
        binary = np.load(PROCESSED_DIR / "images_bin.npy")
        features["masks_c"] = np.stack([center_on_centroid(b > 127)[0] for b in binary])
    features["edt"] = np.stack([ndimage.distance_transform_edt(~m).astype(np.float32)
                                for m in features["masks_c"]])
    return features


def compress_hog(features: dict, train_images, n_components: int = HOG_PCA_COMPONENTS) -> dict:
    """Copia con le colonne HOG sostituite da una PCA stimata solo su `train_images`."""
    from sklearn.decomposition import PCA
    names = [str(n) for n in features["shape_names"]]
    hog_cols = [i for i, n in enumerate(names) if n.startswith("hog_")]
    other_cols = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    hog_values = features["shape"][:, hog_cols]
    pca = PCA(n_components, random_state=0).fit(hog_values[sorted(train_images)])
    projected = pca.transform(hog_values).astype(np.float32)
    out = dict(features)
    out["shape"] = np.concatenate([features["shape"][:, other_cols], projected], axis=1)
    out["shape_names"] = np.array([names[i] for i in other_cols] +
                                  [f"hog_pc_{k}" for k in range(n_components)])
    out["hog_pca_explained_variance"] = float(pca.explained_variance_ratio_.sum())
    return out
