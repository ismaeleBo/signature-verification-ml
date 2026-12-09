"""Immagini e coppie per la CNN a due rami — Fase 5.

L'INGRESSO E' LA MASCHERA BINARIA CENTRATA, NON QUELLA DELLA FASE 1
Il piano indicava 1 x 128 x 256, l'uscita della Fase 1. In Fase 4 abbiamo
poi deciso (decisione 7 del contesto) di centrare ogni maschera sul
centroide dell'inchiostro, su una tela 192 x 384 che non taglia il tratto:
centrare ogni immagine equivale ad allineare ogni coppia. La CNN vede quindi
la stessa immagine che vedono HOG e le feature della Fase 4, prodotta dalla
stessa funzione `features.center_on_centroid`. Cosi' il confronto con la
Random Forest cambia il modello, non l'ingresso.

Perche' la binaria e non il grigio o lo scheletro: il grigio porta ancora
la sessione di scansione (0,729 contro 0,501 nell'artifact check della
Fase 1, e da 7 a 14 punti in piu' nel predire l'etichetta da una firma sola
nel confronto col ResNet); lo scheletro butta lo spessore del tratto, che e'
informazione vera su chi scrive.

Convenzione: inchiostro 1, carta 0. Lo zero-padding delle convoluzioni
equivale quindi ad aggiungere carta.

COPPIE
Si riusano le funzioni della Fase 2. In training le coppie si ricampionano
a ogni epoca dai pool di `all_training_pairs`; in validation l'unita' e' la
decisione, espansa nei confronti query-riferimento da `decisions_to_pairs`.

SELEZIONE DELL'EPOCA SUI FIRMATARI DI TRAINING
`sottoinsieme` restringe lo split a un gruppo di firmatari di training. Serve
a scegliere l'epoca su firmatari tenuti da parte DENTRO il training, invece
che su validation: vedi `src/train.py`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import features as fe
from src.pairs import Pair

PROC = Path("data/processed")
SPLIT = Path("data/splits/split_seed42.json")
CACHE = PROC / "maschere_centrate.npy"


def carica_split(path: Path = SPLIT) -> dict:
    return json.loads(Path(path).read_text())


def maschere_centrate(ricalcola: bool = False) -> np.ndarray:
    """Tutte le 2.640 maschere binarie centrate, (N, 192, 384) uint8 in {0, 1}.

    Calcolate una volta e messe in cache (fuori da git, come tutto
    `data/processed`). Nessuna statistica globale: ogni maschera dipende
    solo dalla propria immagine, quindi la cache non trasporta informazione
    fra gli insiemi.
    """
    if CACHE.exists() and not ricalcola:
        return np.load(CACHE)
    binr = np.load(PROC / "images_bin.npy")
    out = np.stack([fe.center_on_centroid(b > 127)[0] for b in binr]).astype(np.uint8)
    # nessuna firma perde inchiostro uscendo dalla tela: e' la ragione della tela 192x384
    assert ((binr > 127).sum(axis=(1, 2)) == out.sum(axis=(1, 2))).all()
    np.save(CACHE, out)
    return out


def sottoinsieme(split: dict, firmatari: list[int]) -> dict:
    """Lo split ristretto ad alcuni firmatari di TRAINING.

    `all_training_pairs` legge solo `train_images`, quindi basta filtrare
    quella chiave per generare coppie che non escono dal gruppo.
    """
    tenuti = {str(s) for s in firmatari}
    assert tenuti <= set(split["train_images"]), "solo firmatari di training"
    return {"train_images": {s: v for s, v in split["train_images"].items() if s in tenuti}}


def firmatari_interni(split: dict, n: int, seed: int) -> tuple[list[int], list[int]]:
    """Divide i firmatari di training in (addestramento, selezione dell'epoca)."""
    firmatari = sorted(int(s) for s in split["train_images"])
    rng = np.random.default_rng(seed)
    scelti = sorted(int(s) for s in rng.choice(firmatari, size=n, replace=False))
    resto = [s for s in firmatari if s not in scelti]
    return resto, scelti


def indici(coppie: list[Pair]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, etichetta) come array, nell'ordine delle coppie."""
    return (np.array([p.a for p in coppie]), np.array([p.b for p in coppie]),
            np.array([p.label for p in coppie], dtype=np.float32))
