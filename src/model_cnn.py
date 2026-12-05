"""La CNN a due rami — Fase 5.

L'ARCHITETTURA E' QUELLA DEL PIANO, PIU' UNA CORREZIONE MISURATA
  ramo   tre blocchi convolutivi 3x3 con 32, 64, 128 canali, ReLU,
         max pooling dopo i primi due, media globale -> 128 numeri
  testa  |f_a - f_b| -> Linear(128, 128) -> ReLU -> dropout -> Linear(128, 1)
Il piano chiede di analizzarne bene una invece di provarne venti, e questa
e' quella scritta prima di vedere i dati. Le uniche scelte non scritte nel
piano sono il padding (1, cosi' la mappa non si restringe ai bordi) e la
probabilita' di dropout (0,5, il valore di riferimento).

DUE TENTATIVI, E PERCHE'
  1. senza normalizzazione, esattamente come nel piano (`batchnorm=False`).
     Dopo l'addestramento 59 dei 128 canali dell'ultimo strato non si
     attivano piu' su nessuna immagine di training: sono "ReLU morte", un canale che
     esce sempre zero non riceve gradiente e non torna in vita. La rete
     perde meta' della sua capacita' e la loss di training si ferma.
  2. BatchNorm fra ogni convoluzione e la sua ReLU (`batchnorm=True`, il
     default). E' la correzione standard di quel difetto, ed e' l'unica
     modifica. La convoluzione perde il bias, che la BatchNorm rende
     ridondante.
Il percorso completo e i numeri sono in results/fase5-cnn.md.

PESI CONDIVISI
Lo stesso ramo si applica alle due immagini. Le due firme passano insieme in
un solo batch di 2B immagini: e' piu' veloce e fa vedere al ramo esattamente
lo stesso calcolo per a e per b. Con la BatchNorm conta anche per un altro
motivo: le statistiche del batch sono stimate sulle 2B immagini insieme, e
non cambiano scambiando a e b.

SIMMETRIA PER COSTRUZIONE
|f_a - f_b| non cambia scambiando a e b, quindi rete(a, b) == rete(b, a).
`train.controllo_simmetria` lo verifica: se fallisse ci sarebbe un bug.

LA MEDIA GLOBALE AL POSTO DI AdaptiveAvgPool2d(1)
Fanno lo stesso calcolo, e su MPS e sulla CPU danno gli stessi bit, in avanti
e all'indietro (verificato il 2026-12-05: i numeri del Mac non cambiano). Ma
su CUDA il gradiente di AdaptiveAvgPool2d somma in un ordine che cambia fra
un'esecuzione e l'altra, e due addestramenti con lo stesso seed divergono.
La media sugli assi ha un gradiente ripetibile. Nessuno dei due ha parametri,
quindi i checkpoint salvati prima del cambio si caricano lo stesso.

Il logit e' grezzo: la loss e' BCEWithLogitsLoss, la sigmoide si applica solo
in predizione. Logit alto = stessa mano.
"""
from __future__ import annotations

import torch
from torch import nn

CANALI = (32, 64, 128)
DROPOUT = 0.5


def _blocco(c_in: int, c_out: int, batchnorm: bool) -> list[nn.Module]:
    if batchnorm:
        return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]
    return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU()]


class MediaGlobale(nn.Module):
    """Media su altezza e larghezza: (B, C, H, W) -> (B, C)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


class Ramo(nn.Module):
    """Da una maschera 1 x H x W a un vettore di 128 numeri."""

    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__()
        c1, c2, c3 = CANALI
        self.strati = nn.Sequential(
            *_blocco(1, c1, batchnorm), nn.MaxPool2d(2),
            *_blocco(c1, c2, batchnorm), nn.MaxPool2d(2),
            *_blocco(c2, c3, batchnorm),
            MediaGlobale(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.strati(x)


class ReteDueRami(nn.Module):
    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__()
        self.ramo = Ramo(batchnorm)
        d = CANALI[-1]
        self.testa = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(d, 1))

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.ramo(x)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        f = self.ramo(torch.cat([a, b]))          # pesi condivisi: un solo passaggio
        fa, fb = f.split(len(a))
        return self.testa((fa - fb).abs()).squeeze(1)


def n_parametri(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
