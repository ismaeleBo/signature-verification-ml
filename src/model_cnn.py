"""La CNN a due rami — Fase 5.

L'ARCHITETTURA E' QUELLA DEL PIANO, SENZA VARIANTI
  ramo   tre blocchi convolutivi 3x3 con 32, 64, 128 canali, ReLU,
         max pooling dopo i primi due, AdaptiveAvgPool2d(1) -> 128 numeri
  testa  |f_a - f_b| -> Linear(128, 128) -> ReLU -> dropout -> Linear(128, 1)
Il piano chiede di analizzarne bene una invece di provarne venti, e questa
e' quella scritta prima di vedere i dati. Le uniche scelte non scritte nel
piano sono il padding (1, cosi' la mappa non si restringe ai bordi) e la
probabilita' di dropout (0,5, il valore di riferimento).

PESI CONDIVISI
Lo stesso ramo si applica alle due immagini. Le due firme passano insieme in
un solo batch di 2B immagini: e' piu' veloce e fa vedere al ramo esattamente
lo stesso calcolo per a e per b.

SIMMETRIA PER COSTRUZIONE
|f_a - f_b| non cambia scambiando a e b, quindi rete(a, b) == rete(b, a).
`train.controllo_simmetria` lo verifica: se fallisse ci sarebbe un bug.

Il logit e' grezzo: la loss e' BCEWithLogitsLoss, la sigmoide si applica solo
in predizione. Logit alto = stessa mano.
"""
from __future__ import annotations

import torch
from torch import nn

CANALI = (32, 64, 128)
DROPOUT = 0.5


class Ramo(nn.Module):
    """Da una maschera 1 x H x W a un vettore di 128 numeri."""

    def __init__(self) -> None:
        super().__init__()
        c1, c2, c3 = CANALI
        self.strati = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.strati(x)


class ReteDueRami(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ramo = Ramo()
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
