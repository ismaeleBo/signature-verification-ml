"""Embedding di un ResNet-18 congelato, come estrattore di feature.

Proposta 1 di docs/contesto-progetto.md. La domanda a cui risponde e' una
sola: la nostra rappresentazione scritta a mano — HOG sulla maschera
centrata — e' il collo di bottiglia della Fase 4, oppure no?

L'analisi delle importanze di Fase 4 ha misurato che HOG dentro il vettore
conta quasi niente (calo di AUC 0,017 per la SVM, 0,004 per la Random
Forest) mentre il COSENO di coppia di HOG e' la feature piu' usata dalla RF.
Lo stesso descrittore, passato in due modi diversi, una volta e' inutile e
una volta e' la cosa piu' importante: il limite e' nel modo di confrontare,
non nelle feature. Prima di spendere la Fase 5 su una rete addestrata da
zero, conviene sapere se il problema e' il descrittore.

NIENTE ADDESTRAMENTO
La rete e' pre-addestrata su ImageNet e i pesi non si toccano: si prende
l'uscita del global average pooling, 512 valori per immagine. Non e' un
modello nostro e non impara niente sulle firme, il che e' esattamente il
punto: se descrittori appresi su fotografie di oggetti battono il nostro
HOG, allora la rappresentazione e' il collo di bottiglia.

PERCHE' QUATTRO VARIANTI
La scelta dell'ingresso non e' ovvia e non volevamo deciderla a intuito:
  bin_nativo   maschera binaria centrata, tela 192x384, come la vede HOG
  bin_224      la stessa, riscalata a 224x224, la scala di ImageNet
  gray_nativo  grigio normalizzato, centrato con lo STESSO spostamento
  gray_224     lo stesso, riscalato

Le varianti `bin_*` sono quelle a parita' con HOG: vedono esattamente la
stessa immagine, quindi una loro differenza e' attribuibile al descrittore.
Le `gray_*` danno alla rete piu' informazione di quanta ne abbia HOG, percio'
un loro vantaggio NON si puo' attribuire al descrittore: vanno lette come
"quanto si perde binarizzando", non come un confronto fra descrittori.

Il centraggio e' quello di src/features.py, con lo stesso spostamento per le
due rappresentazioni, cosi' la geometria e' identica a quella di HOG. La
regola 6 del piano — preprocessing identico per tutti i modelli — vale anche
qui: non si rilegge nessun PNG e non si cambia la catena di Fase 1.

Le feature NON dipendono dallo split: la rete e' fissa e non stima niente sui
dati. Lo scaler e la PCA, che invece stimano, restano nel modello e si
calcolano dentro i fold, come in Fase 4.

Uso:
    python -m src.resnet_features
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF
from torchvision.models import resnet18, ResNet18_Weights

from src import features as fe

PROC = Path("data/processed")
OUT = PROC / "resnet.npz"

# normalizzazione di ImageNet: i pesi sono stati addestrati con questa
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BATCH = 64
VARIANTI = ("bin_nativo", "bin_224", "gray_nativo", "gray_224")


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def centra(binr: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maschere centrate e grigi centrati con lo STESSO spostamento.

    Usa `center_on_centroid` di features.py sulla maschera, e riapplica al
    grigio lo spostamento che quella ha calcolato: le due rappresentazioni
    finiscono sulla stessa tela con la stessa geometria, quindi un confronto
    fra loro non mescola l'allineamento.
    """
    masks, grays = [], []
    for i in range(len(binr)):
        m_c, (dy, dx) = fe.center_on_centroid(binr[i] > 127)
        masks.append(m_c)
        g = np.pad(gray[i], ((fe.PAD_Y, fe.PAD_Y), (fe.PAD_X, fe.PAD_X)))
        grays.append(fe.shift_zero(g, dy, dx))
    return np.stack(masks), np.stack(grays)


def estrattore(dev: torch.device) -> torch.nn.Module:
    """ResNet-18 pre-addestrato, senza la testa di classificazione."""
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()          # uscita = 512 valori del pooling
    net.eval()
    for p in net.parameters():            # congelato: nessun gradiente
        p.requires_grad_(False)
    return net.to(dev)


def prepara(batch: np.ndarray, resize: bool, dev: torch.device) -> torch.Tensor:
    """Da array 2D in [0,1] a tensore 3 canali normalizzato come ImageNet."""
    x = torch.from_numpy(batch).to(dev).float().unsqueeze(1)   # N,1,H,W
    if resize:
        x = TF.interpolate(x, size=(224, 224), mode="bilinear",
                           align_corners=False, antialias=True)
    x = x.repeat(1, 3, 1, 1)                                   # N,3,H,W
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


def embedding(images: np.ndarray, resize: bool, net: torch.nn.Module,
              dev: torch.device) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(images), BATCH):
            z = net(prepara(images[i:i + BATCH], resize, dev))
            out.append(z.float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main() -> None:
    dev = device()
    print(f"dispositivo: {dev}")
    binr = np.load(PROC / "images_bin.npy")
    gray = np.load(PROC / "images_gray.npy")
    print(f"immagini: {len(binr)}   centraggio sulla tela {fe.PAD_Y * 2 + 128}"
          f"x{fe.PAD_X * 2 + 256}")

    masks, grays = centra(binr, gray)
    # stessa scala per le due rappresentazioni: [0,1]
    fonti = {"bin": masks.astype(np.float32),
             "gray": (grays.astype(np.float32) / 255.0)}

    net = estrattore(dev)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"ResNet-18 congelato, {n_par / 1e6:.1f} M parametri, nessun gradiente\n")

    emb = {}
    for nome, arr in fonti.items():
        for suff, resize in (("nativo", False), ("224", True)):
            k = f"{nome}_{suff}"
            emb[k] = embedding(arr, resize, net, dev)
            z = emb[k]
            morte = int((z.std(axis=0) == 0).sum())
            print(f"  {k:12s} {z.shape}  dimensioni costanti: {morte}/512")

    np.savez_compressed(OUT, **emb)
    print(f"\nscritto {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB, non versionato)")


if __name__ == "__main__":
    main()
