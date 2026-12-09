"""Embedding di una ResNet-18 pre-addestrata su ImageNet e congelata: 512 valori per immagine."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.config import PROCESSED_DIR
from src.features.alignment import PAD_X, PAD_Y, center_on_centroid, shift_zero

EMBEDDINGS_PATH = PROCESSED_DIR / "resnet.npz"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 64
VARIANTS = ("bin_nativo", "bin_224", "gray_nativo", "gray_224")   # chiavi del file npz


def extraction_device() -> torch.device:
    """MPS o CPU, come nell'estrazione da cui vengono gli embedding pubblicati."""
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def center_mask_and_gray(binary: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maschere centrate e grigi spostati della stessa quantita': stessa geometria per i due ingressi."""
    masks, grays = [], []
    for i in range(len(binary)):
        centered, (dy, dx) = center_on_centroid(binary[i] > 127)
        masks.append(centered)
        padded = np.pad(gray[i], ((PAD_Y, PAD_Y), (PAD_X, PAD_X)))
        grays.append(shift_zero(padded, dy, dx))
    return np.stack(masks), np.stack(grays)


def frozen_resnet18(device: torch.device) -> torch.nn.Module:
    """ResNet-18 senza testa di classificazione, senza gradienti."""
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(device)


def prepare_batch(batch: np.ndarray, resize: bool, device: torch.device) -> torch.Tensor:
    """Array 2D in [0, 1] -> tensore a 3 canali con la normalizzazione di ImageNet."""
    x = torch.from_numpy(batch).to(device).float().unsqueeze(1)
    if resize:
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    x = x.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def embed(images: np.ndarray, resize: bool, net: torch.nn.Module,
          device: torch.device) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(images), BATCH_SIZE):
            out.append(net(prepare_batch(images[i:i + BATCH_SIZE], resize, device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)
