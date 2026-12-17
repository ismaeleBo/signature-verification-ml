"""Embeddings from a frozen ResNet-18 pretrained on ImageNet: 512 values per image."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.config import PROCESSED_DIR
from src.features.alignment import PAD_X, PAD_Y, center_on_centroid, shift_zero
from src.legacy import RESNET_VARIANTS

EMBEDDINGS_PATH = PROCESSED_DIR / "resnet.npz"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 64
VARIANTS = ("bin_native", "bin_224", "gray_native", "gray_224")   # keys of the npz file


def load_embeddings() -> dict[str, np.ndarray]:
    """Embeddings by variant; caches written before the English translation are accepted."""
    with np.load(EMBEDDINGS_PATH) as cache:
        return {RESNET_VARIANTS.get(k, k): cache[k] for k in cache.files}


def extraction_device() -> torch.device:
    """MPS if available, otherwise CPU; never CUDA."""
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def center_mask_and_gray(binary: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centered masks and grays shifted by the same amount: same geometry for both inputs."""
    masks, grays = [], []
    for i in range(len(binary)):
        centered, (dy, dx) = center_on_centroid(binary[i] > 127)
        masks.append(centered)
        padded = np.pad(gray[i], ((PAD_Y, PAD_Y), (PAD_X, PAD_X)))
        grays.append(shift_zero(padded, dy, dx))
    return np.stack(masks), np.stack(grays)


def frozen_resnet18(device: torch.device) -> torch.nn.Module:
    """ResNet-18 without the classification head and without gradients."""
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(device)


def prepare_batch(batch: np.ndarray, resize: bool, device: torch.device) -> torch.Tensor:
    """2D arrays in [0, 1] -> 3-channel tensor with ImageNet normalization."""
    images = torch.from_numpy(batch).to(device).float().unsqueeze(1)
    if resize:
        images = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    images = images.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (images - mean) / std


def embed(images: np.ndarray, resize: bool, net: torch.nn.Module,
          device: torch.device) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(images), BATCH_SIZE):
            out.append(net(prepare_batch(images[i:i + BATCH_SIZE], resize, device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)
