"""Estrae gli embedding del ResNet-18 congelato in quattro varianti di ingresso.

    python -m src.pipeline.extract_resnet
"""
from __future__ import annotations

import numpy as np

from src.data.manifest import load_images
from src.features.alignment import PAD_X, PAD_Y
from src.features.resnet import (EMBEDDINGS_PATH, center_mask_and_gray, embed, extraction_device,
                                 frozen_resnet18)


def main() -> None:
    device = extraction_device()
    print(f"device: {device}")
    binary, gray = load_images("bin"), load_images("gray")
    print(f"images: {len(binary)}   centering canvas {PAD_Y * 2 + 128}x{PAD_X * 2 + 256}")

    masks, grays = center_mask_and_gray(binary, gray)
    sources = {"bin": masks.astype(np.float32), "gray": grays.astype(np.float32) / 255.0}

    net = frozen_resnet18(device)
    print(f"frozen ResNet-18, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters\n")

    embeddings = {}
    for name, images in sources.items():
        for suffix, resize in (("nativo", False), ("224", True)):
            key = f"{name}_{suffix}"
            embeddings[key] = embed(images, resize, net, device)
            constant = int((embeddings[key].std(axis=0) == 0).sum())
            print(f"  {key:12s} {embeddings[key].shape}  constant dimensions: {constant}/512")

    np.savez_compressed(EMBEDDINGS_PATH, **embeddings)
    print(f"\nwrote {EMBEDDINGS_PATH}  ({EMBEDDINGS_PATH.stat().st_size / 1e6:.1f} MB, not versioned)")


if __name__ == "__main__":
    main()
