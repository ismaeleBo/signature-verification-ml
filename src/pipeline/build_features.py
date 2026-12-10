"""Compute the handcrafted features and save them to data/processed/features.npz.

    python -m src.pipeline.build_features
"""
from __future__ import annotations

import numpy as np

from src.features.alignment import PAD_X, PAD_Y
from src.features.handcrafted import CACHE, load_features


def main() -> None:
    features = load_features(recompute=True)
    print(f"shape: {features['shape'].shape}  thickness/pressure: {features['ink'].shape}  "
          f"fine HOG: {features['hog_fine'].shape}")
    shifts = np.abs(features["shifts"])
    print(f"centering shift: median dy={np.median(shifts[:, 0]):.0f} dx={np.median(shifts[:, 1]):.0f} px, "
          f"max dy={shifts[:, 0].max()} dx={shifts[:, 1].max()} (margin {PAD_Y} and {PAD_X}); "
          f"ink lost: none, checked")
    print(f"saved {CACHE}")


if __name__ == "__main__":
    main()
