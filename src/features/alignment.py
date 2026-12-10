"""Centering of the masks on the ink centroid, on an enlarged canvas."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Paper margin around the 128x256 image: 192x384 canvas. Enough to keep all the
# ink on CEDAR (largest shift: 32 px vertically, 56 horizontally).
PAD_Y, PAD_X = 32, 64


def shift_zero(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Integer translation that fills with zeros instead of wrapping around."""
    height, width = image.shape
    out = np.zeros_like(image)
    rows_src, rows_dst = ((slice(0, height - dy), slice(dy, height)) if dy >= 0
                          else (slice(-dy, height), slice(0, height + dy)))
    cols_src, cols_dst = ((slice(0, width - dx), slice(dx, width)) if dx >= 0
                          else (slice(-dx, width), slice(0, width + dx)))
    out[rows_dst, cols_dst] = image[rows_src, cols_src]
    return out


def center_on_centroid(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Mask on the enlarged canvas with its centroid at the center, and the shift (dy, dx)."""
    mask = np.pad(mask, ((PAD_Y, PAD_Y), (PAD_X, PAD_X)))
    height, width = mask.shape
    if not mask.any():
        return mask, (0, 0)
    cy, cx = ndimage.center_of_mass(mask)
    dy, dx = int(round(height / 2 - cy)), int(round(width / 2 - cx))
    return shift_zero(mask, dy, dx), (dy, dx)
