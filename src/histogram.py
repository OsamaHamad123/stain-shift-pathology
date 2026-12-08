"""Histogram equalisation (global) with NumPy only."""
from __future__ import annotations

import numpy as np


def histogram(image: np.ndarray, bins: int = 256) -> np.ndarray:
    return np.bincount(np.asarray(image, np.uint8).ravel(), minlength=bins)


def equalize_hist(image: np.ndarray) -> np.ndarray:
    """Map grey levels through the normalised cumulative histogram (CDF).

    The CDF is the fraction of pixels at or below each level, so mapping through
    it spreads the levels so that the output histogram is roughly flat.
    Same rounding as cv2.equalizeHist: the darkest present level maps to 0 and
    the brightest to 255.
    """
    img = np.asarray(image)
    if img.dtype != np.uint8:
        raise ValueError("equalize_hist expects a uint8 image")
    hist = histogram(img)
    cdf = np.cumsum(hist)
    total = cdf[-1]
    cdf_min = cdf[np.nonzero(hist)[0][0]]  # count at the first non-empty level
    if total == cdf_min:                   # constant image: nothing to stretch
        return img.copy()
    scale = 255.0 / (total - cdf_min)
    lut = np.clip(np.rint((cdf - cdf_min) * scale), 0, 255).astype(np.uint8)
    return lut[img]
