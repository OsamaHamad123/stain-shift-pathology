"""Sobel gradients and the Canny edge detector, written with NumPy only."""
from __future__ import annotations

import numpy as np

from filters import correlate2d, gaussian_blur
from morphology import binary_dilate

# Written as correlation kernels (the form OpenCV applies). Smoothing [1, 2, 1]
# across the derivative [-1, 0, 1] makes Sobel less sensitive to noise than a
# plain difference.
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def sobel(image: np.ndarray, pad_mode: str = "reflect"):
    """Return (gx, gy, magnitude, angle in radians in (-pi, pi])."""
    img = np.asarray(image, dtype=np.float64)
    gx = correlate2d(img, SOBEL_X, pad_mode)
    gy = correlate2d(img, SOBEL_Y, pad_mode)
    return gx, gy, np.hypot(gx, gy), np.arctan2(gy, gx)


def non_max_suppression(mag: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Keep a pixel only if it is the maximum along its gradient direction.

    The direction is rounded to one of four (0, 45, 90, 135 degrees) and the pixel
    is compared with its two neighbours along that line. This thins thick
    gradient ridges to one-pixel-wide edges.
    """
    h, w = mag.shape
    p = np.pad(mag, 1, mode="constant")
    deg = (np.rad2deg(angle) + 180.0) % 180.0  # direction modulo 180
    # Offsets (dy, dx) of the neighbour along the gradient for each sector.
    # y grows downwards in images, so a 45-degree gradient points to (+1, +1).
    sectors = [
        ((deg < 22.5) | (deg >= 157.5), (0, 1)),
        ((deg >= 22.5) & (deg < 67.5), (1, 1)),
        ((deg >= 67.5) & (deg < 112.5), (1, 0)),
        ((deg >= 112.5) & (deg < 157.5), (1, -1)),
    ]
    out = np.zeros_like(mag)
    for mask, (dy, dx) in sectors:
        n1 = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        n2 = p[1 - dy:1 - dy + h, 1 - dx:1 - dx + w]
        keep = mask & (mag >= n1) & (mag >= n2)
        out[keep] = mag[keep]
    return out


def hysteresis(thin: np.ndarray, low: float, high: float) -> np.ndarray:
    """Strong pixels (> high) are edges; weak ones (> low) survive only if they
    connect to a strong one through other weak pixels (8-connectivity).

    Implemented as repeated dilation of the edge set inside the weak mask,
    until nothing changes (a flood fill).
    """
    weak = thin > low
    edges = thin > high
    while True:
        grown = binary_dilate(edges, np.ones((3, 3), bool)) & weak
        if np.array_equal(grown, edges):
            return edges
        edges = grown


def canny(image: np.ndarray, sigma: float = 1.0, low: float = 0.1, high: float = 0.2) -> np.ndarray:
    """Canny (1986): blur -> gradient -> non-max suppression -> hysteresis.

    `low` and `high` are absolute thresholds on the Sobel magnitude of an image
    scaled to [0, 1].
    """
    img = np.asarray(image, dtype=np.float64)
    if img.max() > 1.0:
        img = img / 255.0
    smooth = gaussian_blur(img, sigma)
    _, _, mag, ang = sobel(smooth)
    thin = non_max_suppression(mag, ang)
    return hysteresis(thin, low, high)
