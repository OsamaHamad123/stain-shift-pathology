"""Simulated stain and scanner shifts applied to batches of RGB uint8 tiles.

Three kinds, each at three severities (1 = mild, 3 = strong):
- stain: another lab's staining (stain vectors rotated, more stain), through
  the Beer-Lambert model of synthetic.stain_shift;
- blur:  an out-of-focus scanner (Gaussian blur);
- jpeg:  stronger compression when slides are stored or sent;
- noise: sensor noise (Gaussian, fixed seed). No arm sees noise in training,
  so it is a held-out check that a robustness gain is not just memorising
  the other three shift families.
Blur, JPEG and noise are outside the stain model, so they do not favour stain
normalisation.
"""
from __future__ import annotations

import cv2
import numpy as np

import synthetic

LEVELS = {
    "stain": [(5.0, 1.1), (10.0, 1.3), (15.0, 1.5)],   # (degrees, stain amount factor)
    "blur": [0.6, 1.0, 1.5],                            # Gaussian sigma in pixels
    "jpeg": [50, 25, 10],                               # JPEG quality (lower = worse)
    "noise": [4, 8, 16],                                # Gaussian noise sigma (0-255 scale)
}


def stain(tiles: np.ndarray, level: int):
    """Returns (shifted tiles, number of tiles left unchanged because their
    stains could not be estimated)."""
    degrees, scale = LEVELS["stain"][level - 1]
    out, failed = np.empty_like(tiles), 0
    for i, t in enumerate(tiles):
        try:
            out[i] = synthetic.stain_shift(t, degrees, scale)
        except ValueError:
            out[i] = t
            failed += 1
    return out, failed


def blur(tiles: np.ndarray, level: int):
    # cv2.GaussianBlur matches filters.gaussian_blur to 1e-13 (see tests) and is
    # much faster for 7,000 tiles.
    sigma = LEVELS["blur"][level - 1]
    out = np.stack([cv2.GaussianBlur(t, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
                    for t in tiles])
    return out, 0


def jpeg(tiles: np.ndarray, level: int):
    quality = LEVELS["jpeg"][level - 1]
    out = np.empty_like(tiles)
    for i, t in enumerate(tiles):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(t, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, quality])
        assert ok
        out[i] = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out, 0


def noise(tiles: np.ndarray, level: int):
    sigma = LEVELS["noise"][level - 1]
    rng = np.random.default_rng(1000 + level)
    out = tiles.astype(np.float32) + rng.normal(0, sigma, tiles.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), 0


SHIFTS = {"stain": stain, "blur": blur, "jpeg": jpeg, "noise": noise}


def conditions():
    """All test conditions: clean plus every shift at every level."""
    yield "clean", 0
    for name in SHIFTS:
        for level in (1, 2, 3):
            yield name, level


def apply(tiles: np.ndarray, name: str, level: int):
    if name == "clean":
        return tiles, 0
    return SHIFTS[name](tiles, level)
