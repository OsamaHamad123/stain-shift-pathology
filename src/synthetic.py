"""Synthetic H&E-like tiles with known stain vectors and concentrations.

Real slides have no ground-truth stain amounts, so a generator lets the tests
check that deconvolution and Macenko recover what was put in. It is a toy:
nuclei are blurred ellipses, stroma is smooth noise, lumens are empty.
"""
from __future__ import annotations

import numpy as np

from filters import gaussian_blur
from stain import REFERENCE_HE, unit_rows

# "True" stains of a synthetic tile: the Macenko reference H&E vectors, which
# were measured on real slides. (Ruifrok's eosin row has almost no red optical
# density, so pure-eosin pixels fall under Macenko's background cut-off.)
TRUE_HE = unit_rows(REFERENCE_HE)


def concentration_maps(size: int, rng: np.random.Generator, n_nuclei: int = 40):
    """Return (H, W, 2) haematoxylin and eosin concentrations."""
    yy, xx = np.mgrid[0:size, 0:size]
    h = np.zeros((size, size))
    nucleus = np.zeros((size, size), bool)
    for _ in range(n_nuclei):
        cy, cx = rng.uniform(0, size, 2)
        ry, rx = rng.uniform(3, 8, 2)
        inside = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        h[inside] = rng.uniform(0.8, 1.4)
        nucleus |= inside
    h = gaussian_blur(h, 1.0) + 0.05
    e = gaussian_blur(rng.random((size, size)), 6.0)
    e = 0.2 + 0.8 * (e - e.min()) / (e.max() - e.min())
    e[nucleus] *= 0.3                          # nuclei displace eosin-rich cytoplasm
    lumen = gaussian_blur(rng.random((size, size)), 12.0)
    empty = lumen > np.percentile(lumen, 85)   # ~15% empty space
    h[empty] *= 0.05
    e[empty] *= 0.05
    return np.stack([h, e], axis=-1)


def render(conc: np.ndarray, he: np.ndarray, i0: float = 240.0, noise: float = 2.0,
           rng: np.random.Generator | None = None) -> np.ndarray:
    """Beer-Lambert rendering I = I0 exp(-C @ M) plus Gaussian sensor noise."""
    img = i0 * np.exp(-(conc @ he))
    if noise and rng is not None:
        img = img + rng.normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def rotate_towards(v: np.ndarray, w: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate unit vector v by `degrees` in the plane it shares with w."""
    v = v / np.linalg.norm(v)
    u = w - np.dot(w, v) * v
    u /= np.linalg.norm(u)
    t = np.radians(degrees)
    return np.cos(t) * v + np.sin(t) * u


def shifted_stains(he: np.ndarray, degrees: float = 8.0) -> np.ndarray:
    """A different 'lab': rotate H towards blue and E towards red."""
    h = rotate_towards(he[0], np.array([0.9, 0.4, 0.1]), degrees)
    e = rotate_towards(he[1], np.array([0.1, 0.8, 0.6]), degrees)
    return unit_rows(np.array([h, e]))


def stain_shift(rgb: np.ndarray, degrees: float = 10.0, scale: float = 1.3,
                i0: float = 240.0) -> np.ndarray:
    """Re-render a real H&E tile as if stained in another lab.

    Estimate its stain vectors (Macenko) and amounts, rotate the vectors by
    `degrees`, multiply the amounts by `scale`, render again (Beer-Lambert).
    """
    from stain import macenko_stain_matrix, stain_concentrations
    he = macenko_stain_matrix(rgb, i0)
    c = stain_concentrations(rgb, he, i0)
    out = i0 * np.exp(-(c * scale) @ shifted_stains(he, degrees))
    return np.clip(np.rint(out), 0, 255).reshape(rgb.shape).astype(np.uint8)
