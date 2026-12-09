"""Stain-normalise whole arrays of tiles with targets fitted on training tiles.

Arms: "none" (raw tiles), "macenko", "reinhard", "hedaug" (raw tiles at
test time; the model was trained with random stain augmentation instead) and
"robust" (raw tiles; trained with stain-colour, blur and JPEG augmentation). Tiles where Macenko cannot
estimate stains (mostly fat or empty background) are left unchanged and counted.
"""
from __future__ import annotations

import numpy as np

import stain

ARMS = ("none", "macenko", "reinhard", "hedaug", "robust")


def fit_targets(train_tiles: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Pool n random training tiles and fit both normalisers' targets on them."""
    rng = np.random.default_rng(seed)
    pool = train_tiles[rng.choice(len(train_tiles), n, replace=False)]
    pixels = pool.reshape(1, -1, 3)
    he = stain.macenko_stain_matrix(pixels)
    max_c = np.percentile(stain.stain_concentrations(pixels, he), 99, axis=0)
    mean, std = stain.reinhard_stats(pixels)
    return {"macenko_he": he, "macenko_max_c": max_c, "reinhard_mean": mean, "reinhard_std": std}


def normalize(tiles: np.ndarray, arm: str, targets: dict, inplace: bool = False):
    """Returns (normalised tiles, number of tiles left unchanged).

    inplace=True overwrites `tiles` tile by tile, which saves a second copy of
    the 1.1 GB training set in memory.
    """
    if arm in ("none", "hedaug", "robust"):
        return tiles, 0
    out, failed = (tiles if inplace else np.empty_like(tiles)), 0
    for i, t in enumerate(tiles):
        if arm == "macenko":
            try:
                out[i] = stain.macenko_normalize(t, targets["macenko_he"], targets["macenko_max_c"])
            except ValueError:
                out[i] = t
                failed += 1
        elif arm == "reinhard":
            out[i] = stain.reinhard_normalize(t, targets["reinhard_mean"], targets["reinhard_std"])
        else:
            raise ValueError(arm)
    return out, failed
