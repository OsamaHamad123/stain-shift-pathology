"""Stain colour deconvolution (Ruifrok & Johnston 2001) and Macenko normalisation (2009).

Model (Beer-Lambert): light passing through stained tissue is absorbed
exponentially, so for every pixel

    I = I0 * exp(-C @ M)          OD = -ln(I / I0) = C @ M

where M has one row per stain (its optical-density colour, a unit 3-vector) and
C holds the amount of each stain in that pixel. In OD space the stains mix
linearly, so separating them is a linear solve.
"""
from __future__ import annotations

import numpy as np

# Ruifrok & Johnston's stain vectors (rows: haematoxylin, eosin, DAB), the same
# rounded values scikit-image uses.
RUIFROK_HED = np.array([[0.65, 0.70, 0.29],
                        [0.07, 0.99, 0.11],
                        [0.27, 0.57, 0.78]])

# A common H&E reference (Macenko-style) used as the normalisation target.
REFERENCE_HE = np.array([[0.5626, 0.7201, 0.4062],
                         [0.2159, 0.8012, 0.5581]])
REFERENCE_MAX_C = np.array([1.9705, 1.0308])


def unit_rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def rgb_to_od(rgb: np.ndarray, i0: float = 255.0, eps: float = 1.0) -> np.ndarray:
    """Optical density per channel. `eps` avoids log(0) on black pixels."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return -np.log(np.maximum(rgb, eps) / i0)


def od_to_rgb(od: np.ndarray, i0: float = 255.0) -> np.ndarray:
    return np.clip(i0 * np.exp(-od), 0, 255).astype(np.uint8)


def color_deconvolution(rgb: np.ndarray, stains: np.ndarray = RUIFROK_HED,
                        i0: float = 255.0, eps: float = 1.0) -> np.ndarray:
    """Return stain concentrations, shape (H, W, 3), one channel per stain row.

    With three stains M is 3x3 and invertible: C = OD @ inv(M).
    """
    od = rgb_to_od(rgb, i0, eps)
    return od @ np.linalg.inv(stains)


def concentrations_to_rgb(conc: np.ndarray, stains: np.ndarray, i0: float = 255.0) -> np.ndarray:
    """Render an image from concentrations (H, W, k) and a k x 3 stain matrix."""
    return od_to_rgb(conc @ stains, i0)


def macenko_stain_matrix(rgb: np.ndarray, i0: float = 240.0, beta: float = 0.15,
                         alpha: float = 1.0) -> np.ndarray:
    """Estimate the 2 x 3 H&E stain matrix of one image (rows: H, E; unit norm).

    1. Convert to OD and drop near-transparent pixels (OD < beta in any channel):
       background carries no stain information.
    2. The OD vectors of stained pixels lie close to the plane spanned by the two
       stain vectors; the top two eigenvectors of their covariance span it.
    3. Project onto that plane and take the angle of every pixel. The two stains
       are the extreme directions; robust extremes are the alpha and
       100 - alpha percentiles of the angle.
    4. Haematoxylin is the vector with the larger red OD (it absorbs red more).
    """
    od = rgb_to_od(rgb.reshape(-1, 3), i0).reshape(-1, 3)
    od = od[np.all(od > beta, axis=1)]
    if len(od) < 10:
        raise ValueError("too few stained pixels to estimate stain vectors")
    _, vecs = np.linalg.eigh(np.cov(od.T))   # eigenvalues ascending
    plane = vecs[:, 1:3]                      # the two largest
    plane *= np.sign(plane.sum(axis=0))       # eigenvectors have arbitrary sign
    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.array([v1, v2]) if v1[0] > v2[0] else np.array([v2, v1])
    he *= np.sign(he.sum(axis=1, keepdims=True))  # OD is non-negative
    return unit_rows(he)


def stain_concentrations(rgb: np.ndarray, he: np.ndarray, i0: float = 240.0) -> np.ndarray:
    """Least-squares concentrations (H*W, 2) given a 2 x 3 stain matrix.

    Two stains, three channels: overdetermined, so solve OD ~= C @ he in the
    least-squares sense.
    """
    od = rgb_to_od(rgb.reshape(-1, 3), i0)
    # Same least-squares solution as np.linalg.lstsq(he.T, od.T), via the 3x2
    # pseudo-inverse, without lstsq's large work arrays on millions of pixels.
    return od @ np.linalg.pinv(he)


def macenko_normalize(rgb: np.ndarray, target_he: np.ndarray = REFERENCE_HE,
                      target_max_c: np.ndarray = REFERENCE_MAX_C, i0: float = 240.0,
                      beta: float = 0.15, alpha: float = 1.0) -> np.ndarray:
    """Re-render `rgb` with the target's stain colours and stain intensity.

    Concentrations are scaled so their 99th percentile matches the target's,
    then rendered with the target stain matrix.
    """
    he = macenko_stain_matrix(rgb, i0, beta, alpha)
    c = stain_concentrations(rgb, he, i0)
    max_c = np.percentile(c, 99, axis=0)
    if np.any(max_c < 1e-3):
        # Almost no stain (e.g. empty background): scaling would blow up noise.
        raise ValueError("too little stain to normalise")
    c = c * (np.asarray(target_max_c) / max_c)
    out = i0 * np.exp(-(c @ unit_rows(target_he)))
    return np.clip(out, 0, 255).reshape(rgb.shape).astype(np.uint8)


def fit_target(rgb: np.ndarray, i0: float = 240.0, beta: float = 0.15, alpha: float = 1.0):
    """Stain matrix and 99th-percentile concentrations of a reference image."""
    he = macenko_stain_matrix(rgb, i0, beta, alpha)
    c = stain_concentrations(rgb, he, i0)
    return he, np.percentile(c, 99, axis=0)


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Angle between two vectors in degrees (to compare estimated stain vectors)."""
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


# ---------- Reinhard colour transfer (Reinhard et al. 2001) ----------
# A simpler baseline than Macenko: it knows nothing about stains. It moves the
# image to a decorrelated colour space (l-alpha-beta) and matches the mean and
# standard deviation of each channel to the target image.

_RGB2LMS = np.array([[0.3811, 0.5783, 0.0402],
                     [0.1967, 0.7244, 0.0782],
                     [0.0241, 0.1288, 0.8444]])
_LOG_LMS2LAB = np.diag([1 / np.sqrt(3), 1 / np.sqrt(6), 1 / np.sqrt(2)]) @ np.array(
    [[1, 1, 1], [1, 1, -2], [1, -1, 0]], dtype=np.float64)


def rgb_to_lab_reinhard(rgb: np.ndarray) -> np.ndarray:
    """RGB (0-255) -> LMS cone space -> log10 -> l-alpha-beta."""
    rgb = np.maximum(np.asarray(rgb, dtype=np.float64), 1.0)   # log needs > 0
    lms = rgb @ _RGB2LMS.T
    return np.log10(lms) @ _LOG_LMS2LAB.T


def lab_reinhard_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Exact inverse of rgb_to_lab_reinhard (matrix inverses, then 10**x)."""
    lms = 10.0 ** (lab @ np.linalg.inv(_LOG_LMS2LAB).T)
    return lms @ np.linalg.inv(_RGB2LMS).T


def reinhard_stats(rgb: np.ndarray):
    lab = rgb_to_lab_reinhard(rgb).reshape(-1, 3)
    return lab.mean(axis=0), lab.std(axis=0)


def reinhard_normalize(rgb: np.ndarray, target_mean: np.ndarray, target_std: np.ndarray) -> np.ndarray:
    """Shift and scale each l-alpha-beta channel to the target's mean and std."""
    lab = rgb_to_lab_reinhard(rgb)
    mean = lab.reshape(-1, 3).mean(axis=0)
    std = lab.reshape(-1, 3).std(axis=0)
    out = (lab - mean) / np.maximum(std, 1e-8) * target_std + target_mean
    return np.clip(np.rint(lab_reinhard_to_rgb(out)), 0, 255).astype(np.uint8)
