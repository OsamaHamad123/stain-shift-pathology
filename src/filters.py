"""Spatial filtering written with NumPy only: convolution, Gaussian and median filters.

Every function works on 2-D float or uint8 arrays (one channel). The tests compare
each one with OpenCV, which is the reference implementation.
"""
from __future__ import annotations

import numpy as np

# np.pad mode names. "reflect" mirrors without repeating the edge pixel
# (dcba|abcd|dcba -> cb|abcd|cb), which is what OpenCV calls BORDER_REFLECT_101.
PAD_MODES = ("reflect", "edge", "constant", "wrap")


def _windows(image: np.ndarray, kh: int, kw: int, pad_mode: str) -> np.ndarray:
    """Return every kh x kw neighbourhood of the image, shape (H, W, kh, kw).

    The image is padded first so the output has the same size as the input.
    sliding_window_view gives views (no copy), so this is cheap in memory.
    """
    if pad_mode not in PAD_MODES:
        raise ValueError(f"pad_mode must be one of {PAD_MODES}")
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode=pad_mode)
    return np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))


def correlate2d(image: np.ndarray, kernel: np.ndarray, pad_mode: str = "reflect") -> np.ndarray:
    """Cross-correlation: out[y, x] = sum_ij kernel[i, j] * image[y + i - r, x + j - r]."""
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel sides must be odd so the output is centred")
    win = _windows(np.asarray(image, dtype=np.float64), kh, kw, pad_mode)
    # Multiply each window by the kernel and sum over the last two axes.
    return np.einsum("yxij,ij->yx", win, kernel)


def convolve2d(image: np.ndarray, kernel: np.ndarray, pad_mode: str = "reflect") -> np.ndarray:
    """True convolution = correlation with the kernel rotated by 180 degrees.

    For symmetric kernels (Gaussian, box) the two are identical; for Sobel the
    flip changes the sign, which is why the convention matters.
    """
    return correlate2d(image, np.asarray(kernel)[::-1, ::-1], pad_mode)


def gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Sampled 1-D Gaussian, normalised to sum to 1.

    Default radius follows OpenCV for float images: ksize = round(sigma * 4 * 2 + 1) | 1,
    i.e. about 4 sigma on each side, which keeps > 99.99% of the mass.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if radius is None:
        ksize = int(round(sigma * 4 * 2 + 1)) | 1
        radius = ksize // 2
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def gaussian_kernel2d(sigma: float, radius: int | None = None) -> np.ndarray:
    """2-D Gaussian as the outer product of two 1-D Gaussians (it is separable)."""
    k = gaussian_kernel1d(sigma, radius)
    return np.outer(k, k)


def gaussian_blur(image: np.ndarray, sigma: float, radius: int | None = None,
                  pad_mode: str = "reflect") -> np.ndarray:
    """Gaussian blur done as two 1-D passes (rows, then columns).

    Separability turns a k*k multiply per pixel into 2k, the reason real
    libraries never run a 2-D Gaussian kernel directly.
    """
    k = gaussian_kernel1d(sigma, radius)
    tmp = correlate2d(image, k[None, :], pad_mode)  # horizontal pass
    return correlate2d(tmp, k[:, None], pad_mode)   # vertical pass


def median_filter(image: np.ndarray, size: int = 3, pad_mode: str = "edge") -> np.ndarray:
    """Median of each size x size window. Non-linear, so it cannot be a convolution.

    Default pad "edge" repeats the border pixel, as cv2.medianBlur does.
    """
    if size % 2 == 0:
        raise ValueError("size must be odd")
    win = _windows(np.asarray(image), size, size, pad_mode)
    out = np.median(win.reshape(*win.shape[:2], -1), axis=-1)
    return out.astype(image.dtype) if np.issubdtype(image.dtype, np.integer) else out


def add_salt_and_pepper(image: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    """Set a fraction `amount` of pixels to 0 or 255 at random (impulse noise)."""
    out = image.copy()
    mask = rng.random(image.shape)
    out[mask < amount / 2] = 0
    out[(mask >= amount / 2) & (mask < amount)] = 255
    return out
