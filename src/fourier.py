"""2-D discrete Fourier transform and frequency-domain filters.

fft1d is a from-scratch radix-2 Cooley-Tukey FFT; dft_matrix is the slow O(N^2)
definition used to check it. The 2-D transform is separable: a 1-D FFT along
every row, then along every column.
"""
from __future__ import annotations

import numpy as np


def dft_matrix(n: int) -> np.ndarray:
    """F[k, m] = exp(-2 pi i k m / n). The DFT of x is F @ x (no normalisation)."""
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n)


def fft1d(x: np.ndarray) -> np.ndarray:
    """Radix-2 FFT along the last axis; the length must be a power of two.

    Split into even and odd samples, transform each half recursively, then
    combine with twiddle factors: X[k] = E[k] + w^k O[k], X[k + n/2] = E[k] - w^k O[k].
    Cost O(n log n) instead of O(n^2).
    """
    x = np.asarray(x, dtype=np.complex128)
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError("length must be a power of two")
    if n == 1:
        return x.copy()
    even = fft1d(x[..., 0::2])
    odd = fft1d(x[..., 1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddle, even - twiddle], axis=-1)


def fft2(image: np.ndarray) -> np.ndarray:
    """2-D FFT = 1-D FFT of every row, then of every column."""
    rows = fft1d(np.asarray(image, dtype=np.complex128))
    return fft1d(rows.swapaxes(-1, -2)).swapaxes(-1, -2)


def ifft2(spectrum: np.ndarray) -> np.ndarray:
    """Inverse via the conjugate trick: ifft(X) = conj(fft(conj(X))) / N."""
    s = np.asarray(spectrum, dtype=np.complex128)
    return np.conj(fft2(np.conj(s))) / s.size


def frequency_grid(shape) -> np.ndarray:
    """Distance of every frequency bin from DC in cycles per pixel, in the
    unshifted FFT layout (DC at [0, 0])."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return np.sqrt(fy**2 + fx**2)


def ideal_lowpass(shape, cutoff: float) -> np.ndarray:
    """1 inside radius `cutoff` (cycles/pixel), 0 outside. The sharp edge causes
    ringing in the image (the Gibbs effect), which the figure shows."""
    return (frequency_grid(shape) <= cutoff).astype(np.float64)


def gaussian_lowpass(shape, sigma_spatial: float) -> np.ndarray:
    """Transfer function of a spatial Gaussian of std `sigma_spatial` pixels.

    The Fourier transform of a Gaussian is a Gaussian: H(f) = exp(-2 pi^2 sigma^2 f^2),
    so blurring in space equals multiplying by H in frequency.
    """
    d = frequency_grid(shape)
    return np.exp(-2 * np.pi**2 * sigma_spatial**2 * d**2)


def butterworth_highpass(shape, cutoff: float, order: int = 2) -> np.ndarray:
    d = frequency_grid(shape)
    with np.errstate(divide="ignore"):
        h = 1.0 / (1.0 + (cutoff / d) ** (2 * order))
    h[d == 0] = 0.0
    return h


def notch_reject(shape, centres, radius: float) -> np.ndarray:
    """Zero small discs around given (fy, fx) frequencies and their mirror images
    (a real image has a conjugate-symmetric spectrum, so both must go)."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    h = np.ones(shape)
    for cy, cx in centres:
        for sy, sx in ((cy, cx), (-cy, -cx)):
            h[np.sqrt((fy - sy) ** 2 + (fx - sx) ** 2) <= radius] = 0.0
    return h


def apply_filter(image: np.ndarray, transfer: np.ndarray, use_numpy: bool = False) -> np.ndarray:
    """Multiply the spectrum by `transfer` and transform back (real part).

    Multiplying spectra = circular convolution in space, so borders wrap around.
    """
    if use_numpy:
        return np.real(np.fft.ifft2(np.fft.fft2(image) * transfer))
    return np.real(ifft2(fft2(image) * transfer))


def log_magnitude(image: np.ndarray) -> np.ndarray:
    """log(1 + |F|) with DC moved to the centre, for display."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))
