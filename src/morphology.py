"""Binary morphology and Otsu thresholding with NumPy only."""
from __future__ import annotations

import numpy as np


def _shifted_stack(mask: np.ndarray, selem: np.ndarray, fill: bool):
    """Yield the image shifted by every 'on' offset of the structuring element.

    Out-of-image pixels take the value `fill`. Using True for erosion and False
    for dilation means the border never erodes or grows an object by itself,
    which is OpenCV's default behaviour.
    """
    sh, sw = selem.shape
    ry, rx = sh // 2, sw // 2
    p = np.pad(mask, ((ry, ry), (rx, rx)), mode="constant", constant_values=fill)
    h, w = mask.shape
    for i, j in zip(*np.nonzero(selem)):
        yield p[i:i + h, j:j + w]


def binary_erode(mask: np.ndarray, selem: np.ndarray) -> np.ndarray:
    """A pixel stays on only if every pixel under the structuring element is on."""
    mask = np.asarray(mask, bool)
    out = np.ones_like(mask)
    for s in _shifted_stack(mask, np.asarray(selem, bool), fill=True):
        out &= s
    return out


def binary_dilate(mask: np.ndarray, selem: np.ndarray) -> np.ndarray:
    """A pixel turns on if any pixel under the structuring element is on.

    For symmetric elements (squares, discs) this equals the textbook definition;
    for asymmetric ones the textbook reflects the element first.
    """
    mask = np.asarray(mask, bool)
    out = np.zeros_like(mask)
    for s in _shifted_stack(mask, np.asarray(selem, bool)[::-1, ::-1], fill=False):
        out |= s
    return out


def binary_open(mask, selem):
    """Erode then dilate: removes specks smaller than the element, keeps shapes."""
    return binary_dilate(binary_erode(mask, selem), selem)


def binary_close(mask, selem):
    """Dilate then erode: fills holes and gaps smaller than the element."""
    return binary_erode(binary_dilate(mask, selem), selem)


def disk(radius: int) -> np.ndarray:
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return (x**2 + y**2) <= radius**2


def otsu_threshold(image: np.ndarray) -> int:
    """Otsu (1979) for uint8 images: the t that maximises between-class variance.

    Splitting the histogram at t gives class weights w0, w1 and means mu0, mu1;
    sigma_b^2(t) = w0 * w1 * (mu0 - mu1)^2. Maximising it is the same as
    minimising the within-class variance, but needs only cumulative sums.
    Foreground is image > t.
    """
    img = np.asarray(image)
    if img.dtype != np.uint8:
        raise ValueError("otsu_threshold expects a uint8 image")
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    levels = np.arange(256)
    w0 = np.cumsum(p)                 # weight of class 0 = pixels <= t
    w1 = 1.0 - w0
    cum_mean = np.cumsum(p * levels)
    mu_total = cum_mean[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = cum_mean / w0
        mu1 = (mu_total - cum_mean) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between = np.nan_to_num(between, nan=0.0, posinf=0.0)
    return int(np.argmax(between))


def subtract_background(image: np.ndarray, sigma: float) -> np.ndarray:
    """Remove slowly varying illumination: image - (heavily blurred image) + 128.

    A Gaussian much wider than the objects keeps only the lighting trend, so the
    difference is flat apart from the objects. Shifted to 128 and clipped so it
    is uint8 again and can go to otsu_threshold.
    """
    from filters import gaussian_blur  # local import: filters does not need morphology
    img = np.asarray(image, dtype=np.float64)
    out = img - gaussian_blur(img, sigma) + 128.0
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
