"""Make one figure per week-1 operation and record how closely each from-scratch
version matches the library version. Writes results/figures/*.png and
results/week1_checks.json.

Run: python src/week1_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage import color, data, feature

import edges
import filters as f
import fourier
import histogram
import morphology as mo
import stain
import synthetic

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"   # validated categorical slots 1 and 2
checks: dict = {}


def psnr(a, b):
    mse = np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)
    return float(10 * np.log10(255.0**2 / mse))


def show(ax, img, title, cmap="gray", **kw):
    ax.imshow(img, cmap=cmap, **kw)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)


def fig_filters(cam):
    rng = np.random.default_rng(0)
    noisy = f.add_salt_and_pepper(cam, 0.05, rng)
    gauss = np.clip(f.gaussian_blur(noisy, 1.5), 0, 255)
    med = f.median_filter(noisy, 3)
    checks["gaussian_blur_max_abs_diff_vs_cv2"] = float(np.abs(
        f.gaussian_blur(cam.astype(float), 1.5)
        - cv2.GaussianBlur(cam.astype(float), (0, 0), 1.5, borderType=cv2.BORDER_REFLECT_101)).max())
    checks["median3_pixels_different_from_cv2"] = int((med != cv2.medianBlur(noisy, 3)).sum())
    checks["psnr_db"] = {"noisy": psnr(noisy, cam), "gaussian_sigma1.5": psnr(gauss, cam),
                         "median_3x3": psnr(med, cam)}
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
    show(ax[0], cam, "original")
    show(ax[1], noisy, f"5% salt & pepper  ({checks['psnr_db']['noisy']:.1f} dB)")
    show(ax[2], gauss, f"Gaussian σ=1.5  ({checks['psnr_db']['gaussian_sigma1.5']:.1f} dB)")
    show(ax[3], med, f"median 3×3  ({checks['psnr_db']['median_3x3']:.1f} dB)")
    save(fig, "01_filters.png")


def fig_edges(cam):
    img = cam / 255.0
    _, _, mag, _ = edges.sobel(f.gaussian_blur(img, 1.5))
    ours = edges.canny(img, sigma=1.5, low=0.05, high=0.15)
    ref = feature.canny(img, sigma=1.5, low_threshold=0.05, high_threshold=0.15)
    near = lambda m: mo.binary_dilate(m, np.ones((3, 3), bool))
    checks["canny_vs_skimage"] = {
        "exact_pixel_agreement_of_edge_union": float((ours & ref).sum() / (ours | ref).sum()),
        "precision_within_1px": float((ours & near(ref)).sum() / ours.sum()),
        "recall_within_1px": float((ref & near(ours)).sum() / ref.sum()),
    }
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7))
    show(ax[0], mag, "Sobel magnitude (σ=1.5)")
    show(ax[1], ours, f"our Canny ({int(ours.sum())} px)")
    show(ax[2], ref, f"skimage Canny ({int(ref.sum())} px)")
    save(fig, "02_edges.png")


def fig_fourier(cam):
    img = cam.astype(float)
    y, x = np.mgrid[0:512, 0:512]
    period = 0.0 + 40 * np.sin(2 * np.pi * (24 * x + 32 * y) / 512)  # diagonal stripes
    noisy = img + period
    notch = fourier.notch_reject(img.shape, [(32 / 512, 24 / 512)], radius=3 / 512)
    clean = fourier.apply_filter(noisy, notch)
    checks["fft2_max_abs_diff_vs_numpy"] = float(np.abs(fourier.fft2(img) - np.fft.fft2(img)).max())
    checks["fft2_relative_diff_vs_numpy"] = float(
        np.abs(fourier.fft2(img) - np.fft.fft2(img)).max() / np.abs(np.fft.fft2(img)).max())
    checks["psnr_db"]["periodic_noise"] = psnr(np.clip(noisy, 0, 255), cam)
    checks["psnr_db"]["after_notch"] = psnr(np.clip(clean, 0, 255), cam)
    ideal = fourier.apply_filter(img, fourier.ideal_lowpass(img.shape, 0.05))
    gauss = fourier.apply_filter(img, fourier.gaussian_lowpass(img.shape, 3.0))
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7.2))
    show(ax[0, 0], np.clip(noisy, 0, 255), f"periodic noise ({checks['psnr_db']['periodic_noise']:.1f} dB)")
    show(ax[0, 1], fourier.log_magnitude(noisy), "log |F|: the stripes are two peaks (circled)")
    for sy, sx in ((32, 24), (-32, -24)):  # DC sits at (256, 256) after fftshift
        ax[0, 1].add_patch(plt.Circle((256 + sx, 256 + sy), 14, fill=False, ec=ORANGE, lw=2))
    show(ax[0, 2], np.clip(clean, 0, 255), f"notch filtered ({checks['psnr_db']['after_notch']:.1f} dB)")
    show(ax[1, 0], fourier.log_magnitude(img), "log |F| of original")
    show(ax[1, 1], ideal, "ideal low-pass 0.05 c/px: ringing")
    show(ax[1, 2], gauss, "Gaussian low-pass (σ=3 px): no ringing")
    save(fig, "03_fourier.png")


def fig_histogram(cam):
    low = (80 + cam.astype(float) * 70 / 255).astype(np.uint8)   # squeeze into [80, 150]
    eq = histogram.equalize_hist(low)
    checks["equalize_pixels_different_from_cv2"] = int((eq != cv2.equalizeHist(low)).sum())
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    show(ax[0], low, "low contrast", vmin=0, vmax=255)
    show(ax[1], eq, "equalised", vmin=0, vmax=255)
    levels = np.arange(256)
    for img, c, lab in ((low, BLUE, "before"), (eq, ORANGE, "after")):
        cdf = np.cumsum(histogram.histogram(img)) / img.size
        ax[2].plot(levels, cdf, color=c, lw=2, label=lab)
    ax[2].set_xlabel("grey level")
    ax[2].set_ylabel("cumulative fraction of pixels")
    ax[2].set_title("CDF: equalised one is close to a straight line", fontsize=9)
    ax[2].legend(frameon=False, fontsize=8)
    ax[2].spines[["top", "right"]].set_visible(False)
    ax[2].grid(alpha=0.25)
    save(fig, "04_histogram.png")


def fig_otsu(coins):
    t = mo.otsu_threshold(coins)
    t_cv, _ = cv2.threshold(coins, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n = lambda m: int(ndimage.label(m)[1])
    clean = lambda m: mo.binary_close(mo.binary_open(m, mo.disk(2)), mo.disk(3))
    mask = coins > t
    opened = mo.binary_open(mask, mo.disk(2))
    closed = clean(mask)
    # Fix for uneven lighting: subtract a wide Gaussian blur, then Otsu again.
    # The image has 24 coins; sigma is swept and all results are reported.
    sweep = {}
    for sigma in (10, 15, 25, 40, 60):
        flat = mo.subtract_background(coins, sigma)
        sweep[sigma] = n(clean(flat > mo.otsu_threshold(flat)))
    flat = mo.subtract_background(coins, 40)
    t_flat = mo.otsu_threshold(flat)
    fixed = clean(flat > t_flat)
    checks["otsu"] = {"ours": t, "cv2": int(t_cv),
                      "components_raw": n(mask), "components_after_open": n(opened),
                      "components_after_open_close": n(closed),
                      "background_subtracted_components_by_sigma": sweep,
                      "true_number_of_coins": 24}
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.4))
    show(ax[0, 0], coins, "coins (24): background brighter at the top")
    show(ax[0, 1], mask, f"global Otsu t={t}: {n(mask)} components")
    show(ax[0, 2], opened, f"opening (disk 2): {n(opened)}")
    show(ax[0, 3], closed, f"+ closing (disk 3): {n(closed)}")
    show(ax[1, 0], f.gaussian_blur(coins.astype(float), 40), "background = blur σ=40")
    show(ax[1, 1], flat, "image − background")
    show(ax[1, 2], fixed, f"Otsu + open + close: {n(fixed)} components")
    labels, _ = ndimage.label(fixed)
    show(ax[1, 3], labels, "each component in its own colour", cmap="nipy_spectral")
    save(fig, "05_otsu_morphology.png")


def fig_deconvolution():
    ihc = data.immunohistochemistry()
    ours = stain.color_deconvolution(ihc, stain.RUIFROK_HED, i0=255.0, eps=255.0 * 1e-6)
    ours_sk = np.maximum(ours / -np.log(1e-6), 0)
    ref = color.rgb2hed(ihc)
    checks["deconvolution_max_abs_diff_vs_skimage_rgb2hed"] = float(np.abs(ours_sk - ref).max())
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.6))
    show(ax[0, 0], ihc, "IHC sample (skimage.data)")
    names = ["haematoxylin", "eosin (absent in IHC)", "DAB"]
    for i in range(3):
        # Shared, outlier-robust display range per stain so both rows compare.
        vmax = max(np.percentile(ref[..., i], 99.5), 1e-6)
        show(ax[0, i + 1], ours_sk[..., i], f"ours: {names[i]}", cmap="magma", vmin=0, vmax=vmax)
        show(ax[1, i + 1], ref[..., i], f"skimage rgb2hed: {names[i]}", cmap="magma", vmin=0, vmax=vmax)
    # Re-render each stain alone in its own colour, the usual way to view it.
    m = stain.unit_rows(stain.RUIFROK_HED)
    h_only = np.zeros_like(ours)
    h_only[..., 0] = ours[..., 0]
    show(ax[1, 0], stain.concentrations_to_rgb(np.maximum(h_only, 0), m), "haematoxylin re-rendered")
    save(fig, "06_colour_deconvolution.png")


def fig_macenko():
    true = synthetic.TRUE_HE
    tissue = synthetic.concentration_maps(256, np.random.default_rng(10))
    rng = np.random.default_rng(11)
    truth = synthetic.render(tissue, true, rng=rng)
    shifted_he = synthetic.shifted_stains(true, 10)
    source = synthetic.render(tissue * 1.3, shifted_he, rng=rng)
    reference = synthetic.render(synthetic.concentration_maps(256, np.random.default_rng(12)), true, rng=rng)
    target_he, target_max = stain.fit_target(reference)
    normed = stain.macenko_normalize(source, target_he, target_max)
    est_src = stain.macenko_stain_matrix(source)
    mae = lambda a: float(np.abs(a.astype(float) - truth).mean())
    checks["macenko_synthetic"] = {
        "true_vs_shifted_angle_deg": [stain.angle_deg(true[i], shifted_he[i]) for i in range(2)],
        "estimated_vs_true_angle_deg_reference": [stain.angle_deg(target_he[i], true[i]) for i in range(2)],
        "estimated_vs_shifted_angle_deg_source": [stain.angle_deg(est_src[i], shifted_he[i]) for i in range(2)],
        "mean_abs_rgb_error_vs_truth_before": mae(source),
        "mean_abs_rgb_error_vs_truth_after": mae(normed),
    }
    m = checks["macenko_synthetic"]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    show(ax[0], reference, "reference (target stains)")
    show(ax[1], source, f"source: other 'lab' (error {m['mean_abs_rgb_error_vs_truth_before']:.1f})")
    show(ax[2], normed, f"Macenko normalised (error {m['mean_abs_rgb_error_vs_truth_after']:.1f})")
    show(ax[3], truth, "ground truth: same tissue, target stains")
    save(fig, "07_macenko.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    cam, coins = data.camera(), data.coins()
    fig_filters(cam)
    fig_edges(cam)
    fig_fourier(cam)
    fig_histogram(cam)
    fig_otsu(coins)
    fig_deconvolution()
    fig_macenko()
    out = ROOT / "results" / "week1_checks.json"
    out.write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
