"""Each from-scratch operation is checked against OpenCV / scikit-image, plus a
few hand-worked cases. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import color, feature, filters as skfilters

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import edges  # noqa: E402
import filters as f  # noqa: E402
import fourier  # noqa: E402
import histogram  # noqa: E402
import morphology as mo  # noqa: E402
import stain  # noqa: E402
import synthetic  # noqa: E402

RNG = np.random.default_rng(0)
IMG = (RNG.random((64, 80)) * 255).astype(np.uint8)       # random texture
SMOOTH = cv2.GaussianBlur(IMG, (0, 0), 3)                  # some structure


# ---------- convolution and filters ----------

def test_convolution_hand_example():
    image = np.arange(9, dtype=float).reshape(3, 3)
    kernel = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], float)
    # Correlation with this kernel reads the right neighbour; convolution flips
    # the kernel and reads the left neighbour.
    corr = f.correlate2d(image, kernel, "constant")
    conv = f.convolve2d(image, kernel, "constant")
    assert np.array_equal(corr, [[1, 2, 0], [4, 5, 0], [7, 8, 0]])
    assert np.array_equal(conv, [[0, 0, 1], [0, 3, 4], [0, 6, 7]])


def test_correlation_matches_opencv_filter2d():
    kernel = RNG.normal(size=(5, 5))
    ours = f.correlate2d(IMG, kernel, "reflect")
    ref = cv2.filter2D(IMG.astype(np.float64), -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    assert np.allclose(ours, ref, atol=1e-9)


def test_gaussian_kernel_matches_opencv():
    for sigma in (0.8, 1.5, 3.0):
        ours = f.gaussian_kernel1d(sigma)
        ref = cv2.getGaussianKernel(len(ours), sigma, cv2.CV_64F).ravel()
        assert np.allclose(ours, ref, atol=1e-12)


def test_gaussian_blur_matches_opencv_and_is_separable():
    img = IMG.astype(np.float64)
    ours = f.gaussian_blur(img, 2.0)
    ref = cv2.GaussianBlur(img, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101)
    assert np.allclose(ours, ref, atol=1e-9)
    full2d = f.correlate2d(img, f.gaussian_kernel2d(2.0))
    assert np.allclose(ours, full2d, atol=1e-9)


@pytest.mark.parametrize("size", [3, 5])
def test_median_matches_opencv(size):
    assert np.array_equal(f.median_filter(IMG, size), cv2.medianBlur(IMG, size))


def test_median_removes_isolated_impulse():
    img = np.full((7, 7), 100, np.uint8)
    img[3, 3] = 255
    assert (f.median_filter(img, 3) == 100).all()


# ---------- edges ----------

def test_sobel_matches_opencv():
    gx, gy, _, _ = edges.sobel(SMOOTH)
    s = SMOOTH.astype(np.float64)
    assert np.allclose(gx, cv2.Sobel(s, cv2.CV_64F, 1, 0, ksize=3), atol=1e-9)
    assert np.allclose(gy, cv2.Sobel(s, cv2.CV_64F, 0, 1, ksize=3), atol=1e-9)


def test_sobel_on_vertical_step():
    img = np.zeros((5, 6))
    img[:, 3:] = 1.0
    gx, gy, _, _ = edges.sobel(img)
    assert np.allclose(gy, 0)
    assert gx[2, 2] == 4 and gx[2, 3] == 4   # 1 + 2 + 1 across the step
    assert gx[2, 0] == 0


def test_canny_finds_square_outline():
    img = np.zeros((40, 40))
    img[10:30, 10:30] = 1.0
    e = edges.canny(img, sigma=1.0, low=0.2, high=0.5)
    assert e[20, 9] or e[20, 10]          # left side found
    assert not e[20, 20]                  # nothing inside the flat square
    assert not e[2, 2]                    # nothing in the flat background


def test_canny_agrees_with_skimage():
    """Not bit-identical (skimage interpolates the gradient direction in
    non-max suppression; we round to 4 directions), so we require that almost
    every edge pixel of one has an edge pixel of the other within 1 pixel."""
    img = SMOOTH / 255.0
    ours = edges.canny(img, sigma=1.5, low=0.02, high=0.05)
    ref = feature.canny(img, sigma=1.5, low_threshold=0.02, high_threshold=0.05)
    near_ref = mo.binary_dilate(ref, np.ones((3, 3), bool))
    near_ours = mo.binary_dilate(ours, np.ones((3, 3), bool))
    precision = (ours & near_ref).sum() / ours.sum()
    recall = (ref & near_ours).sum() / ref.sum()
    assert precision > 0.9 and recall > 0.9


# ---------- Fourier ----------

def test_fft1d_matches_definition_and_numpy():
    x = RNG.normal(size=16) + 1j * RNG.normal(size=16)
    assert np.allclose(fourier.fft1d(x), fourier.dft_matrix(16) @ x)
    assert np.allclose(fourier.fft1d(x), np.fft.fft(x))


def test_fft2_and_inverse_match_numpy():
    img = RNG.random((32, 64))
    assert np.allclose(fourier.fft2(img), np.fft.fft2(img))
    assert np.allclose(fourier.ifft2(fourier.fft2(img)).real, img)


def test_fft_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        fourier.fft1d(np.ones(12))


def test_gaussian_in_frequency_equals_gaussian_in_space():
    """Convolution theorem: the frequency-domain Gaussian low-pass should match a
    spatial Gaussian blur with wrap-around borders, up to sampling error."""
    img = RNG.random((64, 64))
    freq = fourier.apply_filter(img, fourier.gaussian_lowpass(img.shape, 2.0))
    space = f.gaussian_blur(img, 2.0, pad_mode="wrap")
    assert np.max(np.abs(freq - space)) < 1e-3


def test_notch_removes_sinusoid():
    y, x = np.mgrid[0:64, 0:64]
    wave = np.sin(2 * np.pi * (8 * x / 64))
    h = fourier.notch_reject((64, 64), [(0.0, 8 / 64)], radius=0.01)
    assert np.max(np.abs(fourier.apply_filter(wave, h))) < 1e-9


# ---------- histogram, Otsu, morphology ----------

def test_equalize_matches_opencv():
    low_contrast = (IMG // 4 + 60).astype(np.uint8)
    assert np.array_equal(histogram.equalize_hist(low_contrast), cv2.equalizeHist(low_contrast))


def test_otsu_matches_skimage_and_opencv():
    two_modes = np.concatenate([RNG.normal(60, 10, 2000), RNG.normal(180, 15, 3000)])
    img = np.clip(two_modes, 0, 255).astype(np.uint8).reshape(50, 100)
    t = mo.otsu_threshold(img)
    t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert t == int(t_cv)
    assert np.array_equal(img > t, img > skfilters.threshold_otsu(img))


def test_morphology_matches_opencv():
    mask = SMOOTH > 128
    k = mo.disk(2)
    m8, k8 = mask.astype(np.uint8), k.astype(np.uint8)
    assert np.array_equal(mo.binary_erode(mask, k), cv2.erode(m8, k8).astype(bool))
    assert np.array_equal(mo.binary_dilate(mask, k), cv2.dilate(m8, k8).astype(bool))
    assert np.array_equal(mo.binary_open(mask, k),
                          cv2.morphologyEx(m8, cv2.MORPH_OPEN, k8).astype(bool))
    assert np.array_equal(mo.binary_close(mask, k),
                          cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k8).astype(bool))


def test_opening_removes_small_speck():
    mask = np.zeros((20, 20), bool)
    mask[2, 2] = True                 # one-pixel speck
    mask[8:16, 8:16] = True           # 8x8 square
    out = mo.binary_open(mask, np.ones((3, 3), bool))
    assert not out[2, 2] and out[8:16, 8:16].all()


# ---------- stains ----------

def test_deconvolution_matches_skimage_rgb2hed():
    rgb = (RNG.random((32, 32, 3)) * 255).astype(np.uint8)
    # skimage: OD = -ln(max(rgb/255, 1e-6)), divided by -ln(1e-6), clipped at 0,
    # with the raw (not unit-normalised) Ruifrok rows.
    ours = stain.color_deconvolution(rgb, stain.RUIFROK_HED, i0=255.0, eps=255.0 * 1e-6)
    ours = np.maximum(ours / -np.log(1e-6), 0)
    assert np.allclose(ours, color.rgb2hed(rgb), atol=1e-10)


def test_deconvolution_recovers_known_concentrations():
    rng = np.random.default_rng(1)
    conc = rng.uniform(0, 1.5, size=(16, 16, 3))
    m = stain.unit_rows(stain.RUIFROK_HED)
    rgb = 255.0 * np.exp(-(conc @ m))        # no rounding, no noise
    assert np.allclose(stain.color_deconvolution(rgb, m, eps=1e-12), conc, atol=1e-9)


def test_macenko_recovers_stain_vectors():
    rng = np.random.default_rng(2)
    conc = synthetic.concentration_maps(128, rng)
    rgb = synthetic.render(conc, synthetic.TRUE_HE, i0=240.0, noise=1.0, rng=rng)
    he = stain.macenko_stain_matrix(rgb, i0=240.0)
    assert stain.angle_deg(he[0], synthetic.TRUE_HE[0]) < 3
    assert stain.angle_deg(he[1], synthetic.TRUE_HE[1]) < 3


def test_macenko_normalisation_reduces_colour_error():
    rng = np.random.default_rng(3)
    tissue = synthetic.concentration_maps(128, rng)
    truth = synthetic.render(tissue, synthetic.TRUE_HE, i0=240.0)
    shifted = synthetic.render(tissue * 1.3, synthetic.shifted_stains(synthetic.TRUE_HE, 10), i0=240.0)
    ref = synthetic.render(synthetic.concentration_maps(128, np.random.default_rng(4)),
                           synthetic.TRUE_HE, i0=240.0)
    target_he, target_max = stain.fit_target(ref)
    normed = stain.macenko_normalize(shifted, target_he, target_max)
    before = np.abs(shifted.astype(float) - truth).mean()
    after = np.abs(normed.astype(float) - truth).mean()
    assert after < 0.5 * before


# ---------- added after week 1: background subtraction, Reinhard ----------

def test_background_subtraction_fixes_uneven_lighting():
    """A bright square on strong left-to-right lighting (dark left, bright right):
    one global Otsu threshold splits the lighting; after subtracting the blurred
    background it finds the square only. The lighting is flat at both borders so
    that the mirror padding of the blur does not bend it (a linear ramp would)."""
    y, x = np.mgrid[0:128, 0:128]
    img = 110 - 70 * np.cos(np.pi * x / 127)  # 40 on the left, 180 on the right
    img[50:70, 20:40] += 50                  # square in the dark half
    img = np.clip(img + np.random.default_rng(6).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    square = np.zeros(img.shape, bool)
    square[50:70, 20:40] = True
    raw = img > mo.otsu_threshold(img)
    # sigma is a trade-off: a much wider blur follows the lighting less well
    # (sigma 20-40 fail here), a much narrower one starts to eat the object.
    flat = mo.subtract_background(img, sigma=10)
    fixed = flat > mo.otsu_threshold(flat)
    iou = lambda m: (m & square).sum() / (m | square).sum()
    assert iou(raw) < 0.3
    assert iou(fixed) > 0.7


def test_reinhard_colour_space_round_trip():
    rgb = RNG.uniform(1, 255, size=(16, 16, 3))
    back = stain.lab_reinhard_to_rgb(stain.rgb_to_lab_reinhard(rgb))
    assert np.allclose(back, rgb, atol=1e-8)


def test_reinhard_matches_target_statistics():
    rng = np.random.default_rng(5)
    src = synthetic.render(synthetic.concentration_maps(96, rng),
                           synthetic.shifted_stains(synthetic.TRUE_HE, 10), rng=rng)
    tgt = synthetic.render(synthetic.concentration_maps(96, rng), synthetic.TRUE_HE, rng=rng)
    mean, std = stain.reinhard_stats(tgt)
    out_mean, out_std = stain.reinhard_stats(stain.reinhard_normalize(src, mean, std))
    # Not exact: the output is rounded to uint8 and clipped to [0, 255].
    assert np.allclose(out_mean, mean, atol=0.01)
    assert np.allclose(out_std, std, rtol=0.1)


def test_stain_shift_rotates_estimated_vectors():
    rng = np.random.default_rng(7)
    tile = synthetic.render(synthetic.concentration_maps(128, rng), synthetic.TRUE_HE, rng=rng)
    before = stain.macenko_stain_matrix(tile)
    after = stain.macenko_stain_matrix(synthetic.stain_shift(tile, degrees=10, scale=1.0))
    # Haematoxylin moves by about the requested 10 degrees. (Eosin is estimated
    # less well after the shift; see the README.)
    assert 7 < stain.angle_deg(before[0], after[0]) < 13


# ---------- part 2: shifts ----------

def test_shifts_keep_shape_and_change_images():
    import shifts
    rng = np.random.default_rng(8)
    tiles = np.stack([synthetic.render(synthetic.concentration_maps(64, rng), synthetic.TRUE_HE, rng=rng)
                      for _ in range(3)])
    for name, level in shifts.conditions():
        out, failed = shifts.apply(tiles, name, level)
        assert out.shape == tiles.shape and out.dtype == np.uint8 and failed == 0
        diff = np.abs(out.astype(float) - tiles).mean()
        assert (diff == 0) == (name == "clean")


def test_shift_severity_increases():
    import shifts
    rng = np.random.default_rng(9)
    tiles = np.stack([synthetic.render(synthetic.concentration_maps(64, rng), synthetic.TRUE_HE, rng=rng)
                      for _ in range(3)])
    for name in shifts.SHIFTS:
        d = [np.abs(shifts.apply(tiles, name, lv)[0].astype(float) - tiles).mean() for lv in (1, 2, 3)]
        assert d[0] < d[1] < d[2], (name, d)
