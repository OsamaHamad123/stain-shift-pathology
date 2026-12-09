# Stain Shift in Histopathology

**From classical image processing to reliable predictions under colour shift**

[![tests](https://github.com/OsamaHamad123/stain-shift-pathology/actions/workflows/tests.yml/badge.svg)](https://github.com/OsamaHamad123/stain-shift-pathology/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![numpy](https://img.shields.io/badge/core-NumPy%20only-informational)

Two hospitals can stain and scan the same kind of tissue and produce images of visibly different colour. A pathologist adapts without thinking; a model trained on one hospital's slides often does not. This project studies that problem end to end, on a laptop:

| Part | Question | Status |
|---|---|---|
| **1. Classical image processing** | Can I build the core operations (filtering, edges, Fourier, thresholding, morphology, stain separation and normalisation) from first principles and match the reference libraries? | ✅ Done |
| **2. Stain and scanner shift** | How much does a small CNN on colorectal H&E tiles (PathMNIST) lose under simulated stain, blur and JPEG shift, and does stain normalisation recover it? | 🔄 In progress |
| **3. Selective prediction under shift** | If the model may abstain, does a confidence threshold chosen on clean data still hold after the shift? Softmax vs energy scores, several seeds. | ⏳ Planned |

Part 3 continues my earlier [selective-prediction study on CIFAR-10](https://github.com/OsamaHamad123/selective-prediction-cifar10). Results are added only after they have been run; nothing below is projected.

---

## Highlights (part 1)

- **12 operations written with NumPy only** and checked against OpenCV / scikit-image by **28 unit tests**, run automatically on every push.
- **Exact or numerically exact agreement** for Gaussian blur (max difference 1.7e-13), median filter, histogram equalisation (0 pixels different), FFT (relative difference 1.2e-16) and H&E colour deconvolution (2.2e-16).
- **Macenko stain normalisation** cuts the colour error of a stain-shifted synthetic tile from 14.4 to 3.9 (mean absolute RGB error, 0–255), against a known ground truth.
- **On 499 real H&E tiles** (PathMNIST), a simulated stain shift changes tiles by 16.6 (mean RGB error); after Macenko normalisation the shifted and unshifted tiles differ by a median of 2.6, after Reinhard by 5.5.
- **Failure cases are reported, not hidden**: Canny differs slightly from scikit-image (and why); global Otsu miscounts coins under uneven lighting (and the fix); Macenko's eosin estimate drifts after a strong shift (and why).

---

## Part 1 — Classical image processing from scratch

All numbers come from `python src/week1_figures.py` and are saved in [`results/week1_checks.json`](results/week1_checks.json).

### Agreement with reference libraries

| Operation | Module | Reference | Agreement |
|---|---|---|---|
| Correlation / convolution | `filters.py` | `cv2.filter2D` | equal to 1e-9 |
| Gaussian blur (separable) | `filters.py` | `cv2.GaussianBlur` | max difference 1.7e-13 (512×512) |
| Median filter 3×3 | `filters.py` | `cv2.medianBlur` | 0 pixels different |
| Sobel gradients | `edges.py` | `cv2.Sobel` | equal to 1e-9 |
| Canny edge detector | `edges.py` | `skimage.feature.canny` | 94.9% / 95.9% of edge pixels within 1 px (see note) |
| 2-D FFT (radix-2 Cooley–Tukey) | `fourier.py` | `numpy.fft.fft2` | relative difference 1.2e-16 |
| Histogram equalisation | `histogram.py` | `cv2.equalizeHist` | 0 pixels different |
| Otsu threshold | `morphology.py` | `cv2.threshold`, `skimage` | same threshold (107 on `coins`) |
| Erosion, dilation, opening, closing | `morphology.py` | `cv2.erode` / `dilate` / `morphologyEx` | identical masks |
| Colour deconvolution (Ruifrok–Johnston) | `stain.py` | `skimage.color.rgb2hed` | max difference 2.2e-16 |
| Macenko stain vectors | `stain.py` | known vectors of a synthetic tile | within 3° (tests) |
| Reinhard colour transfer | `stain.py` | target mean / std in lαβ space | mean within 0.01, std within 10% (tests) |

*Canny note.* 80.5% of edge pixels are exactly shared. The rest differ by about one pixel because scikit-image interpolates the gradient direction during non-maximum suppression, while this implementation rounds it to four directions (0°, 45°, 90°, 135°) as in Canny's original formulation.

### 1. Noise removal

Median filtering removes 5% salt-and-pepper noise (PSNR 17.8 → **30.1 dB**); a Gaussian blur only spreads it (25.6 dB). Impulse noise is a set of outliers, so a robust statistic (the median) beats an average.

![Noise removal](results/figures/01_filters.png)

### 2. Edges

Sobel gradient magnitude, and Canny from this code next to scikit-image's.

![Edges](results/figures/02_edges.png)

### 3. Frequency domain

Diagonal stripes added to the image become two points in the Fourier spectrum (circled). A notch filter that removes them restores the image (19.4 → **47.4 dB**). Bottom row: an ideal low-pass filter rings, because its spatial response is a sinc; a Gaussian low-pass does not, because the Fourier transform of a Gaussian is a Gaussian.

![Frequency domain](results/figures/03_fourier.png)

### 4. Histogram equalisation

Mapping each grey level through the cumulative histogram spreads an image squeezed into [80, 150] across [0, 255]; the output CDF becomes close to a straight line.

![Histogram equalisation](results/figures/04_histogram.png)

### 5. Thresholding and morphology

Global Otsu picks t = 107. Opening removes specks (154 → 31 connected components) and closing fills holes (→ 25), but the image has **24** coins: the extra component is the brighter background at the top, which one global threshold cannot separate.

**Fix (bottom row):** estimate the lighting with a very wide Gaussian blur, subtract it, then apply the same Otsu + opening + closing. With σ = 40 this gives **24 components, one per coin**.

σ was chosen on this same image, so this is a demonstration rather than an evaluation. Full sweep: σ = 10 → 44 components, 15 → 34, 25 → 25, 40 → 24, 60 → 24. A blur narrower than the objects follows the coins themselves and cuts them apart.

![Otsu and morphology](results/figures/05_otsu_morphology.png)

### 6. Colour deconvolution (Ruifrok & Johnston)

By the Beer–Lambert law, optical density OD = −ln(I / I₀) is a *linear* mix of the stains, OD = C·M, where each row of M is one stain's colour. The stain amounts are therefore C = OD·M⁻¹. On scikit-image's immunohistochemistry sample (haematoxylin + DAB, no eosin), this matches `rgb2hed` to 2.2e-16 once its scaling (division by −ln 10⁻⁶) is applied.

![Colour deconvolution](results/figures/06_colour_deconvolution.png)

### 7. Macenko stain normalisation

Real slides have no ground-truth stain amounts, so the method is first checked on synthetic tiles with known stains. One tile is rendered with the reference stains (ground truth) and once as if from another lab: both stain vectors rotated by 10° and 30% more stain. Estimating the stains of a separate reference tile and re-rendering the shifted tile with them cuts the mean RGB error against the ground truth from **14.4 to 3.9**.

![Macenko normalisation](results/figures/07_macenko.png)

Estimated vs true stain vectors in this run: 2.5° (H) and 0.5° (E) on the reference tile; 2.2° (H) and **7.7° (E)** on the shifted tile. After the shift, eosin has less red optical density, so more pure-eosin pixels fall below Macenko's background cut-off (OD > 0.15 in every channel) and the estimate drifts. The same cut-off is why the synthetic tiles use Macenko's reference stain vectors rather than Ruifrok's, whose eosin has almost no red optical density.

**Reinhard colour transfer** (`stain.reinhard_normalize`) is included as a simpler baseline: it ignores stains and matches the mean and standard deviation of each channel in the decorrelated lαβ colour space. The two methods are compared on real tiles in part 2.

### 8. On real H&E tiles (PathMNIST)

The same code on real colorectal H&E tiles: PathMNIST at 64×64 ([MedMNIST v2](https://medmnist.com/)), 500 random tiles from the training split (89,996 tiles) and 500 from the test split (7,180 tiles, from different patients). Numbers from `python src/real_he.py`, saved in [`results/real_he_checks.json`](results/real_he_checks.json).

**Is there a natural stain difference between the splits?** Hardly. Macenko vectors were estimated per tile (it failed on 3 training and 1 test tile, mostly fat with too little stain) and compared with the median training vectors:

| | Haematoxylin: median / 90th percentile | Eosin: median / 90th percentile |
|---|---|---|
| Training tiles | 1.8° / 5.4° | 2.5° / 8.9° |
| Test tiles | 1.7° / 4.8° | 2.3° / 11.4° |

The two splits look alike in stain colour, so a model trained on PathMNIST will not meet much stain shift in its own test set. Part 2 therefore **simulates** the shift.

**Simulated shift, then normalisation.** Each test tile is re-rendered as if from another lab (`synthetic.stain_shift`: its own Macenko stain vectors rotated by 10°, stain amounts ×1.3), then normalised to targets fitted on training tiles only. A good normaliser should give the same output whether or not the tile was shifted. Mean absolute RGB difference (0–255) over 499 tiles:

| | Mean | Median |
|---|---|---|
| Shifted vs original (the damage) | 16.6 | 17.8 |
| **Macenko**: normalised(shifted) vs normalised(original) | 4.5 | **2.6** |
| **Reinhard**: normalised(shifted) vs normalised(original) | 5.2 | 5.5 |
| Macenko(shifted) vs original | 10.6 | 7.3 |
| Reinhard(shifted) vs original | 29.1 | 23.2 |

Both methods largely cancel the shift (16.6 → about 5). Macenko is more consistent on the typical tile (median 2.6 vs 5.5), but a minority of tiles differ much more, which pulls its mean (4.5) well above its median. Reinhard changes the tiles far more overall (29.1): it forces every tile to the same colour mean and spread, so mostly-white tiles such as fat (first column below) are painted pink. Reinhard does not know which pixels are background; Macenko does, through its optical-density cut-off.

Note that the shift here is generated with the same stain model Macenko assumes, which favours Macenko. Part 2 adds shifts outside that model (blur, JPEG compression).

![Real H&E tiles](results/figures/08_real_he.png)

### What part 1 taught me

1. **Matching a library means matching its conventions, not only its formula**: border handling (OpenCV's default `BORDER_REFLECT_101` is NumPy's `reflect`; `medianBlur` repeats the edge pixel; `erode` treats outside pixels as foreground), the kernel size OpenCV derives from σ, and `rgb2hed`'s scaling of optical density.
2. **Correlation vs convolution** is a 180° kernel flip: irrelevant for a Gaussian, a sign change for Sobel.
3. **The frequency domain makes some problems trivial**: periodic noise that covers the whole image is two points in the spectrum.
4. **Macenko is only as good as its purest pixels.** It estimates the extreme stain directions, so it assumes some pixels are close to pure haematoxylin and pure eosin. In an earlier version of the synthetic generator, where nuclei also contained much eosin, the haematoxylin vector was off by 4–9°.

---

## Repository layout

```
src/
  filters.py        convolution, Gaussian (separable), median, salt-and-pepper noise
  edges.py          Sobel, non-maximum suppression, hysteresis, Canny
  fourier.py        radix-2 FFT, inverse, low/high-pass and notch filters
  histogram.py      histogram, equalisation
  morphology.py     erosion, dilation, opening, closing, Otsu, background subtraction
  stain.py          Beer-Lambert model, Ruifrok deconvolution, Macenko, Reinhard
  synthetic.py      synthetic H&E tiles with known stains; stain-shift simulation
  week1_figures.py  figures 01-07 and results/week1_checks.json
  real_he.py        part-1 methods on real PathMNIST tiles (figure 08)
tests/
  test_week1.py     28 tests against OpenCV / scikit-image and hand-worked cases
results/
  figures/          all figures in this README
  *.json            every number quoted in this README
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q tests           # 28 tests, about 2 s
python src/week1_figures.py         # figures 01-07, about 10 s

# real H&E tiles (downloads PathMNIST 64x64, 1.07 GB, from Zenodo)
mkdir -p data/pathmnist
curl -L -o data/pathmnist/pathmnist_64.npz "https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1"
python src/real_he.py               # figure 08, about 20 s
```

Figures 01–07 need only the sample images that ship with scikit-image. Tested on Python 3.12 (CI) and 3.14 (Windows laptop). Dependencies: NumPy, SciPy, OpenCV (headless), scikit-image, Matplotlib, pytest.

## Limitations

- Most of part 1 uses standard test images and synthetic tiles; only section 8 uses real H&E tiles, at 64×64. The synthetic tiles are deliberately simple (ellipses on smooth noise) so that the correct answer is known; they are not a model of real tissue.
- The coin-counting fix was tuned on the image it is shown on.
- The implementations favour clarity over speed; OpenCV is much faster.

## References

1. A. C. Ruifrok, D. A. Johnston. Quantification of histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology*, 23(4), 2001.
2. M. Macenko et al. A method for normalizing histology slides for quantitative analysis. *IEEE ISBI*, 2009.
3. E. Reinhard, M. Ashikhmin, B. Gooch, P. Shirley. Color transfer between images. *IEEE Computer Graphics and Applications*, 21(5), 2001.
4. J. Canny. A computational approach to edge detection. *IEEE TPAMI*, 8(6), 1986.
5. N. Otsu. A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 1979.
6. J. W. Cooley, J. W. Tukey. An algorithm for the machine calculation of complex Fourier series. *Mathematics of Computation*, 19, 1965.
7. J. N. Kather et al. Predicting survival from colorectal cancer histology slides using deep learning. *PLOS Medicine*, 2019. (Source of the PathMNIST tiles.)
8. J. Yang et al. MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 2023.

## Author

**Osama Shurrab** · BSc Mobile Computing, Islamic University of Gaza · [GitHub](https://github.com/OsamaHamad123)

Released under the [MIT License](LICENSE).
