# Stain shift in histopathology: classical image processing to selective prediction

A small, laptop-sized study in three parts. Status: **part 1 done**; parts 2 and 3 are in progress and have no results yet.

1. **Classical image processing from scratch (done).** Convolution, Gaussian and median filtering, Sobel and Canny edges, a radix-2 FFT with frequency-domain filters, histogram equalisation, Otsu thresholding, binary morphology, H&E colour deconvolution (Ruifrok & Johnston) and Macenko stain normalisation, written with NumPy and checked against OpenCV and scikit-image.
2. **Stain and scanner shift (planned).** A small CNN on PathMNIST (colorectal H&E tiles), tested on images with simulated stain, blur and JPEG shift, with and without stain normalisation.
3. **Selective prediction under shift (planned).** Does a confidence threshold that holds on clean data still hold after the shift? Softmax vs energy scores, risk-coverage curves, several seeds. This continues my [CIFAR-10 selective-prediction study](https://github.com/OsamaHamad123/selective-prediction-cifar10).

## Part 1: from-scratch operations and how close they are to the libraries

Every number below comes from `python src/week1_figures.py` (saved in `results/week1_checks.json`). The 24 unit tests in `tests/` make the same comparisons on other inputs.

| Operation (file) | Reference | Agreement |
|---|---|---|
| Correlation / convolution (`filters.py`) | `cv2.filter2D` | equal to 1e-9 (test) |
| Gaussian blur, separable (`filters.py`) | `cv2.GaussianBlur` | max difference 1.7e-13 on a 512×512 image |
| Median 3×3 (`filters.py`) | `cv2.medianBlur` | 0 pixels different |
| Sobel (`edges.py`) | `cv2.Sobel` | equal to 1e-9 (test) |
| Canny (`edges.py`) | `skimage.feature.canny` | not identical: 80.5% of edge pixels exactly shared; 94.9% of ours lie within 1 px of skimage's, 95.9% of skimage's within 1 px of ours |
| Radix-2 FFT, 2-D (`fourier.py`) | `numpy.fft.fft2` | relative difference 1.2e-16 |
| Histogram equalisation (`histogram.py`) | `cv2.equalizeHist` | 0 pixels different |
| Otsu threshold (`morphology.py`) | `cv2.threshold(OTSU)`, `skimage` | same threshold (107 on `coins`) |
| Erosion, dilation, opening, closing (`morphology.py`) | `cv2.erode` / `dilate` / `morphologyEx` | identical masks (test) |
| Colour deconvolution (`stain.py`) | `skimage.color.rgb2hed` | max difference 2.2e-16 |
| Macenko stain vectors (`stain.py`) | known vectors of a synthetic tile | within 3° in the tests (see below) |

Canny differs because scikit-image interpolates the gradient direction during non-maximum suppression, while this version rounds it to four directions (0°, 45°, 90°, 135°), as in the textbook algorithm.

### Figures

**Noise removal.** Median filtering removes 5% salt-and-pepper noise (PSNR 17.8 → 30.1 dB); a Gaussian blur only spreads it (25.6 dB). The noise is impulsive, so a robust statistic beats an average.

![filters](results/figures/01_filters.png)

**Edges.** Sobel magnitude, and Canny from this code vs scikit-image.

![edges](results/figures/02_edges.png)

**Frequency domain.** Diagonal stripes added to the image are two points in the spectrum; a notch filter that removes them restores the image (19.4 → 47.4 dB). Bottom row: an ideal low-pass filter rings (its impulse response is a sinc); a Gaussian low-pass does not.

![fourier](results/figures/03_fourier.png)

**Histogram equalisation.** Mapping grey levels through the cumulative histogram spreads a [80, 150] image over [0, 255].

![histogram](results/figures/04_histogram.png)

**Otsu and morphology.** Otsu picks t = 107; opening removes specks (154 → 31 connected components), closing fills holes (→ 25). The image has 24 coins: the 25th component is the brighter top background, because one global threshold cannot handle uneven lighting. A local (adaptive) threshold or background subtraction would be the fix.

![otsu](results/figures/05_otsu_morphology.png)

**Colour deconvolution.** By the Beer-Lambert law, optical density OD = −ln(I/I₀) is a linear mix of the stains, OD = C·M, so the stain amounts are C = OD·M⁻¹. On scikit-image's immunohistochemistry sample (haematoxylin + DAB, no eosin) this matches `rgb2hed` to 2.2e-16 once its scaling (division by −ln 10⁻⁶) is applied.

![deconvolution](results/figures/06_colour_deconvolution.png)

**Macenko normalisation, on a synthetic tile with known stains.** A tile is rendered once with the reference stains (ground truth) and once as if from another lab: both stain vectors rotated by 10° and 30% more stain. Fitting the stain vectors and intensities of a different reference tile and re-rendering the source with them cuts the mean RGB error against the ground truth from 14.4 to 3.9 (0–255 scale).

![macenko](results/figures/07_macenko.png)

Estimated vs true stain vectors in this run: 2.5° (H) and 0.5° (E) on the reference tile, but 2.2° (H) and 7.7° (E) on the shifted tile. The shifted eosin has less red optical density, so more of the pure-eosin pixels fall below Macenko's background cut-off (OD > 0.15 in every channel) and the estimate drifts. The same cut-off is why the synthetic tiles use Macenko's reference stain vectors and not Ruifrok's, whose eosin has almost no red OD.

### What I learned in part 1

1. Matching a library means matching its conventions, not only its formula: the border rule (OpenCV's default `BORDER_REFLECT_101` is NumPy's `reflect`; `medianBlur` repeats the edge pixel; `erode` treats outside pixels as foreground), the Gaussian kernel size OpenCV picks from σ, and `rgb2hed`'s scaling of optical density.
2. Correlation and convolution differ by a 180° kernel flip. For Gaussian it changes nothing; for Sobel it flips the sign.
3. The frequency domain makes some problems trivial: periodic noise that fills the whole image is two points in the spectrum.
4. Macenko assumes there are pixels that are close to pure haematoxylin and pure eosin. On synthetic tiles where nuclei were also full of eosin, the haematoxylin vector was off by 4–9° (an earlier version of the generator). The method estimates extremes, so it is only as good as the purest pixels.

## Limits so far

The images in part 1 are standard test images and synthetic tiles, not real H&E slides; real H&E patches come in part 2 (PathMNIST). The synthetic tiles are a toy (ellipses on smooth noise) made so that the right answer is known.

## Run it

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # 24 tests, ~2 s
python src/week1_figures.py        # writes results/figures/ and results/week1_checks.json, ~10 s
```

Python 3.14, NumPy, SciPy, OpenCV (headless), scikit-image, Matplotlib, pytest. The sample images ship with scikit-image.

## References

- A. C. Ruifrok, D. A. Johnston. Quantification of histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology*, 2001.
- M. Macenko et al. A method for normalizing histology slides for quantitative analysis. *IEEE ISBI*, 2009.
- J. Canny. A computational approach to edge detection. *IEEE TPAMI*, 1986.
- N. Otsu. A threshold selection method from gray-level histograms. *IEEE TSMC*, 1979.
