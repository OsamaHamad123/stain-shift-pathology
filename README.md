# Stain Shift in Histopathology

**From classical image processing to reliable predictions under colour shift**

[![tests](https://github.com/OsamaHamad123/stain-shift-pathology/actions/workflows/tests.yml/badge.svg)](https://github.com/OsamaHamad123/stain-shift-pathology/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![numpy](https://img.shields.io/badge/core-NumPy%20only-informational)

Two hospitals can stain and scan the same kind of tissue and produce images of visibly different colour. A pathologist adapts without thinking; a model trained on one hospital's slides often does not. This project studies that problem end to end, on a laptop:

| Part | Question | Status |
|---|---|---|
| **1. Classical image processing** | Can I build the core operations (filtering, edges, Fourier, thresholding, morphology, stain separation and normalisation) from first principles and match the reference libraries? | ✅ Done |
| **2. Stain and scanner shift** | How much does a small CNN on colorectal H&E tiles (PathMNIST) lose under simulated stain, blur and JPEG shift, and does stain normalisation recover it? | ✅ Done |
| **3. Selective prediction under shift** | If the model may abstain, does a confidence threshold chosen on clean data still hold after the shift? Softmax vs energy scores, several seeds. | ✅ Done |

Part 3 continues my earlier [selective-prediction study on CIFAR-10](https://github.com/OsamaHamad123/selective-prediction-cifar10). Every number below comes from a run whose output is saved in `results/`.

---

## Highlights

- **Part 4: on real external data the models do much worse than under simulated shift.** On tiles from a separately published dataset (Kather 2016), the robust ensemble drops from 96.2% to 57.3%, the plain one to 10.7%; Macenko reaches 58.6%. Combining the two, an idea that came from those results, gives 82.0%. For the robust ensemble, the 0.5%-error threshold gives 25.0% error.
- **Part 2: under simulated shift, stain normalisation is not a free fix and robust augmentation works best.** On 7,180 test tiles from other patients, a simulated stain shift drops a plain CNN from 92.7% to 17.4%. Macenko normalisation keeps 90.1% but collapses under blur (14.1%) and JPEG (12.6%). Training with stain-colour, blur and JPEG augmentation (including a GPU JPEG simulator written for this) gives the best clean accuracy (95.7%), stays at 91–95% under mild and medium shifts, and keeps 85.3% under strong sensor noise it never saw in training (plain CNN: 11.9%). Mean ± std over 3 seeds.
- **Part 3: a confidence threshold is not a safety net under shift, unless the model is robust.** A threshold that gives 0.5% error on validation gives 6.9% on clean test tiles and 18–88% under shift for the plain CNN, which still answers 90–99% of tiles. With robust augmentation the same rule gives 0.9–2.5% error under mild and medium shift (answering 75–89% of tiles). Plain max-softmax ranks errors better than the energy score in 55 of 65 arm × condition pairs, including all 13 for the robust model.
- **Ensembles and model size.** A 3-seed ensemble with test-time flips lifts the robust model's mean accuracy over 13 test conditions from 89.4% to 90.6%. A ResNet-18 trained from scratch (selected on validation) reaches 92.1% and is strongest under the hardest shifts (stain 15°: 85.7%, unseen noise σ 16: 91.2%), but its validation threshold transfers worse (2.7% error on clean test tiles vs 1.4%).
- **12 image-processing operations written with NumPy only** and checked against OpenCV / scikit-image; **44 tests** run automatically on every push.
- **Exact or numerically exact agreement** for Gaussian blur (max difference 1.7e-13), median filter, histogram equalisation (0 pixels different), FFT (relative difference 1.2e-16) and H&E colour deconvolution (2.2e-16).
- **Macenko stain normalisation** cuts the colour error of a stain-shifted synthetic tile from 14.4 to 3.9 (mean absolute RGB error, 0–255), against a known ground truth.
- **On 495 real H&E tiles** (PathMNIST), a simulated stain shift changes tiles by 16.5 (mean RGB error); after Macenko normalisation the shifted and unshifted tiles differ by a median of 2.6, after Reinhard by 5.5.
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

**Simulated shift, then normalisation.** Each test tile is re-rendered as if from another lab (`synthetic.stain_shift`: its own Macenko stain vectors rotated by 10°, stain amounts ×1.3), then normalised to targets fitted on training tiles only. A good normaliser should give the same output whether or not the tile was shifted. Mean absolute RGB difference (0–255) over the 495 test tiles where Macenko could estimate the stains of both the original and the shifted tile:

| | Mean | Median |
|---|---|---|
| Shifted vs original (the damage) | 16.5 | 17.8 |
| **Macenko**: normalised(shifted) vs normalised(original) | 3.4 | **2.6** |
| **Reinhard**: normalised(shifted) vs normalised(original) | 5.2 | 5.5 |
| Macenko(shifted) vs original | 10.4 | 7.3 |
| Reinhard(shifted) vs original | 28.9 | 22.8 |

Both methods largely cancel the shift (16.5 → 3–5). Macenko is more consistent on the typical tile (median 2.6 vs 5.5), but a minority of tiles differ much more, which pulls its mean (3.4) above its median. Reinhard changes the tiles far more overall (28.9): it forces every tile to the same colour mean and spread, so mostly-white tiles such as fat (first column below) are painted pink. Reinhard does not know which pixels are background; Macenko does, through its optical-density cut-off.

Note that the shift here is generated with the same stain model Macenko assumes, which favours Macenko. Part 2 adds shifts outside that model (blur, JPEG compression).

![Real H&E tiles](results/figures/08_real_he.png)

### What part 1 taught me

1. **Matching a library means matching its conventions, not only its formula**: border handling (OpenCV's default `BORDER_REFLECT_101` is NumPy's `reflect`; `medianBlur` repeats the edge pixel; `erode` treats outside pixels as foreground), the kernel size OpenCV derives from σ, and `rgb2hed`'s scaling of optical density.
2. **Correlation vs convolution** is a 180° kernel flip: irrelevant for a Gaussian, a sign change for Sobel.
3. **The frequency domain makes some problems trivial**: periodic noise that covers the whole image is two points in the spectrum.
4. **Macenko is only as good as its purest pixels.** It estimates the extreme stain directions, so it assumes some pixels are close to pure haematoxylin and pure eosin. In an earlier version of the synthetic generator, where nuclei also contained much eosin, the haematoxylin vector was off by 4–9°.

---

## Part 2 — Stain and scanner shift (PathMNIST)

**Question.** A small CNN classifies colorectal H&E tiles into 9 tissue types. How much accuracy does it lose when the test images come from "another lab" (different staining), an out-of-focus scanner (blur) or stronger compression (JPEG)? Do stain normalisation (Macenko, Reinhard) or stain augmentation during training prevent the loss?

### Setup

- **Data:** PathMNIST 64×64 ([MedMNIST v2](https://medmnist.com/)): 89,996 training, 10,004 validation and 7,180 test tiles. The test tiles come from different patients (the CRC-VAL-HE-7K set of Kather et al.), so even the "clean" test set is a mild natural shift.
- **Model:** `SmallCNN` in [`src/model.py`](src/model.py): three blocks of two 3×3 convolutions + batch norm + ReLU + max pooling (32, 64, 128 channels), global average pooling, dropout 0.2, linear layer; 0.29 M parameters.
- **Training:** 12 epochs, SGD (Nesterov momentum 0.9, weight decay 5e-4), one-cycle learning rate up to 0.1, batch 256, random flips and transposes (the 8 symmetries of a square), bfloat16 mixed precision. Last epoch kept, no early stopping. All settings fixed before any test evaluation and identical for every arm.
- **Five arms**, each trained with 3 seeds (15 models, 4–5 minutes each on a laptop RTX 3050):
  - **none**: raw tiles;
  - **Macenko**: every training, validation and test tile normalised to a target fitted on 2,000 training tiles;
  - **Reinhard**: the same with Reinhard colour transfer;
  - **stain augmentation** (`hedaug`): raw tiles, but during training each tile's haematoxylin, eosin and DAB amounts are randomly scaled by ±20% and shifted by ±0.05 OD (after Tellez et al.);
  - **robust augmentation** (`robust`), added after the first four arms had been evaluated: during training each tile goes through (1) stain-colour jitter: the H and E colour vectors used to re-render it are rotated by up to 10° and the amounts scaled by ±30%, (2) Gaussian blur with σ uniform in [0, 1] on half the tiles, (3) JPEG with quality uniform in [30, 95] and 4:2:0 colour subsampling on half the tiles. All three run on the GPU ([`src/model.py`](src/model.py)); the JPEG step is a re-implementation (YCbCr, 8×8 DCT, standard quantisation tables) that matches OpenCV to about 1 grey level, against 4–8 levels of JPEG damage (tested in `tests/test_model.py`). The test shifts use OpenCV, not this simulator.
- **Shifts** ([`src/shifts.py`](src/shifts.py)), applied to the raw test tiles, then each arm applies its own normalisation:
  - **stain**: each tile's own stain vectors rotated by 5°/10°/15° and stain amount ×1.1/1.3/1.5;
  - **blur**: Gaussian σ = 0.6/1.0/1.5 px;
  - **JPEG**: quality 50/25/10 (OpenCV, default 4:2:0 colour subsampling);
  - **noise** (held out): Gaussian noise σ = 4/8/16 grey levels. No arm sees noise during training.

For the robust arm, the strongest level of stain (15°), blur (σ 1.5) and JPEG (quality 25 and 10) lie outside its training ranges, and noise is a different kind of damage altogether; these are the fair tests of whether it generalises.

Numbers from `python src/evaluate_shift.py`, saved in [`results/week2/shift_results.json`](results/week2/shift_results.json).

### Results: test accuracy (%), mean ± std over 3 seeds

| Condition | none | Macenko | Reinhard | stain aug. | robust aug. |
|---|---|---|---|---|---|
| validation (same source as training) | 99.5 ± 0.0 | 98.5 ± 0.0 | 99.1 ± 0.1 | 99.2 ± 0.0 | 98.0 ± 0.1 |
| **test, clean** | 92.7 ± 0.6 | 92.1 ± 0.6 | 92.1 ± 0.5 | 94.9 ± 0.1 | **95.7 ± 0.1** |
| stain 5° × 1.1 | 47.9 ± 4.6 | 91.3 ± 0.5 | 63.8 ± 2.0 | 70.6 ± 5.4 | **95.1 ± 0.2** |
| stain 10° × 1.3 | 24.4 ± 5.6 | 90.7 ± 0.7 | 40.5 ± 0.8 | 37.8 ± 2.0 | **90.9 ± 1.5** |
| stain 15° × 1.5 | 17.4 ± 2.7 | **90.1 ± 0.7** | 29.1 ± 0.3 | 20.5 ± 2.4 | 73.9 ± 7.3 |
| blur σ 0.6 | 73.3 ± 1.3 | 81.7 ± 2.0 | 81.6 ± 1.7 | 76.5 ± 1.5 | **94.9 ± 0.2** |
| blur σ 1.0 | 49.9 ± 0.8 | 36.6 ± 2.7 | 49.4 ± 3.9 | 48.4 ± 3.1 | **94.0 ± 0.1** |
| blur σ 1.5 | 37.1 ± 4.2 | 14.1 ± 1.8 | 35.6 ± 2.8 | 37.5 ± 2.7 | **80.1 ± 1.0** |
| JPEG 50 | 61.2 ± 1.2 | 32.5 ± 2.1 | 31.1 ± 1.0 | 50.5 ± 2.7 | **93.8 ± 0.3** |
| JPEG 25 | 57.6 ± 1.2 | 17.6 ± 0.7 | 24.4 ± 1.1 | 43.5 ± 2.7 | **91.7 ± 0.0** |
| JPEG 10 | 34.5 ± 2.4 | 12.6 ± 0.4 | 16.8 ± 1.8 | 30.9 ± 4.9 | **78.2 ± 1.4** |
| noise σ 4 (held out) | 80.1 ± 5.2 | 80.3 ± 1.3 | 58.7 ± 4.2 | 87.4 ± 2.0 | **95.5 ± 0.2** |
| noise σ 8 (held out) | 37.8 ± 3.8 | 63.8 ± 1.8 | 31.0 ± 2.6 | 48.6 ± 10.8 | **93.5 ± 0.3** |
| noise σ 16 (held out) | 11.9 ± 5.7 | 34.4 ± 9.4 | 16.5 ± 7.1 | 14.2 ± 12.3 | **85.3 ± 1.5** |

![Accuracy under shift](results/figures/09_accuracy_under_shift.png)

What the models were given, for one test tile:

![Shift examples](results/figures/11_shift_examples.png)

### What the results say

1. **Even the clean test set is a shift.** Validation accuracy is 98.5–99.5% but test accuracy 92–95%: tiles from other patients already cost about 7 points.
2. **Colour shift is devastating without a defence.** A 5° stain rotation with 10% more stain halves the plain CNN's accuracy (92.7% → 47.9%).
3. **Macenko undoes the stain shift almost completely** (90.1% at the strongest level). This result is optimistic: the shift was generated with the same Beer–Lambert stain model that Macenko inverts. Reinhard and stain augmentation help only partly; augmentation covered ±20% stain amount, but not rotated stain colours.
4. **Normalisation hurts under blur and JPEG.** Macenko helps for mild blur but collapses for stronger blur (14.1%) and for every JPEG level (32.5% at quality 50 vs 61.2% for the plain CNN). Its stain estimate depends on the extreme colours in a tile, which blur and compression change; the number of test tiles where Macenko could not estimate stains at all rose from 76 (clean) to 165 (σ = 1.5).
5. **Most of the JPEG damage is colour subsampling, not compression.** OpenCV stores colour at half resolution (4:2:0) at every quality. Re-encoding the test set with full colour resolution (4:4:4) as a check ([`src/jpeg_chroma_check.py`](src/jpeg_chroma_check.py), [`results/week2/jpeg_chroma_check.json`](results/week2/jpeg_chroma_check.json)):

   | JPEG setting | none | Macenko | Reinhard | stain augmentation |
   |---|---|---|---|---|
   | quality 100, 4:2:0 | 84.11 | 76.01 | 57.65 | 84.18 |
   | quality 100, 4:4:4 | 92.40 | 91.36 | 91.11 | 94.79 |
   | quality 50, 4:2:0 | 61.21 | 32.52 | 31.14 | 50.47 |
   | quality 50, 4:4:4 | 74.42 | 58.70 | 34.95 | 74.24 |

   At quality 100 with 4:2:0 the plain CNN already loses 8.5 points; with 4:4:4 it loses almost nothing. These models rely on colour at the scale of a single pixel, which subsampling destroys.
6. **Among the first four arms, no defence wins everywhere.** Stain augmentation is the most accurate on clean test data; Macenko is best for stain shifts and worst for blur and JPEG.
7. **Augmenting for the damage, not normalising it away, works best.** The robust arm is the best of all five in 12 of the 13 test conditions, including all three levels of noise, which it never saw (85.3% vs at most 34.4% for the others at σ 16). It is also the most accurate on clean test tiles (95.7%) even though its validation accuracy is the lowest (98.0%): harder training images cost a little on familiar data and buy a lot on unfamiliar data. Its weak point is the strongest stain shift (73.9 ± 7.3%, outside its 10° training range), where Macenko is still better. Its augmentation ranges were chosen after the first four arms' results were known, so the held-out noise family is the most honest number for it.

### Training behaviour

Training and validation accuracy converge to the same level for every arm and seed (no sign of overfitting; for the robust arm training accuracy is lower than validation accuracy because its training tiles are damaged on purpose); the validation dips in the middle are the high-learning-rate phase of the one-cycle schedule.

![Training curves](results/figures/10_training_curves.png)

Macenko could not estimate stains for 1,356 of the 89,996 training tiles (1.5%, mostly fat and background), which were left unnormalised.

---

## Part 3 — Selective prediction under shift

**Question.** A medical classifier should be allowed to say "I am not sure" and pass the tile to a pathologist. The usual recipe: pick a confidence threshold on validation data so that the accepted predictions reach a target error, then use that threshold in deployment. Does the promised error still hold when the deployment images are shifted? And which confidence score ranks errors best?

### Method

All of part 3 uses the logits saved by `evaluate_shift.py`; no model is retrained. Code: [`src/selective.py`](src/selective.py) (metrics, shared with my [CIFAR-10 study](https://github.com/OsamaHamad123/selective-prediction-cifar10), tested in `tests/test_selective.py`) and [`src/selective_analysis.py`](src/selective_analysis.py). Results: [`results/week3/selective_results.json`](results/week3/selective_results.json).

- **Scores:** maximum softmax probability (MSP), MSP after temperature scaling (temperature fitted on clean validation by NLL; 0.80–0.87 for every arm), and the energy score (log-sum-exp of the logits, Liu et al. 2020).
- **Threshold:** the lowest score at which the accepted clean **validation** tiles have at most **0.5%** error. It is applied unchanged to every test condition, and I report the coverage (share of tiles answered) and the error on the answered tiles.
- **AURC:** area under the risk-coverage curve, i.e. the average error over all thresholds (lower is better).

### Results (temperature-scaled MSP, mean over 3 seeds)

Error on the answered tiles (%) / share answered (%), with the threshold chosen for 0.5% error on validation:

| Condition | none | Macenko | Reinhard | stain aug. | robust aug. |
|---|---|---|---|---|---|
| test, clean | 6.9 / 99 | 2.9 / 85 | 5.4 / 94 | 3.2 / 96 | **1.3 / 90** |
| stain 10° × 1.3 | 74.4 / 94 | 3.6 / 83 | 53.9 / 73 | 54.3 / 68 | **1.9 / 75** |
| blur σ 1.0 | 49.4 / 98 | 57.8 / 60 | 46.7 / 83 | 45.2 / 84 | **1.9 / 85** |
| JPEG 25 | 40.8 / 94 | 80.6 / 68 | 73.9 / 72 | 55.4 / 86 | **2.5 / 80** |
| noise σ 8 (held out) | 59.4 / 92 | 24.3 / 63 | 60.2 / 51 | 44.6 / 74 | **1.6 / 85** |
| noise σ 16 (held out) | 88.2 / 95 | 54.3 / 47 | 81.1 / 42 | 86.4 / 63 | **4.6 / 71** |

![Threshold under shift](results/figures/12_threshold_under_shift.png)

![Risk-coverage curves](results/figures/13_risk_coverage.png)

### What the results say

1. **The promise breaks even without a synthetic shift.** 0.5% error on validation becomes 6.9% on clean test tiles for the plain CNN: validation tiles come from the same patients as training, test tiles do not.
2. **Under shift, a non-robust model is confidently wrong.** The plain CNN still answers 90–99% of shifted tiles; at the medium and strong levels it gets 41–88% of the answered tiles wrong. Lower accuracy did not make it less confident, so the threshold barely filters anything.
3. **With robust augmentation the threshold keeps most of its meaning.** At mild and medium shifts the error on answered tiles stays at 0.9–2.5% while the model answers 75–89%; as the damage grows, it answers fewer tiles instead of making more mistakes. At the strongest levels the error rises to 4.6–9.2%, still far from 0.5%. The threshold never quite delivers its promise on a new source of images.
4. **Max softmax ranks errors better than the energy score** in 55 of 65 arm × condition pairs and in all 13 conditions for the robust arm (AURC on clean test: 0.55% vs 1.53%). The 10 exceptions are all on heavily damaged images where accuracy is 12–64% and both scores are poor. This matches what I found on CIFAR-10. Temperature scaling changes AURC very little, because it rarely changes the ranking.
5. **Confidence alone is a weak shift detector.** Telling clean from shifted test tiles by the robust model's MSP gives AUROC 0.53–0.77: the robust model is, by design, fairly confident on shifted tiles that it still classifies correctly. A deployed system should also check the input itself (for example blur and colour statistics) rather than rely on the classifier's confidence.

### Ensembles, test-time augmentation and model size

[`src/ensemble_tta.py`](src/ensemble_tta.py) averages the softmax of the 3 seeds (ensemble) and of the 8 flips/transposes of each tile (test-time augmentation, TTA). The selective-prediction threshold is again chosen on validation (0.5% error) and applied unchanged. With the same robust augmentation I also trained two bigger networks from scratch, both for 30 epochs instead of 12: a 1.5× wider `SmallCNN` (0.65 M parameters, `--width 1.5`) and a ResNet-18 adapted to 64×64 tiles (3×3 stem, no max pooling, 11.2 M parameters, `--model resnet18`; 26–28 min per seed). **The final model is chosen on validation accuracy, not test:** ResNet-18 has the highest, by a small margin over the wide CNN (mean of 3 seeds: 98.93% vs 98.77% wide and 98.01% small).

Test accuracy (%) of the robust arm ([`results/week3/`](results/week3/)); "single" is the mean of 3 seeds, "ens.+TTA" one ensemble of the 3 seeds; best per row in bold:

| condition | small, single | small, ens.+TTA | wide, ens.+TTA | ResNet-18, single | ResNet-18, ens.+TTA |
|---|---|---|---|---|---|
| validation | 98.0 | 98.2 | 98.9 | 98.9 | 99.1 |
| test, clean | 95.7 | **96.2** | 95.9 | 95.5 | 95.9 |
| stain 5° ×1.1 | 95.1 | 95.8 | **96.0** | 94.6 | 95.3 |
| stain 10° ×1.3 | 90.9 | 92.9 | **93.9** | 92.4 | 93.6 |
| stain 15° ×1.5 | 73.9 | 80.0 | 81.5 | 83.1 | **85.7** |
| blur σ 0.6 | 94.9 | **95.1** | 94.9 | 94.7 | 95.0 |
| blur σ 1.0 | 94.0 | 94.4 | **94.9** | 94.2 | 94.7 |
| blur σ 1.5 | 80.1 | 81.1 | **84.6** | 83.3 | 84.4 |
| JPEG q 50 | 93.8 | 94.2 | 94.2 | 94.3 | **94.7** |
| JPEG q 25 | 91.7 | 92.4 | 92.6 | 92.3 | **92.9** |
| JPEG q 10 | 78.2 | 79.9 | 79.9 | 80.8 | **82.5** |
| noise σ 4 * | 95.5 | **95.9** | 95.5 | 95.3 | 95.8 |
| noise σ 8 * | 93.5 | 94.0 | 92.2 | 94.8 | **95.3** |
| noise σ 16 * | 85.3 | 86.5 | 82.6 | 90.3 | **91.2** |
| **mean of the 13 test conditions** | 89.4 | 90.6 | 90.7 | 91.2 | **92.1** |

Selective prediction with the ensembles, at the validation threshold: error on answered tiles (%) / share answered (%) / AURC (×10⁻³, lower is better):

| condition | small | wide | ResNet-18 |
|---|---|---|---|
| test, clean | 1.4 / 91 / 4.8 | 2.1 / 95 / 4.3 | 2.7 / 96 / 3.3 |
| stain 10° ×1.3 | 1.5 / 77 / 10.6 | 2.0 / 87 / 7.4 | 3.2 / 91 / 8.9 |
| stain 15° ×1.5 | 4.7 / 53 / 58.3 | 6.3 / 65 / 49.9 | 6.5 / 78 / 32.7 |
| blur σ 1.5 | 8.9 / 72 / 58.3 | 8.3 / 83 / 37.9 | 9.8 / 85 / 43.1 |
| JPEG q 10 | 5.7 / 61 / 56.0 | 8.3 / 73 / 49.7 | 9.7 / 81 / 43.5 |
| noise σ 16 * | 3.9 / 73 / 26.5 | 7.1 / 74 / 40.5 | 4.0 / 89 / 12.1 |

### What the results say

1. **Ensembling and TTA give small, consistent gains** for the robust model: averaged over the 13 conditions, TTA adds 0.4 points and the 3-seed ensemble 1.0; together 1.2, most on the strongest stain shift (73.9% → 80.0%). For the plain CNN they do nothing useful under shift (stain 10°: 24.4% single, 22.6% ensemble): averaging models that are wrong in the same way does not fix the training data.
2. **A bigger model helps where the damage is strongest, not on clean tiles.** ResNet-18's ensemble is best in 6 of 13 conditions and gains most at stain 15° (80.0% → 85.7%), JPEG 10 (79.9% → 82.5%) and held-out noise σ 16 (86.5% → 91.2%); on clean test tiles it is slightly below the small ensemble (95.9% vs 96.2%). The wide CNN is in between and mixed. 40× more parameters bought about 1.4 points on average.
3. **Better ranking, worse promise.** ResNet-18 ranks its errors better (lower AURC in 12 of 13 conditions), yet its validation-chosen threshold transfers worse: 2.7% error on clean test tiles instead of 0.5% (small: 1.4%). It fits the validation tiles more closely (0.9% validation error vs 1.8%), so the threshold is set lower (0.69 vs 0.81) and answers more test tiles. Ranking quality and threshold calibration are different properties; the threshold has to be recalibrated on data from the target site.
4. **For deployment the small model stays.** The phone app runs one small robust CNN (int8, 0.29 M parameters); ResNet-18 is the most accurate model here but 40× larger, and the ensemble costs 24 forward passes per tile.

---

## Part 4 — Real external data

All shifts in parts 2 and 3 are simulated. This part is the check on real images: 5,000 H&E tiles from an earlier, separately published dataset ([Kather et al. 2016](https://zenodo.org/records/53169)), never used for training, tuning or thresholds. The class mapping was fixed before any model was run and is documented in [`src/external_eval.py`](src/external_eval.py); the 625 "complex stroma" tiles have no PathMNIST class and are left out of the accuracies. The two datasets come from the same research group, and I could not verify that no patient or lab is shared, so this is an independent dataset, not proof of a new hospital. The tiles come from only 10 source slides (file names), so the effective sample is far smaller than 5,000. These tiles are darker than PathMNIST, and about 1.5× more magnified after resizing to 64×64.

3-seed ensemble + TTA, % ([`results/week4/external_eval.json`](results/week4/external_eval.json)); error / answered uses the threshold set for 0.5% error on validation:

| model | PathMNIST test | **external** | external, tissue classes only (mean recall) | tumour | stroma | lymph. | debris/mucus | mucosa | adipose | empty | error / answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 93.2 | 10.7 | 12.5 | 0 | 8 | 0 | 67 | 0 | 1 | 0 | 89.4 / 94 |
| macenko | 92.7 | 58.6 | 66.8 | 97 | 91 | 38 | 82 | 81 | 13 | 9 | 31.4 / 63 |
| reinhard | 93.0 | 47.0 | 46.3 | 60 | 73 | 0 | 56 | 36 | 53 | 51 | 45.2 / 61 |
| hedaug | 95.2 | 23.9 | 27.7 | 0 | 43 | 0 | 77 | 1 | 44 | 1 | 75.0 / 59 |
| robust | 96.2 | 57.3 | 50.2 | 36 | 63 | 5 | 91 | 30 | 78 | 100 | 25.0 / 37 |
| robust wide | 95.9 | 55.4 | 48.0 | 24 | 58 | 6 | 93 | 22 | 85 | 100 | 36.4 / 65 |
| robust ResNet-18 | 95.9 | 57.9 | 51.2 | 18 | 68 | 7 | 92 | 38 | 84 | 98 | 32.8 / 73 |

1. **None of these models transfers well.** The robust model falls from 96.2% to 57.3%, the plain CNN from 93.2% to 10.7%. The simulated shifts of part 2 underestimated how hard real data is.
2. **Macenko is as good as robust augmentation here, and better on tissue** (66.8% vs 50.2% mean recall): tumour 97% vs 36%. It fails on fat and empty glass, where there is little stain to estimate. This revises the part-2 conclusion that augmentation is simply the better choice.
3. **A bigger network does not help:** ResNet-18 reaches 57.9%.
4. **The confidence threshold does not protect the user.** The robust ensemble abstains more (it answers 37%), but 25.0% of those answers are wrong, against the 0.5% set on validation.

### Combining the two: Macenko + robust augmentation

Macenko and robust augmentation failed on different external classes, so I trained one more model: normalise every tile with Macenko, then apply the robust augmentation (small CNN, 12 epochs, 3 seeds, everything else unchanged). **This is not a clean held-out result:** the idea came from the external results above. To limit the bias, one configuration was fixed before training and evaluated once, with no tuning afterwards.

3-seed ensemble + TTA, %:

| model | PathMNIST test | mean of 13 simulated conditions | JPEG q 10 | **external** | external, 6 tissue classes (mean recall) | tumour | lymph. | adipose | empty | external error / answered |
|---|---|---|---|---|---|---|---|---|---|---|
| macenko | 92.7 | 57.2 | 12.1 | **58.6** | 66.8 | 97 | 38 | 13 | 9 | 31.4 / 63 |
| robust | 96.2 | 90.6 | 79.9 | **57.3** | 50.2 | 36 | 5 | 78 | 100 | 25.0 / 37 |
| macenko + robust | 94.2 | 85.9 | 52.6 | **82.0** | 79.2 | 96 | 51 | 68 | 99 | 5.6 / 59 |

- **External accuracy rises to 82.0%** (single models: 81.5, 80.8, 79.4). It beats robust on 10 of the 10 source slides and Macenko on 8 ([`src/external_by_slide.py`](src/external_by_slide.py)). Resampling whole slides gives a gain of 24.7 points over robust (95% interval 14.6 to 38.8) and 23.4 over Macenko (6.6 to 39.3).
- **It costs accuracy on familiar data and under JPEG.** Macenko's stain estimate is still damaged by compression: 52.6% at quality 10, against 79.9% for robust alone.
- **Validation would not have chosen it.** Its validation accuracy (97.6%) is below that of the robust model (98.2%). Validation tiles from the training source cannot tell which model transfers.
- **Still not safe:** 5.6% error on answered tiles instead of 0.5%, and only 51% of lymphocyte tiles recognised.

### Images that are not tissue

Share of non-tissue images accepted with confidence, i.e. above the same threshold (%):

| model | CIFAR-10 photos | scikit-image photo crops | IHC-stained tissue (not H&E) |
|---|---|---|---|
| none | 97 | 97 | 100 |
| macenko | 96 | 62 | 0 |
| reinhard | 100 | 84 | 90 |
| hedaug | 89 | 66 | 20 |
| robust | 54 | 40 | 2 |
| robust wide | 69 | 51 | 30 |
| robust ResNet-18 | 66 | 59 | 48 |
| macenko + robust | 19 | 36 | 8 |

Even the best classifier here accepts a fifth to a third of ordinary photos, so a separate input check is needed. [`src/external_app_pipeline.py`](src/external_app_pipeline.py) runs the phone app's full pipeline, including that check, on the same images.

Why the models fail has not been isolated: stain, darkness, magnification, scanner and label definitions all change at once. Any fix chosen after seeing these results needs a new untouched test set, or a split by slide.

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
  shifts.py         stain, blur and JPEG shifts at three severities
  normalize_batch.py  Macenko / Reinhard normalisation of whole arrays, targets from training tiles
  model.py          SmallCNN (with width), ResNet-18 for 64x64, augmentations (stain, robust: stain colour, blur, JPEG simulator), prediction with TTA
  train.py          trains one arm for several seeds (part 2); --model, --width, --epochs, --tag
  evaluate_shift.py test accuracy under every shift (figure 09, shift_results.json)
  plot_training.py  training curves (figure 10)
  shift_examples.py one tile under every condition (figure 11)
  jpeg_chroma_check.py  4:2:0 vs 4:4:4 JPEG diagnostic
  selective.py      selective-prediction metrics: risk-coverage, AURC, thresholds, ECE, energy, temperature
  selective_analysis.py  part 3 (figures 12-13, results/week3/)
  ensemble_tta.py   3-seed ensembles and test-time augmentation, accuracy and selective metrics
  external_eval.py  part 4: all models on Kather 2016 tiles and on non-tissue images (results/week4/)
  external_by_slide.py  part 4: per-slide comparison with a slide-level bootstrap
  external_app_pipeline.py  part 4: the phone app's pipeline on the same images
  make_report.py    builds the 2-page PDF report (report/report.pdf) from results/*.json
report/
  report.pdf        2-page summary of the project
tests/
  test_week1.py     30 tests against OpenCV / scikit-image and hand-worked cases
  test_model.py     6 tests for the CNN and the augmentations, incl. JPEG simulator vs OpenCV
  test_selective.py 8 tests for the selective-prediction metrics
results/
  figures/          all figures in this README
  *.json            every number quoted in this README
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q tests           # 44 tests (6 need PyTorch)
python src/week1_figures.py         # figures 01-07, about 10 s

# real H&E tiles (downloads PathMNIST 64x64, 1.07 GB, from Zenodo)
mkdir -p data/pathmnist
curl -L -o data/pathmnist/pathmnist_64.npz "https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1"
python src/real_he.py               # figure 08, about 20 s

# part 2 (needs PyTorch; a CUDA GPU makes it ~15x faster than a laptop CPU)
for arm in none macenko reinhard hedaug robust; do python src/train.py --arm $arm --seeds 0 1 2; done   # ~65 min on an RTX 3050
python src/evaluate_shift.py        # figure 09, ~5 min
python src/plot_training.py         # figure 10
python src/shift_examples.py        # figure 11
python src/jpeg_chroma_check.py     # JPEG 4:2:0 vs 4:4:4 check
python src/selective_analysis.py    # part 3: figures 12-13, seconds
python src/ensemble_tta.py          # ensembles + TTA for all arms, ~15 min
python src/train.py --arm robust --seeds 0 1 2 --width 1.5 --epochs 30 --tag _w15e30          # ~25 min per seed
python src/train.py --arm robust --seeds 0 1 2 --model resnet18 --epochs 30 --tag _r18e30   # ~27 min per seed
python src/ensemble_tta.py --arms robust --width 1.5 --tag _w15e30
python src/ensemble_tta.py --arms robust --model resnet18 --tag _r18e30
# part 4: unzip Kather_texture_2016_image_tiles_5000.zip (258 MB, https://zenodo.org/records/53169) into DIR
python src/train.py --arm macenko --robust-aug --seeds 0 1 2
python src/external_eval.py --prepare DIR
python src/external_eval.py
python src/external_by_slide.py DIR
python src/ensemble_tta.py --arms macenko --tag _rob
python src/make_report.py          # report/report.pdf (needs Chrome or Edge)
```

Figures 01–07 need only the sample images that ship with scikit-image. Tested on Python 3.12 (CI) and 3.14 (Windows laptop, PyTorch 2.9.1 + CUDA 12.8, RTX 3050 Laptop GPU 4 GB). Dependencies: NumPy, SciPy, OpenCV (headless), scikit-image, Matplotlib, pytest; PyTorch for part 2.

## Limitations

- Most of part 1 uses standard test images and synthetic tiles; only section 8 uses real H&E tiles, at 64×64. The synthetic tiles are deliberately simple (ellipses on smooth noise) so that the correct answer is known; they are not a model of real tissue.
- The coin-counting fix was tuned on the image it is shown on.
- The implementations favour clarity over speed; OpenCV is much faster.
- Part 2 uses mostly one small CNN (plus a wider CNN and a ResNet-18 for the robust arm), 64×64 tiles, one dataset and simulated shifts. The stain shift uses the same stain model as Macenko, which flatters Macenko. Part 4 is the test on real external data, and the results there are much worse.
- The robust arm was designed after the first four arms had been evaluated on the test shifts, so its numbers on stain, blur and JPEG are optimistic; the held-out noise family and the out-of-range strongest levels are the fairer check. Part 4 adds a real external dataset.
- The classifier has no "not tissue" class: it always answers one of the 9 tissue types. In the phone app a photo of a keyboard was classified as adipose tissue, so the app rejects non-tissue images with a separate input check before the classifier. Training with outlier exposure (non-tissue images labelled as "none of the above") would let the model itself abstain.
- Three seeds give a rough spread, not a confidence interval. All conditions were evaluated on the same 7,180 test tiles.
- For a few nearly unstained tiles Macenko's scaling overflows (NumPy warnings) and the output saturates to white; such tiles are rare but not excluded.

## References

1. A. C. Ruifrok, D. A. Johnston. Quantification of histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology*, 23(4), 2001.
2. M. Macenko et al. A method for normalizing histology slides for quantitative analysis. *IEEE ISBI*, 2009.
3. E. Reinhard, M. Ashikhmin, B. Gooch, P. Shirley. Color transfer between images. *IEEE Computer Graphics and Applications*, 21(5), 2001.
4. J. Canny. A computational approach to edge detection. *IEEE TPAMI*, 8(6), 1986.
5. N. Otsu. A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 1979.
6. J. W. Cooley, J. W. Tukey. An algorithm for the machine calculation of complex Fourier series. *Mathematics of Computation*, 19, 1965.
7. J. N. Kather et al. Predicting survival from colorectal cancer histology slides using deep learning. *PLOS Medicine*, 2019. (Source of the PathMNIST tiles.)
8. J. Yang et al. MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 2023.
9. D. Tellez et al. Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. *Medical Image Analysis*, 58, 2019.
10. W. Liu, X. Wang, J. Owens, Y. Li. Energy-based out-of-distribution detection. *NeurIPS*, 2020.
11. Y. Geifman, R. El-Yaniv. Selective classification for deep neural networks. *NeurIPS*, 2017.

## Author

**Osama Shurrab** · BSc Mobile Computing, Islamic University of Gaza · [GitHub](https://github.com/OsamaHamad123)

Released under the [MIT License](LICENSE).
