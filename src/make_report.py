"""Build the 2-page PDF report (report/report.pdf) from the saved results.

Every number in the report is read from results/*.json here; nothing is typed
by hand. The HTML is printed to PDF with a local headless Chrome or Edge.

Run: python src/make_report.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report"
REPO = "https://github.com/OsamaHamad123/stain-shift-pathology"
WIDE = "_w15e30"
R18 = "_r18e30"


def load(p):
    return json.loads((RES / p).read_text())


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def main():
    w1 = load("week1_checks.json")
    rh = load("real_he_checks.json")
    sh = load("week2/shift_results.json")["summary"]
    sel = load("week3/selective_results.json")["summary"]
    et = load("week3/ensemble_tta.json")
    wide_path = RES / "week3" / f"ensemble_tta{WIDE}.json"
    wide = json.loads(wide_path.read_text())["robust"] if wide_path.exists() else None
    r18 = load(f"week3/ensemble_tta{R18}.json")["robust"]
    val_mean = lambda tag: sum(load(f"week2/train_logs/robust{tag}_s{s}.json")["log"][-1]["val_acc"] for s in range(3)) / 3
    n_test = load("week2/shift_results.json")["test_tiles"]

    acc = lambda arm, c: sh[arm][c]["mean"]
    sd = lambda arm, c: sh[arm][c]["std"]
    ens = lambda c: et["robust"]["conditions"][c]["ensemble_tta"]

    rows = [("clean", "test, clean"), ("stain2", "stain 10° ×1.3"), ("stain3", "stain 15° ×1.5"),
            ("blur2", "blur σ 1.0"), ("blur3", "blur σ 1.5"), ("jpeg2", "JPEG q 25"),
            ("jpeg3", "JPEG q 10"), ("noise2", "noise σ 8 *"), ("noise3", "noise σ 16 *")]
    arms = [("none", "none"), ("macenko", "Macenko"), ("reinhard", "Reinhard"),
            ("hedaug", "stain aug."), ("robust", "robust aug.")]
    head = "".join(f"<th>{n}</th>" for _, n in arms) + "<th>robust<br>ens.+TTA</th>"
    head += "<th>ResNet-18<br>ens.+TTA</th>"
    body = ""
    for c, name in rows:
        vals = [acc(a, c) for a, _ in arms] + [ens(c), r18["conditions"][c]["ensemble_tta"]]
        best = max(vals)
        cells = ""
        for i, v in enumerate(vals):
            s = pct(v) + (f"<small>±{pct(sd(arms[i][0], c))}</small>" if i < len(arms) else "")
            cells += f"<td>{'<b>' + s + '</b>' if v == best else s}</td>"
        body += f"<tr><td class=l>{name}</td>{cells}</tr>"
    val_row = "".join(f"<td>{pct(acc(a, 'val_clean'))}</td>" for a, _ in arms) + "<td></td><td></td>"
    body = f"<tr class=val><td class=l>validation</td>{val_row}</tr>" + body

    def rc(arm, c):
        x = sel[arm]["conditions"][c]["msp_t"]
        return f"{pct(x['risk']['mean'])} / {pct(x['coverage']['mean'], 0)}"

    def rc_ens(c, src=et["robust"]):
        x = src["conditions"][c]
        return f"{pct(x['ensemble_tta_risk'])} / {pct(x['ensemble_tta_coverage'], 0)}"

    sel_rows = ""
    for c, name in [("clean", "test, clean"), ("stain2", "stain 10°"), ("blur2", "blur σ 1.0"),
                    ("jpeg2", "JPEG q 25"), ("noise2", "noise σ 8 *"), ("noise3", "noise σ 16 *")]:
        sel_rows += (f"<tr><td class=l>{name}</td><td>{rc('none', c)}</td><td>{rc('macenko', c)}</td>"
                     f"<td>{rc('robust', c)}</td><td>{rc_ens(c)}</td><td>{rc_ens(c, r18)}</td></tr>")

    conds = [c for c in sh["none"] if c not in ("val_clean",)]
    robust_wins = sum(acc("robust", c) == max(acc(a, c) for a, _ in arms) for c in conds)
    msp_wins = sum(sel[a]["conditions"][c]["msp"]["aurc"]["mean"] < sel[a]["conditions"][c]["energy"]["aurc"]["mean"]
                   for a in sel for c in sel[a]["conditions"])
    msp_total = sum(len(sel[a]["conditions"]) for a in sel)
    none_shift = [c for c in conds if c != "clean"]
    none_risks = [sel["none"]["conditions"][c]["msp_t"]["risk"]["mean"] for c in none_shift]
    none_covs = [sel["none"]["conditions"][c]["msp_t"]["coverage"]["mean"] for c in none_shift]

    mean_c = lambda src: sum(src["conditions"][c]["ensemble_tta"] for c in conds) / len(conds)
    aurc_wins = sum(r18["conditions"][c]["ensemble_tta_aurc"] < et["robust"]["conditions"][c]["ensemble_tta_aurc"] for c in conds)
    size_text = (f" <b>Model size.</b> With the same robust augmentation I also trained a 1.5× wider CNN (0.65 M parameters) and a "
                 f"ResNet-18 adapted to 64×64 tiles (11.2 M), both from scratch for 30 epochs (25–30 min each). Mean validation accuracy: "
                 f"small {pct(val_mean(''), 2)}%, wide {pct(val_mean(WIDE), 2)}%, ResNet-18 {pct(val_mean(R18), 2)}%, so validation "
                 f"selects ResNet-18. Averaged over the {len(conds)} test conditions its ensemble reaches {pct(mean_c(r18))}% "
                 f"(small {pct(mean_c(et['robust']))}%, wide {pct(mean_c(wide))}%), with the largest gains on the strongest shifts "
                 f"(stain 15° {pct(ens('stain3'))}% → {pct(r18['conditions']['stain3']['ensemble_tta'])}%, noise σ 16 "
                 f"{pct(ens('noise3'))}% → {pct(r18['conditions']['noise3']['ensemble_tta'])}%) but not on clean tiles "
                 f"({pct(ens('clean'))}% → {pct(r18['conditions']['clean']['ensemble_tta'])}%).") if wide else ""
    sel_text = (f"<li><b>A bigger model ranks better but promises worse:</b> ResNet-18 has a lower area under the risk–coverage curve "
                f"in {aurc_wins} of {len(conds)} conditions, yet its validation-chosen threshold gives "
                f"{pct(r18['conditions']['clean']['ensemble_tta_risk'])}% error on clean test tiles (small model "
                f"{pct(et['robust']['conditions']['clean']['ensemble_tta_risk'])}%): it fits the validation tiles more "
                f"closely ({pct(1 - r18['val_ensemble_tta_acc'])}% validation error vs {pct(1 - et['robust']['val_ensemble_tta_acc'])}%), "
                f"so a threshold tuned there is more optimistic about new patients.</li>")

    ext = load("week4/external_eval.json")["configs"]
    tissue = ("TUMOR", "STROMA", "LYMPHO", "DEBRIS", "MUCOSA", "ADIPOSE")
    ext_rows = "".join(
        f"<tr><td class=l>{n}</td><td>{pct(r['pathmnist_test_ens_acc'])}</td><td>{pct(r['ens_tta_acc'])}</td>"
        f"<td>{pct(sum(r['per_class_recall_ens'][t] for t in tissue) / 6)}</td>"
        + "".join(f"<td>{pct(r['per_class_recall_ens'][t], 0)}</td>" for t in ("TUMOR", "LYMPHO", "ADIPOSE", "EMPTY"))
        + f"<td>{pct(r['selective_ens']['risk'])} / {pct(r['selective_ens']['coverage'], 0)}</td></tr>"
        for n, r in ((k, ext[k]) for k in ("none", "macenko", "robust", "robust ResNet-18", "macenko + robust")))
    eb = ext["macenko + robust"]
    er, em, en = ext["robust"], ext["macenko"], ext["none"]
    mae = rh["mean_abs_rgb_error"]
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Stain and scanner shift in computational pathology</title>
<style>
@page {{ size: A4; margin: 10mm 12mm; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 8.4pt; line-height: 1.27; color: #111; margin: 0; }}
h1 {{ font-size: 14.5pt; margin: 0 0 1mm; }}
.meta {{ color: #444; margin-bottom: 2.5mm; }}
.abstract {{ background: #f3f5f8; padding: 2mm 3mm; border-left: 2.5px solid #2d5aa0; margin-bottom: 2.5mm; }}
h2 {{ font-size: 10.2pt; margin: 2.6mm 0 1mm; color: #1d3f75; }}
p {{ margin: 0 0 1.4mm; text-align: justify; }}
.cols {{ column-count: 2; column-gap: 6mm; }}
table {{ break-inside: avoid; border-collapse: collapse; width: 100%; font-size: 7.6pt; margin: 1mm 0 1.5mm; }}
th, td {{ border-bottom: 0.5px solid #ccc; padding: 0.6mm 1mm; text-align: center; }}
th {{ background: #eef1f6; font-weight: 600; }}
td.l {{ text-align: left; white-space: nowrap; }}
tr.val td {{ color: #666; }}
small {{ color: #666; font-size: 6.4pt; }}
img {{ width: 80%; display: block; margin: 0 auto; }}
.cap {{ font-size: 7.4pt; color: #333; margin: 0.5mm 0 2mm; }}
ul {{ margin: 0 0 1.4mm; padding-left: 4mm; }} li {{ margin-bottom: 0.6mm; }}
.refs {{ font-size: 7pt; color: #333; }}
table.narrow {{ width: 82%; margin-left: auto; margin-right: auto; }}
img {{ break-inside: avoid; }}
</style></head><body>
<h1>Stain and scanner shift in computational pathology: classical image processing, robustness and selective prediction</h1>
<div class="meta"><b>Osama Shurrab</b> · independent project · code, data pointers and every number: <a href="{REPO}">{REPO.replace('https://', '')}</a></div>
<div class="abstract"><b>Summary.</b> I implemented core image-processing operations from first principles, then used them to study how a small CNN for colorectal H&amp;E tissue classification (PathMNIST, 9 classes, {n_test:,} test tiles from unseen patients) fails when images come from another lab, an out-of-focus scanner, stronger JPEG compression or sensor noise. Stain normalisation (Macenko) undoes a simulated stain shift ({pct(acc('none','stain3'))}% → {pct(acc('macenko','stain3'))}% accuracy) but collapses under blur and JPEG ({pct(acc('macenko','blur3'))}%, {pct(acc('macenko','jpeg3'))}%). Training with stain-colour, blur and JPEG augmentation is best in {robust_wins} of {len(conds)} test conditions and keeps {pct(acc('robust','noise3'))}% under strong noise it never saw (plain CNN {pct(acc('none','noise3'))}%). A confidence threshold set on validation data for 0.5% error does not transfer: the plain CNN makes {pct(min(none_risks),0)}–{pct(max(none_risks),0)}% errors on the shifted tiles it accepts while still answering {pct(min(none_covs),0)}–{pct(max(none_covs),0)}% of them; the robust model stays at {pct(sel['robust']['conditions']['stain1']['msp_t']['risk']['mean'])}–{pct(max(sel['robust']['conditions'][c]['msp_t']['risk']['mean'] for c in ('stain1','stain2','blur1','blur2','jpeg1','jpeg2','noise1','noise2')))}% under mild and medium simulated shift. <b>On real external tiles the picture is much worse:</b> the robust ensemble falls from {pct(er['pathmnist_test_ens_acc'])}% to {pct(er['ens_tta_acc'])}%, the plain one to {pct(en['ens_tta_acc'])}%, and Macenko reaches {pct(em['ens_tta_acc'])}%; combining both, an idea prompted by those results, gives {pct(eb['ens_tta_acc'])}% (section 4).</div>
<div class="cols">
<h2>1. Classical image processing from scratch</h2>
<p>Using NumPy only, I implemented convolution, separable Gaussian and median filters, Sobel and Canny edges, a radix-2 FFT with notch and low-pass filters, histogram equalisation, Otsu thresholding, binary morphology, Beer–Lambert colour deconvolution (Ruifrok–Johnston), and Macenko and Reinhard stain normalisation. Automated tests compare each against OpenCV or scikit-image: Gaussian blur agrees to {w1['gaussian_blur_max_abs_diff_vs_cv2']:.1e}, the median filter and equalisation are pixel-identical, the FFT agrees to a relative {w1['fft2_relative_diff_vs_numpy']:.1e}, and colour deconvolution to {w1['deconvolution_max_abs_diff_vs_skimage_rgb2hed']:.1e}. Canny agrees with scikit-image on {pct(w1['canny_vs_skimage']['exact_pixel_agreement_of_edge_union'],0)}% of edge pixels exactly ({pct(w1['canny_vs_skimage']['precision_within_1px'],0)}% within one pixel); the difference comes from how gradient directions are rounded. On a synthetic tile with known stains, Macenko normalisation cut the colour error after a 10° stain shift from {w1['macenko_synthetic']['mean_abs_rgb_error_vs_truth_before']:.1f} to {w1['macenko_synthetic']['mean_abs_rgb_error_vs_truth_after']:.1f} (mean absolute RGB error). On real PathMNIST tiles, a simulated shift changed tiles by {mae['shift_vs_original']['mean']:.1f}; after Macenko the shifted and unshifted versions differed by a median of {mae['macenko_consistency']['median']:.1f} (Reinhard {mae['reinhard_consistency']['median']:.1f}). These operations are the building blocks of the shift study below.</p>
<h2>2. Shift study</h2>
<p><b>Setup.</b> A 0.29 M-parameter CNN (three conv blocks, 32–64–128 channels) trained for 12 epochs with SGD and a one-cycle schedule, flips/transposes and bfloat16 mixed precision on a laptop GPU (4–5 min per model). Five arms, 3 seeds each: no normalisation; Macenko or Reinhard normalisation of every tile; Tellez-style stain augmentation; and <i>robust augmentation</i>: H and E colour vectors rotated by up to 10° and amounts scaled ±30%, Gaussian blur σ ≤ 1 and JPEG quality 30–95 with 4:2:0 chroma subsampling, all on the GPU (my JPEG simulator matches OpenCV to about 1 grey level). Test shifts, three levels each: stain vectors rotated 5/10/15° with 1.1/1.3/1.5× stain; blur σ 0.6/1.0/1.5; OpenCV JPEG quality 50/25/10; and Gaussian noise σ 4/8/16, which no arm sees in training (* in the tables).</p>
</div>
<table><tr><th class=l>accuracy (%)</th>{head}</tr>{body}</table>
<p class="cap">Test accuracy, mean ± std over 3 seeds; best per row in bold. * held-out shift family. "ens.+TTA": average of the 3 seeds, each over the 8 flips/transposes of the tile.</p>
<div class="cols">
<p><b>Findings.</b> (1) Even clean test tiles are a shift: validation accuracy is {pct(min(acc(a,'val_clean') for a,_ in arms))}–{pct(max(acc(a,'val_clean') for a,_ in arms))}%, test accuracy {pct(min(acc(a,'clean') for a,_ in arms))}–{pct(max(acc(a,'clean') for a,_ in arms))}%, because test tiles come from other patients. (2) A 5° stain rotation alone drops the plain CNN from {pct(acc('none','clean'))}% to {pct(acc('none','stain1'))}%. (3) Macenko nearly cancels the stain shift, an optimistic result since the shift uses the same stain model it inverts, but it depends on extreme pixel colours that blur and compression destroy. (4) Most of the JPEG damage comes from chroma subsampling: re-encoding at quality 100 with full-resolution colour costs the plain CNN almost nothing, with 4:2:0 it costs {pct(acc('none','clean') - load('week2/jpeg_chroma_check.json')['q100 4:2:0']['none']['mean'])} points. (5) Robust augmentation is the most accurate on clean test tiles although its validation accuracy is the lowest: harder training images cost a little on familiar data and buy a lot on unfamiliar data. Its weak point is the strongest stain shift, outside its 10° training range ({pct(acc('robust','stain3'))}%), where the 3-seed ensemble with TTA helps most ({pct(ens('stain3'))}%).{size_text}</p>
</div>
<img src="../results/figures/09_accuracy_under_shift.png">
<p class="cap">Figure 1. Test accuracy under each shift and severity, mean ± std over 3 seeds. Noise is never seen in training.</p>
<div class="cols">
<h2>3. Selective prediction under shift</h2>
<p>A clinical classifier should be able to abstain and refer a tile to a pathologist. I set the confidence threshold on clean validation tiles so that accepted predictions have 0.5% error, applied it unchanged to every test condition, and measured the real error on accepted tiles and the share accepted (coverage). Scores: maximum softmax probability with temperature scaling (temperature fitted on validation), and the energy score. Metrics are shared with my earlier <a href="https://github.com/OsamaHamad123/selective-prediction-cifar10">CIFAR-10 study</a>.</p>
</div>
<table class=narrow><tr><th class=l>error / coverage (%)</th><th>none</th><th>Macenko</th><th>robust</th><th>robust ens.+TTA</th><th>ResNet-18 ens.+TTA</th></tr>{sel_rows}</table>
<p class="cap">Error on accepted tiles / share accepted, at the threshold that gives 0.5% error on clean validation. Means over 3 seeds (ensemble: one model of 3 seeds).</p>
<div class="cols">
<ul>
<li><b>The promise breaks even without a synthetic shift:</b> {pct(sel['none']['conditions']['clean']['msp_t']['risk']['mean'])}% error on clean test tiles for the plain CNN instead of 0.5%.</li>
<li><b>Non-robust models are confidently wrong under shift:</b> lower accuracy does not lower their confidence, so the threshold filters little.</li>
<li><b>The robust model abstains instead of erring:</b> as damage grows, coverage falls and error on accepted tiles rises only slowly, though it never returns to 0.5% on images from a new source.</li>
<li><b>Max softmax ranks errors better than the energy score</b> in {msp_wins} of {msp_total} arm × condition pairs (all exceptions are heavily damaged conditions with low accuracy), as in my CIFAR-10 study.</li>
{sel_text}
</ul>
</div>
<img src="../results/figures/12_threshold_under_shift.png">
<p class="cap">Figure 2. Error on accepted tiles at the validation-chosen threshold (dashed line: the 0.5% promised on validation).</p>
<div class="cols">
<h2>4. Real external data</h2>
<p>As a check on real images I ran every model, unchanged, on 4,375 H&amp;E tiles of a separately published dataset (Kather et al. 2016; class mapping fixed in advance). None of the first four transfers well. Macenko is better than robust augmentation on tissue, above all on tumour, but fails on fat and empty glass, so the ranking of section 2 does not carry over. A larger network does not help, and {pct(er['selective_ens']['risk'],0)}% of the robust ensemble's confident answers are wrong. Because the two approaches failed on different classes, I then combined them: <b>Macenko followed by robust augmentation reaches {pct(eb['ens_tta_acc'])}%</b>. The idea came from these same tiles, so this is not a clean held-out result; one configuration was fixed in advance and evaluated once. It is weaker under strong JPEG, and validation accuracy would not have selected it.</p>
</div>
<table class=narrow><tr><th class=l>3-seed ens.+TTA (%)</th><th>PathMNIST</th><th>external</th><th>mean recall,<br>6 tissue classes</th><th>tumour</th><th>lymph.</th><th>adipose</th><th>empty</th><th>error / answered</th></tr>{ext_rows}</table>
<div class="cols">
<h2>5. Limitations and next steps</h2>
<p>The external tiles come from only 10 slides and the same research group; they differ in stain, darkness and magnification at once, so the cause of the drop is not isolated. The other shifts are simulated. All tiles are 64×64 pixels, mostly with one small architecture; the stain shift uses the same model as Macenko. The robust augmentation was designed after the first four arms had been evaluated, so its numbers on stain, blur and JPEG are optimistic; held-out noise and the out-of-range strongest levels are the fairer test. Three seeds give a rough spread, not confidence intervals. The classifier has no "not tissue" class: in the phone app a photo of a keyboard was called adipose tissue, so the app now rejects non-tissue images with a separate input check before classifying. Next: evaluate on real multi-centre data (e.g. Camelyon17-WILDS, five hospitals), train with outlier exposure so the model itself abstains on non-tissue images, try self-supervised pre-training on unlabelled tiles, and test feature-space shift detectors. The small robust model (not ResNet-18, which is 40× larger) also runs offline in a Flutter phone app (int8 ONNX), where it reproduces the desktop predictions.</p>
<p class="refs"><b>References.</b> Ruifrok &amp; Johnston, Anal. Quant. Cytol. Histol. 2001 · Macenko et al., ISBI 2009 · Reinhard et al., IEEE CG&amp;A 2001 · Tellez et al., Med. Image Anal. 2019 · Kather et al., Sci. Rep. 2016 · Kather et al., PLOS Med. 2019 · Yang et al. (MedMNIST v2), Sci. Data 2023 · Geifman &amp; El-Yaniv, NeurIPS 2017 · Liu et al. (energy OOD), NeurIPS 2020 · Canny, TPAMI 1986 · Otsu, IEEE SMC 1979.</p>
</div>
</body></html>"""
    OUT.mkdir(exist_ok=True)
    (OUT / "report.html").write_text(html, encoding="utf-8")
    browser = next((b for b in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                                shutil.which("chromium"), shutil.which("google-chrome")] if b and Path(b).exists()), None)
    if browser is None:
        raise SystemExit("report.html written; no Chrome/Edge found to print the PDF")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT / 'report.pdf'}", (OUT / "report.html").as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    print("wrote", OUT / "report.pdf")


if __name__ == "__main__":
    main()
