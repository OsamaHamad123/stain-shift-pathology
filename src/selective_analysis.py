"""Part 3: selective prediction under shift, from the logits saved by
evaluate_shift.py (no model is run here).

For every arm, seed and test condition:
- accuracy, ECE after temperature scaling (temperature fitted on clean validation);
- AURC (area under the risk-coverage curve) for three confidence scores:
  max softmax (MSP), MSP after temperature scaling, and the energy score;
- the abstention threshold that gives a target risk of 0.5% on clean
  validation, applied unchanged to the test condition: what coverage and what
  error does it really give?
- shift detection: AUROC for telling shifted test tiles from clean test tiles
  by the confidence score alone.

Writes results/week3/selective_results.json and figures 12-13.
Run: python src/selective_analysis.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import selective as S
import shifts
from evaluate_shift import COLORS, LABELS
from model import ROOT
from normalize_batch import ARMS

TARGET_RISK = 0.005
CURVE_ARM = "robust"


def scores(logits: np.ndarray, t: float) -> dict:
    return {"msp": S.softmax(logits, 1.0).max(1), "msp_t": S.softmax(logits, t).max(1),
            "energy": S.energy_score(logits)}


def analyse(path):
    d = np.load(path)
    val_y, test_y = d["val_labels"], d["test_labels"]
    v = d["val_clean"].astype(np.float64)
    t = S.fit_temperature(v, val_y)
    v_correct = v.argmax(1) == val_y
    v_sc = scores(v, t)
    thr = {k: S.threshold_for_target_risk(s, v_correct, TARGET_RISK) for k, s in v_sc.items()}
    clean_sc = None
    res = {"temperature": t, "thresholds": thr, "conditions": {}}
    for name, level in shifts.conditions():
        cond = f"{name}{level}" if level else name
        lg = d[cond].astype(np.float64)
        correct = lg.argmax(1) == test_y
        sc = scores(lg, t)
        if cond == "clean":
            clean_sc = sc
        r = {"accuracy": float(correct.mean()),
             "ece_t": S.ece(sc["msp_t"], correct),
             "oracle_aurc": S.oracle_aurc(correct)}
        for k, s in sc.items():
            cov, risk = S.apply_threshold(s, correct, thr[k])
            r[k] = {"aurc": S.aurc(s, correct), "coverage": cov, "risk": risk}
            if cond != "clean":
                r[k]["shift_auroc"] = S.auroc(clean_sc[k], s)
        res["conditions"][cond] = r
    return res


def mean_std(vals):
    vals = np.array(vals, dtype=float)
    return {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}


def main():
    out = ROOT / "results" / "week3"
    out.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for arm in ARMS:
        for f in sorted((ROOT / "results" / "week2" / "logits").glob(f"{arm}_s*.npz")):
            per_seed.setdefault(arm, {})[int(f.stem.split("_s")[-1])] = analyse(f)
    summary = {}
    for arm, seeds in per_seed.items():
        runs = list(seeds.values())
        summary[arm] = {"temperature": mean_std([r["temperature"] for r in runs]), "conditions": {}}
        for cond in runs[0]["conditions"]:
            c = [r["conditions"][cond] for r in runs]
            s = {k: mean_std([x[k] for x in c]) for k in ("accuracy", "ece_t", "oracle_aurc")}
            for k in ("msp", "msp_t", "energy"):
                s[k] = {m: mean_std([x[k][m] for x in c]) for m in c[0][k]}
            summary[arm]["conditions"][cond] = s
    (out / "selective_results.json").write_text(json.dumps(
        {"target_risk_on_validation": TARGET_RISK, "per_seed": per_seed, "summary": summary}, indent=2))

    # Figure 12: the error the validation-chosen threshold really gives.
    fams = list(shifts.SHIFTS)
    fig, axes = plt.subplots(1, len(fams), figsize=(3.75 * len(fams), 3.8), sharey=True)
    for ax, name in zip(axes, fams):
        keys = ["clean"] + [f"{name}{lv}" for lv in (1, 2, 3)]
        for arm in summary:
            m = np.array([summary[arm]["conditions"][k]["msp_t"]["risk"]["mean"] for k in keys]) * 100
            s = np.array([summary[arm]["conditions"][k]["msp_t"]["risk"]["std"] for k in keys]) * 100
            ax.errorbar(range(4), m, yerr=s, color=COLORS[arm], lw=2, marker="o", ms=5, capsize=3,
                        label=LABELS[arm])
        ax.axhline(TARGET_RISK * 100, color="k", ls="--", lw=1)
        ticks = ["clean"] + [str(v) if name != "stain" else f"{v[0]:.0f}°×{v[1]}" for v in shifts.LEVELS[name]]
        ax.set_xticks(range(4), ticks, fontsize=8)
        ax.set_title({"stain": "stain shift", "blur": "blur (σ px)", "jpeg": "JPEG quality",
                      "noise": "noise σ (held out)"}[name], fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("error on accepted tiles (%)")
    axes[0].text(0.05, TARGET_RISK * 100 + 1.5, "promised on validation: 0.5%", fontsize=8)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "12_threshold_under_shift.png", dpi=130)

    # Figure 13: risk-coverage curves, one arm, seed 0, MSP (solid) vs energy (dashed).
    d = np.load(ROOT / "results" / "week2" / "logits" / f"{CURVE_ARM}_s0.npz")
    t = per_seed[CURVE_ARM][0]["temperature"]
    fig, ax = plt.subplots(figsize=(5.6, 4))
    cmap = {"clean": "#222222", "stain2": "#c0392b", "blur2": "#2471a3", "jpeg2": "#ca6f1e", "noise2": "#7d3c98"}
    for cond, col in cmap.items():
        lg = d[cond].astype(np.float64)
        correct = lg.argmax(1) == d["test_labels"]
        for k, ls in (("msp_t", "-"), ("energy", "--")):
            cov, risk = S.risk_coverage_curve(scores(lg, t)[k], correct)
            ax.plot(cov * 100, risk * 100, ls, color=col, lw=1.6,
                    label=f"{cond} ({'softmax' if k == 'msp_t' else 'energy'})")
    ax.set_xlabel("coverage: share of tiles answered (%)")
    ax.set_ylabel("error on answered tiles (%)")
    ax.set_title(f"risk-coverage, {LABELS[CURVE_ARM]}, seed 0", fontsize=10)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "13_risk_coverage.png", dpi=130)

    for arm in summary:
        c = summary[arm]["conditions"]
        print(arm, "T=%.2f" % summary[arm]["temperature"]["mean"])
        for cond in c:
            x = c[cond]
            print(f"  {cond:8s} acc {100 * x['accuracy']['mean']:5.1f}  "
                  f"cov {100 * x['msp_t']['coverage']['mean']:5.1f}  risk {100 * x['msp_t']['risk']['mean']:5.1f}  "
                  f"AURC msp {100 * x['msp']['aurc']['mean']:5.2f} msp_t {100 * x['msp_t']['aurc']['mean']:5.2f} "
                  f"energy {100 * x['energy']['aurc']['mean']:5.2f}  ECE {100 * x['ece_t']['mean']:4.1f}  "
                  f"shiftAUROC {x['msp_t'].get('shift_auroc', {}).get('mean', float('nan')):.2f}")


if __name__ == "__main__":
    main()
