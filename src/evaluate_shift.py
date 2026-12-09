"""Evaluate every trained model on the clean test set and under every shift.

For each condition the raw test tiles are shifted once; each arm then applies
its own normalisation (none / Macenko / Reinhard) to the shifted tiles, exactly
as it would to new slides from another lab. Saves:

- results/week2/logits/{arm}_s{seed}.npz  test logits per condition, clean
  validation logits and labels (used by part 3)
- results/week2/shift_results.json        accuracies per arm, seed, condition
- results/figures/09_accuracy_under_shift.png

Run after training all arms: python src/evaluate_shift.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import normalize_batch as nb
import shifts
from model import ROOT, SmallCNN, load_split, predict_logits

COLORS = {"none": "#257de0", "macenko": "#f47230", "reinhard": "#00b894", "hedaug": "#f2a600", "robust": "#8e44ad"}
LABELS = {"none": "no normalisation", "macenko": "Macenko", "reinhard": "Reinhard",
          "hedaug": "stain augmentation", "robust": "robust augmentation"}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x, _ = load_split("train")
    targets = nb.fit_targets(train_x)
    del train_x
    test_x, test_y = load_split("test")
    val_x, val_y = load_split("val")

    models = {}
    for arm in nb.ARMS:
        for ckpt in sorted((ROOT / "checkpoints").glob(f"cnn_{arm}_s*.pt")):
            m = SmallCNN().to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            models[(arm, int(ckpt.stem.split("_s")[-1]))] = m
    if not models:
        raise SystemExit("no checkpoints found; run src/train.py first")

    logits = {k: {} for k in models}
    unchanged = {}
    for arm in nb.ARMS:   # clean validation logits, for part 3's thresholds
        v, _ = nb.normalize(val_x, arm, targets)
        for (a, seed), m in models.items():
            if a == arm:
                logits[(a, seed)]["val_clean"] = predict_logits(m, v, device)
    for name, level in shifts.conditions():
        cond = f"{name}{level}" if level else name
        shifted, fail_shift = shifts.apply(test_x, name, level)
        unchanged[cond] = {"shift": fail_shift}
        for arm in nb.ARMS:
            x, fail_norm = nb.normalize(shifted, arm, targets)
            unchanged[cond][arm] = fail_norm
            for (a, seed), m in models.items():
                if a == arm:
                    logits[(a, seed)][cond] = predict_logits(m, x, device)
        print("done", cond, flush=True)

    out = ROOT / "results" / "week2"
    (out / "logits").mkdir(parents=True, exist_ok=True)
    acc = {}
    for (arm, seed), d in logits.items():
        np.savez_compressed(out / "logits" / f"{arm}_s{seed}.npz", test_labels=test_y,
                            val_labels=val_y, **{k: v.astype(np.float16) for k, v in d.items()})
        acc.setdefault(arm, {})[seed] = {k: float((v.argmax(1) == (val_y if k == "val_clean" else test_y)).mean())
                                         for k, v in d.items()}
    summary = {}
    for arm, by_seed in acc.items():
        conds = next(iter(by_seed.values())).keys()
        summary[arm] = {c: {"mean": float(np.mean([s[c] for s in by_seed.values()])),
                            "std": float(np.std([s[c] for s in by_seed.values()], ddof=1))
                            if len(by_seed) > 1 else 0.0,
                            "n_seeds": len(by_seed)} for c in conds}
    (out / "shift_results.json").write_text(json.dumps(
        {"levels": shifts.LEVELS, "per_seed": acc, "summary": summary,
         "tiles_left_unchanged": unchanged, "test_tiles": int(len(test_y))}, indent=2))

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, name in zip(axes, shifts.SHIFTS):
        xs = [0, 1, 2, 3]
        for arm in nb.ARMS:
            if arm not in summary:
                continue
            keys = ["clean"] + [f"{name}{lv}" for lv in (1, 2, 3)]
            m = np.array([summary[arm][k]["mean"] for k in keys]) * 100
            s = np.array([summary[arm][k]["std"] for k in keys]) * 100
            ax.errorbar(xs, m, yerr=s, color=COLORS[arm], lw=2, marker="o", ms=6, capsize=3,
                        label=LABELS[arm])
        ticks = ["clean"] + [str(v) if name != "stain" else f"{v[0]:.0f}°×{v[1]}" for v in shifts.LEVELS[name]]
        ax.set_xticks(xs, ticks, fontsize=8)
        ax.set_title({"stain": "stain shift (rotation × amount)", "blur": "blur (σ px)",
                      "jpeg": "JPEG quality", "noise": "noise σ (held out)"}[name], fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "09_accuracy_under_shift.png", dpi=130)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
