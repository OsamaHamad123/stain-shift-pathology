"""Part-1 operations on real H&E tiles (PathMNIST, 64x64).

Two questions:
1. Do the stain colours of the PathMNIST training tiles (NCT-CRC-HE-100K) and
   test tiles (CRC-VAL-HE-7K, a different set of patients) differ? Measured as
   the angle between each tile's Macenko stain vectors and the median training
   vectors.
2. If a known stain shift is applied to real tiles, do Macenko and Reinhard
   undo it? A good normaliser gives the same output whether or not the tile was
   shifted, so the main measure is |norm(shifted) - norm(original)|.

Writes results/figures/08_real_he.png and results/real_he_checks.json.
Run: python src/real_he.py   (needs data/pathmnist/pathmnist_64.npz)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stain
import synthetic

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pathmnist" / "pathmnist_64.npz"
BLUE, ORANGE = "#257de0", "#f47230"
N_TILES = 500
SHIFT_DEGREES, SHIFT_SCALE = 10.0, 1.3


def load(n: int, seed: int = 0):
    with np.load(DATA, allow_pickle=False) as d:   # never unpickle downloaded data
        rng = np.random.default_rng(seed)
        out = {}
        for split in ("train", "test"):
            imgs = d[f"{split}_images"]
            idx = np.sort(rng.choice(len(imgs), n, replace=False))
            out[split] = imgs[idx]
            out[f"{split}_size"] = len(imgs)
    return out


def tile_vectors(tiles):
    """Macenko stain matrix of every tile; None where it cannot be estimated
    (tiles with too few stained pixels, e.g. fat or background)."""
    res = []
    for t in tiles:
        try:
            res.append(stain.macenko_stain_matrix(t))
        except ValueError:
            res.append(None)
    return res


def mae(a, b):
    return float(np.abs(a.astype(float) - b.astype(float)).mean())


def main():
    d = load(N_TILES)
    checks = {"dataset": "PathMNIST 64x64 (MedMNIST v2)",
              "tiles_per_split": N_TILES,
              "split_sizes": {"train": d["train_size"], "test": d["test_size"]}}

    # 1. Natural stain differences between the training and test sets.
    vecs = {s: tile_vectors(d[s]) for s in ("train", "test")}
    ok_train = np.array([v for v in vecs["train"] if v is not None])
    ref = stain.unit_rows(np.median(ok_train, axis=0))
    angles = {}
    for s in ("train", "test"):
        ok = [v for v in vecs[s] if v is not None]
        angles[s] = np.array([[stain.angle_deg(v[i], ref[i]) for i in range(2)] for v in ok])
        checks[f"{s}_tiles_failed"] = int(sum(v is None for v in vecs[s]))
        checks[f"{s}_angle_to_train_median_deg"] = {
            stn: {"median": float(np.median(angles[s][:, i])),
                  "p90": float(np.percentile(angles[s][:, i], 90))}
            for i, stn in enumerate(("H", "E"))}
    checks["train_median_stain_vectors"] = ref.tolist()

    # 2. Known shift on real tiles, then normalise. Targets come from training
    #    tiles only: Macenko from the median vectors and pooled 99th-percentile
    #    concentrations, Reinhard from pooled l-alpha-beta statistics.
    train = d["train"]
    usable = [i for i, v in enumerate(vecs["train"]) if v is not None]
    pooled = np.concatenate([train[i].reshape(-1, 3) for i in usable])[None]
    target_max = np.percentile(stain.stain_concentrations(pooled, ref), 99, axis=0)
    r_mean, r_std = stain.reinhard_stats(pooled)

    rows = {k: [] for k in ("shift_vs_original", "macenko_consistency", "reinhard_consistency",
                            "macenko_vs_original", "reinhard_vs_original")}
    examples = []
    test = d["test"]
    for i, v in enumerate(vecs["test"]):
        if v is None:
            continue
        orig = test[i]
        try:
            shifted = synthetic.stain_shift(orig, SHIFT_DEGREES, SHIFT_SCALE)
            m_orig = stain.macenko_normalize(orig, ref, target_max)
            m_shift = stain.macenko_normalize(shifted, ref, target_max)
        except ValueError:
            continue
        r_orig = stain.reinhard_normalize(orig, r_mean, r_std)
        r_shift = stain.reinhard_normalize(shifted, r_mean, r_std)
        rows["shift_vs_original"].append(mae(shifted, orig))
        rows["macenko_consistency"].append(mae(m_shift, m_orig))
        rows["reinhard_consistency"].append(mae(r_shift, r_orig))
        rows["macenko_vs_original"].append(mae(m_shift, orig))
        rows["reinhard_vs_original"].append(mae(r_shift, orig))
        if len(examples) < 6:
            examples.append((orig, shifted, m_shift, r_shift))
    checks["shift"] = {"degrees": SHIFT_DEGREES, "stain_scale": SHIFT_SCALE,
                       "tiles_used": len(rows["shift_vs_original"])}
    checks["mean_abs_rgb_error"] = {
        k: {"mean": float(np.mean(x)), "median": float(np.median(x))} for k, x in rows.items()}

    fig = plt.figure(figsize=(12, 6.4))
    grid = fig.add_gridspec(4, 8, width_ratios=[1] * 6 + [0.5, 3.2], wspace=0.06, hspace=0.06,
                            left=0.04, right=0.97, top=0.93, bottom=0.1)
    titles = ["test tile", f"stain shift ({SHIFT_DEGREES:.0f}°, ×{SHIFT_SCALE})",
              "Macenko(shifted)", "Reinhard(shifted)"]
    for col, ex in enumerate(examples):
        for row in range(4):
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(ex[row])
            ax.axis("off")
            if col == 0:
                ax.text(-8, 32, titles[row], rotation=90, ha="right", va="center", fontsize=8)
    ax = fig.add_subplot(grid[:, 7])
    bins = np.linspace(0, 30, 31)
    for s, c in (("train", BLUE), ("test", ORANGE)):
        ax.hist(angles[s][:, 1], bins=bins, histtype="step", lw=2, color=c, density=True,
                label=f"{s} (median {np.median(angles[s][:, 1]):.1f}°)")
    ax.set_xlabel("eosin vector vs training median (°)")
    ax.set_ylabel("density")
    ax.set_title(f"{N_TILES} tiles per split", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / "08_real_he.png", dpi=130)
    (ROOT / "results" / "real_he_checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
