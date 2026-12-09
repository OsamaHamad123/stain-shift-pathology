"""One test tile under every condition and every normalisation, to see what
the models were given (results/figures/11_shift_examples.png).

Run: python src/shift_examples.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import normalize_batch as nb
import shifts
from model import CLASSES, ROOT, load_split

ARMS = ("none", "macenko", "reinhard")   # hedaug and robust see the same tiles as none
NAMES = {"none": "as given (none, hedaug, robust)", "macenko": "after Macenko", "reinhard": "after Reinhard"}


def main(index: int = 3):
    train_x, _ = load_split("train")
    targets = nb.fit_targets(train_x)
    del train_x
    test_x, test_y = load_split("test")
    tile = test_x[index:index + 1]
    conds = list(shifts.conditions())
    fig, axes = plt.subplots(len(ARMS), len(conds), figsize=(1.25 * len(conds), 1.45 * len(ARMS) + 0.4))
    for j, (name, level) in enumerate(conds):
        shifted, _ = shifts.apply(tile, name, level)
        for i, arm in enumerate(ARMS):
            out, failed = nb.normalize(shifted, arm, targets)
            ax = axes[i, j]
            ax.imshow(out[0])
            ax.set_xticks([]); ax.set_yticks([])
            if failed:
                ax.set_xlabel("not normalised", fontsize=6)
            if i == 0:
                ax.set_title(f"{name} {level}" if level else name, fontsize=8)
            if j == 0:
                ax.set_ylabel(NAMES[arm], fontsize=7)
    fig.suptitle(f"test tile {index} ({CLASSES[test_y[index]]})", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "11_shift_examples.png", dpi=130)


if __name__ == "__main__":
    main()
