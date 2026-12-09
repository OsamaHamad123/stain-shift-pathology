"""Training and validation accuracy per epoch for every arm and seed
(results/figures/10_training_curves.png). A growing gap between the two
curves would be the sign of overfitting.

Run: python src/plot_training.py
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_shift import COLORS, LABELS
from model import ROOT
from normalize_batch import ARMS


def main():
    logs = {}
    for f in sorted((ROOT / "results" / "week2" / "train_logs").glob("*.json")):
        d = json.loads(f.read_text())
        logs.setdefault(d["arm"], []).append(d)
    arms = [a for a in ARMS if a in logs]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.4 * len(arms), 3.4), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        for i, d in enumerate(logs[arm]):
            ep = [e["epoch"] for e in d["log"]]
            ax.plot(ep, [100 * e["train_acc"] for e in d["log"]], color=COLORS[arm], lw=1.5, ls="--",
                    label="train (augmented)" if i == 0 else None)
            ax.plot(ep, [100 * e["val_acc"] for e in d["log"]], color=COLORS[arm], lw=2,
                    label="validation" if i == 0 else None)
        ax.set_title(f"{LABELS[arm]} ({len(logs[arm])} seeds)", fontsize=10)
        ax.set_xlabel("epoch")
        ax.set_xticks(range(2, 13, 2))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0, 0].set_ylabel("accuracy (%)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "10_training_curves.png", dpi=130)


if __name__ == "__main__":
    main()
