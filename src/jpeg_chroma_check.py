"""Diagnostic: is the JPEG damage caused by colour (chroma) subsampling?

OpenCV's JPEG encoder stores colour at half resolution (4:2:0) at every
quality setting. This re-encodes the test set with 4:2:0 and with full colour
resolution (4:4:4) at quality 100 and 50, for every arm and seed.
Writes results/week2/jpeg_chroma_check.json.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch

import normalize_batch as nb
from model import ROOT, SmallCNN, load_split, predict_logits

SAMPLING = {"4:2:0": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, "4:4:4": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444}


def jpeg(tiles, quality, sampling):
    params = [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling]
    return np.stack([cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(t, cv2.COLOR_RGB2BGR), params)[1],
                                               cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for t in tiles])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x, _ = load_split("train")
    targets = nb.fit_targets(train_x)
    del train_x
    x, y = load_split("test")
    res = {}
    for q in (100, 50):
        for sname, s in SAMPLING.items():
            enc = jpeg(x, q, s)
            for arm in nb.ARMS:
                xx, _ = nb.normalize(enc, arm, targets)
                accs = []
                for seed in (0, 1, 2):
                    m = SmallCNN().to(device)
                    m.load_state_dict(torch.load(ROOT / "checkpoints" / f"cnn_{arm}_s{seed}.pt",
                                                 map_location=device, weights_only=True))
                    accs.append(float((predict_logits(m, xx, device).argmax(1) == y).mean()))
                res.setdefault(f"q{q} {sname}", {})[arm] = {"mean": float(np.mean(accs)),
                                                            "std": float(np.std(accs, ddof=1))}
                print(q, sname, arm, f"{100 * np.mean(accs):.2f}", flush=True)
    (ROOT / "results" / "week2" / "jpeg_chroma_check.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
