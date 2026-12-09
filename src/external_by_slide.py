"""Part 4 check: does the gain of "macenko + robust" hold slide by slide?

The Kather-2016 tiles come from only 10 slides, so tiles are not independent.
This compares 3-seed ensemble + TTA accuracy per source slide and gives a 95%
interval for the gain by resampling whole slides, not tiles.

Run: python src/external_by_slide.py DIR   # the same unzipped DIR as external_eval.py --prepare
Writes results/week4/external_by_slide.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

import normalize_batch as nb
from external_eval import ACCEPT, K16, K16_CLASSES
from model import ROOT, SmallCNN, load_split, predict_logprobs_tta

with np.load(K16) as d:
    x, y = d["images"], d["labels"]
slides, order = [], []
for k, name in enumerate(K16_CLASSES):   # same file order as external_eval.prepare
    for p in sorted(p for p in Path(sys.argv[1]).rglob("*.tif") if p.parent.name.upper().endswith(name)):
        slides.append(re.search(r"Prim-HE-(\d+)", p.name)[1])
        order.append(k)
assert order == y.tolist()
slides = np.array(slides)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
targets = nb.fit_targets(load_split("train")[0])
ok = {}
for name, arm, tag in (("macenko", "macenko", ""), ("robust", "robust", ""), ("macenko + robust", "macenko", "_rob")):
    tiles, probs = nb.normalize(x, arm, targets)[0], 0
    for s in range(3):
        m = SmallCNN().to(device)
        m.load_state_dict(torch.load(ROOT / "checkpoints" / f"cnn_{arm}{tag}_s{s}.pt", map_location=device, weights_only=True))
        probs = probs + np.exp(predict_logprobs_tta(m, tiles, device))
    ok[name] = np.array([p in ACCEPT.get(K16_CLASSES[c], ()) for p, c in zip(probs.argmax(1), y)])
keep = y != K16_CLASSES.index("COMPLEX")
ids = sorted(set(slides))
res = {"per_slide": {s: {"tiles": int((keep & (slides == s)).sum()),
                         **{n: float(v[keep & (slides == s)].mean()) for n, v in ok.items()}} for s in ids}}
rng = np.random.default_rng(0)
n = np.array([res["per_slide"][s]["tiles"] for s in ids])
res["gain_95ci_slide_bootstrap"] = {}
for other in ("macenko", "robust"):
    diff = np.array([(ok["macenko + robust"][keep & (slides == s)].astype(int) - ok[other][keep & (slides == s)]).sum() for s in ids])
    pick = rng.integers(0, len(ids), (10000, len(ids)))
    lo, hi = np.percentile(diff[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
    res["gain_95ci_slide_bootstrap"][f"vs {other}"] = {"gain": float(diff.sum() / n.sum()), "low": float(lo), "high": float(hi)}
(ROOT / "results/week4/external_by_slide.json").write_text(json.dumps(res, indent=2))
for s, r in res["per_slide"].items():
    print(s, r["tiles"], {k: round(100 * v, 1) for k, v in r.items() if k != "tiles"})
print(res["gain_95ci_slide_bootstrap"])
