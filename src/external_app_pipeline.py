"""The phone app's decision pipeline, run in Python on the external data of
src/external_eval.py: int8 ONNX model + the app's input gate (colour,
exposure, logit-Mahalanobis) + the abstain rule (max softmax at T=0.85 below
the shipped threshold -> "not sure").

Reads the sibling repository ../pathology-offline-app (model, gate thresholds,
gate code) without changing it. Run with that repository's virtualenv:
  ../pathology-offline-app/.venv/Scripts/python src/external_app_pipeline.py
Writes results/week4/external_app_pipeline.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT.parent / "pathology-offline-app"
sys.path.insert(0, str(APP / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import calibrate_ood_gate as G  # noqa: E402
from external_eval import ACCEPT, K16, K16_CLASSES, non_tissue  # noqa: E402

CLASSES = json.loads((APP / "assets/model/model_meta.json").read_text())["classes"]


def main():
    meta = json.loads((APP / "assets/model/model_meta.json").read_text())
    gate = json.loads((APP / "results/ood_gate_eval.json").read_text())
    th = dict(gate["thresholds"], band=0)
    band = [(th["hue_lo"], th["hue_hi"])]
    mu = np.array(gate["logit_gaussian"]["means"])
    prec = np.array(gate["logit_gaussian"]["precision"])
    T, thr = meta["abstain"]["temperature"], meta["abstain"]["threshold"]

    with np.load(K16) as d:
        kx, ky = d["images"], d["labels"]
    sets = {f"Kather-2016 {n}": kx[ky == i] for i, n in enumerate(K16_CLASSES)}
    sets.update(non_tissue(np.random.default_rng(0)))
    with np.load(ROOT / "data/pathmnist/pathmnist_64.npz") as d:
        sets = {"PathMNIST test (reference)": d["test_images"], **sets}

    res = {"model": meta["version"], "variant": "int8", "temperature": T, "threshold": thr, "sets": {}}
    for name, x in sets.items():
        z = G.onnx_logits("int8", x)
        S = G.tile_stats(x, band)
        d = z[:, None, :] - mu[None]
        score = np.einsum("nki,ij,nkj->nk", d, prec, d).min(1)
        pred = z.argmax(1)
        level, stage = G.decide(S, score, pred, th)
        p = np.exp(z / T - G.logsumexp(z / T)[:, None]).max(1)
        answered = (level < 2) & (p >= thr)
        r = {"tiles": int(len(x)), "rejected_not_tissue": float((level == 2).mean()),
             "warned": float((level == 1).mean()), "not_sure": float(((level < 2) & (p < thr)).mean()),
             "answered": float(answered.mean()),
             "answered_as": {CLASSES[j]: int(c) for j, c in enumerate(np.bincount(pred[answered], minlength=9)) if c}}
        k16 = name.removeprefix("Kather-2016 ")
        if k16 in ACCEPT:
            ok = np.isin(pred, list(ACCEPT[k16]))
            r["accuracy_all"] = float(ok.mean())
            r["error_on_answered"] = float((~ok[answered]).mean()) if answered.any() else None
        elif name.startswith("PathMNIST"):
            with np.load(ROOT / "data/pathmnist/pathmnist_64.npz") as dd:
                y = dd["test_labels"].ravel()
            r["accuracy_all"] = float((pred == y).mean())
            r["error_on_answered"] = float((pred[answered] != y[answered]).mean())
        res["sets"][name] = r
        print(f"{name:32s} n={len(x):5d} rejected {100*r['rejected_not_tissue']:5.1f}% warned {100*r['warned']:5.1f}% "
              f"not sure {100*r['not_sure']:5.1f}% answered {100*r['answered']:5.1f}%"
              + (f"  acc {100*r['accuracy_all']:.1f}% err-on-answered {100*(r['error_on_answered'] or 0):.1f}%"
                 if "accuracy_all" in r else ""), flush=True)
    out = ROOT / "results/week4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "external_app_pipeline.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
