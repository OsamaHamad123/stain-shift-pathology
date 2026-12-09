"""Free improvements at test time, no retraining: test-time augmentation
(8 flips/transposes) and an ensemble of the 3 seeds of each arm.

For each arm and test condition it reports accuracy for: single model (mean of
seeds), single model + TTA, ensemble of 3, ensemble of 3 + TTA; and, for the
ensemble + TTA, the error and coverage of the validation-chosen threshold
(0.5% target, max probability). Writes results/week3/ensemble_tta.json.

Run: python src/ensemble_tta.py [--tag TAG]   (TAG selects checkpoints cnn_{arm}{TAG}_s*.pt)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import normalize_batch as nb
import selective as S
import shifts
from model import ROOT, build_model, load_split, predict_logits, predict_logprobs_tta


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--arms", nargs="+", default=list(nb.ARMS))
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--model", choices=["small", "resnet18"], default="small")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x, _ = load_split("train")
    targets = nb.fit_targets(train_x)
    del train_x
    test_x, test_y = load_split("test")
    val_x, val_y = load_split("val")
    models = {}
    for arm in args.arms:
        for ckpt in sorted((ROOT / "checkpoints").glob(f"cnn_{arm}{args.tag}_s*.pt")):
            m = build_model(args.model, args.width).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            models.setdefault(arm, []).append(m)

    def probs(arm, x):
        single = [softmax(predict_logits(m, x, device)) for m in models[arm]]
        tta = [np.exp(predict_logprobs_tta(m, x, device)) for m in models[arm]]
        return single, tta

    res = {}
    for arm in models:
        vx, _ = nb.normalize(val_x, arm, targets)
        _, vt = probs(arm, vx)
        v_ens = np.mean(vt, 0)
        thr = S.threshold_for_target_risk(v_ens.max(1), v_ens.argmax(1) == val_y, 0.005)
        res[arm] = {"threshold_ensemble_tta": thr, "val_ensemble_tta_acc": float((v_ens.argmax(1) == val_y).mean()),
                    "conditions": {}}
    for name, level in shifts.conditions():
        cond = f"{name}{level}" if level else name
        shifted, _ = shifts.apply(test_x, name, level)
        for arm in models:
            x, _ = nb.normalize(shifted, arm, targets)
            single, tta = probs(arm, x)
            acc = lambda p: float((p.argmax(1) == test_y).mean())
            ens = np.mean(tta, 0)
            cov, risk = S.apply_threshold(ens.max(1), ens.argmax(1) == test_y, res[arm]["threshold_ensemble_tta"])
            res[arm]["conditions"][cond] = {
                "single": float(np.mean([acc(p) for p in single])),
                "single_tta": float(np.mean([acc(p) for p in tta])),
                "ensemble": acc(np.mean(single, 0)),
                "ensemble_tta": acc(ens),
                "ensemble_tta_coverage": cov, "ensemble_tta_risk": risk,
                "ensemble_tta_aurc": S.aurc(ens.max(1), ens.argmax(1) == test_y)}
        print("done", cond, flush=True)
    out = ROOT / "results" / "week3"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ensemble_tta{args.tag}.json").write_text(json.dumps(res, indent=2))
    for arm, r in res.items():
        print(arm)
        for c, x in r["conditions"].items():
            print(f"  {c:8s} single {100*x['single']:5.1f} +tta {100*x['single_tta']:5.1f} "
                  f"ens {100*x['ensemble']:5.1f} ens+tta {100*x['ensemble_tta']:5.1f}  "
                  f"risk {100*x['ensemble_tta_risk']:4.1f} cov {100*x['ensemble_tta_coverage']:4.1f}")


if __name__ == "__main__":
    main()
