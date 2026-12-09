"""Part 4: real external data the models have never seen, plus images that are
not tissue at all.

External tissue: Kather et al. 2016, "Collection of textures in colorectal
cancer histology" (Zenodo 53169): 5,000 H&E tiles, 150x150 px at 0.495 um/px,
8 classes, from an earlier, separately published dataset than
PathMNIST (Kather et al. 2019), by the same group; patient or lab overlap could
not be ruled out. No tile was used for training, tuning or
choosing thresholds.

Class mapping, fixed before any model was run on these tiles (the 2016 classes
are coarser than PathMNIST's 9):
    TUMOR   -> tumour epithelium
    STROMA  -> stroma or smooth muscle   (2016 "simple stroma" includes muscle)
    LYMPHO  -> lymphocytes
    DEBRIS  -> debris or mucus           (2016 "debris" = necrosis, haemorrhage, mucus)
    MUCOSA  -> normal mucosa
    ADIPOSE -> adipose
    EMPTY   -> background
    COMPLEX -> no PathMNIST class: reported separately (what does the model call it?)

Tiles are shrunk to 64x64 by area averaging. Note the scale: a 64-px
PathMNIST tile covers ~112 um, a 64-px Kather-2016 tile ~74 um, so the
external tiles are also ~1.5x more magnified: a real, uncontrolled shift.

Not tissue: CIFAR-10 test images (upsampled 32 -> 64) and 64x64 crops of the
natural photos that ship with scikit-image.

Run:
  python src/external_eval.py --prepare DIR   # DIR = unzipped Kather_texture_2016_image_tiles_5000
  python src/external_eval.py                 # writes results/week4/external_eval.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import normalize_batch as nb
import selective as S
from model import CLASSES, ROOT, build_model, load_split, predict_logits, predict_logprobs_tta

K16 = ROOT / "data" / "kather2016" / "kather2016_64.npz"
CIFAR = ROOT.parent / "selective-prediction-cifar10" / "data" / "cifar-10-batches-py" / "test_batch"
K16_CLASSES = ["TUMOR", "STROMA", "COMPLEX", "LYMPHO", "DEBRIS", "MUCOSA", "ADIPOSE", "EMPTY"]
C = {n: i for i, n in enumerate(CLASSES)}
ACCEPT = {"TUMOR": {C["tumour epithelium"]}, "STROMA": {C["stroma"], C["smooth muscle"]},
          "LYMPHO": {C["lymphocytes"]}, "DEBRIS": {C["debris"], C["mucus"]},
          "MUCOSA": {C["normal mucosa"]}, "ADIPOSE": {C["adipose"]}, "EMPTY": {C["background"]}}
CONFIGS = [  # (name, arm, checkpoint tag, model, width)
    ("none", "none", "", "small", 1.0), ("macenko", "macenko", "", "small", 1.0),
    ("reinhard", "reinhard", "", "small", 1.0), ("hedaug", "hedaug", "", "small", 1.0),
    ("robust", "robust", "", "small", 1.0), ("robust wide", "robust", "_w15e30", "small", 1.5),
    ("robust ResNet-18", "robust", "_r18e30", "resnet18", 1.0),
    # Added after the first seven had been evaluated here: the idea came from
    # their results on these tiles, so its score is not a clean held-out test.
    # One configuration, fixed before training and evaluated once.
    ("macenko + robust", "macenko", "_rob", "small", 1.0)]
TARGET_RISK = 0.005


def area_resize(img: Image.Image, size: int = 64) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((size, size), Image.Resampling.BOX))


def prepare(src: Path):
    xs, ys = [], []
    for k, name in enumerate(K16_CLASSES):
        files = sorted(p for p in src.rglob("*.tif") if p.parent.name.upper().endswith(name))
        if not files:
            raise SystemExit(f"no tiles for {name} under {src}")
        for p in files:
            xs.append(area_resize(Image.open(p)))
            ys.append(k)
    K16.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(K16, images=np.stack(xs).astype(np.uint8), labels=np.array(ys, np.int64))
    print("wrote", K16, len(xs), "tiles", np.bincount(ys).tolist())


def non_tissue(rng) -> dict:
    sets = {}
    if CIFAR.exists():
        with open(CIFAR, "rb") as f:
            d = pickle.load(f, encoding="bytes")   # local copy written by torchvision earlier
        x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        x = x[rng.choice(len(x), 2000, replace=False)]
        sets["CIFAR-10 photos"] = np.stack([np.asarray(Image.fromarray(t).resize((64, 64), Image.Resampling.BILINEAR))
                                            for t in x])
    from skimage import data as skd
    crops = []
    for name in ("astronaut", "coffee", "chelsea", "rocket", "hubble_deep_field", "immunohistochemistry",
                 "retina", "colorwheel", "cat", "camera", "text", "checkerboard", "brick", "grass", "gravel"):
        try:
            im = getattr(skd, name)()
        except Exception:
            continue
        if im.ndim == 2:
            im = np.stack([im] * 3, -1)
        im = im[..., :3].astype(np.uint8)
        scale = 256 / min(im.shape[:2])
        im = np.asarray(Image.fromarray(im).resize((max(64, int(im.shape[1] * scale)), max(64, int(im.shape[0] * scale))),
                                                   Image.Resampling.BOX))
        for _ in range(40):
            r, c = rng.integers(0, im.shape[0] - 63), rng.integers(0, im.shape[1] - 63)
            crops.append((name, im[r:r + 64, c:c + 64]))
    sets["scikit-image photo crops"] = np.stack([c for _, c in crops])
    ihc = [c for n, c in crops if n == "immunohistochemistry"]
    if ihc:
        sets["IHC-stained tissue (not H&E)"] = np.stack(ihc)
    return sets


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", type=Path)
    ap.add_argument("--only", nargs="+", help="evaluate only these configs and merge them into the saved results")
    args = ap.parse_args()
    if args.prepare:
        return prepare(args.prepare)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(K16) as d:
        kx, ky = d["images"], d["labels"]
    mapped = ky != K16_CLASSES.index("COMPLEX")
    names = np.array(K16_CLASSES)[ky]
    ok_sets = [ACCEPT.get(n, set()) for n in names]
    rng = np.random.default_rng(0)
    neg = non_tissue(rng)
    train_x, _ = load_split("train")
    targets = nb.fit_targets(train_x)
    del train_x
    val_x, val_y = load_split("val")
    test_x, test_y = load_split("test")

    def correct(pred):
        return np.array([p in s for p, s in zip(pred, ok_sets)])

    res = {"data": {"kather2016_tiles": int(len(kx)), "per_class": {n: int((ky == i).sum()) for i, n in enumerate(K16_CLASSES)},
                    "non_tissue": {k: int(len(v)) for k, v in neg.items()}},
           "mapping": {k: sorted(CLASSES[i] for i in v) for k, v in ACCEPT.items()}, "configs": {}}
    saved = ROOT / "results" / "week4" / "external_eval.json"
    if args.only:
        res["configs"] = json.loads(saved.read_text())["configs"]
    for name, arm, tag, mname, width in CONFIGS:
        if args.only and name not in args.only:
            continue
        ckpts = sorted((ROOT / "checkpoints").glob(f"cnn_{arm}{tag}_s*.pt"))
        models = []
        for p in ckpts:
            m = build_model(mname, width).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            models.append(m)
        norm = lambda x: nb.normalize(x, arm, targets)[0]
        single = lambda x: [softmax(predict_logits(m, x, device)) for m in models]
        ens = lambda x: np.mean([np.exp(predict_logprobs_tta(m, x, device)) for m in models], 0)

        vx = norm(val_x)
        v_single, v_ens = single(vx), ens(vx)
        thr_single = [S.threshold_for_target_risk(p.max(1), p.argmax(1) == val_y, TARGET_RISK) for p in v_single]
        thr_ens = S.threshold_for_target_risk(v_ens.max(1), v_ens.argmax(1) == val_y, TARGET_RISK)
        t_ens = ens(norm(test_x))

        x = norm(kx)
        k_single, k_ens = single(x), ens(x)
        r = {"pathmnist_test_ens_acc": float((t_ens.argmax(1) == test_y).mean()),
             "single_acc": float(np.mean([correct(p.argmax(1))[mapped].mean() for p in k_single])),
             "single_acc_seeds": [float(correct(p.argmax(1))[mapped].mean()) for p in k_single],
             "ens_tta_acc": float(correct(k_ens.argmax(1))[mapped].mean())}
        ce = correct(k_ens.argmax(1))
        r["per_class_recall_ens"] = {n: float(ce[ky == i].mean()) for i, n in enumerate(K16_CLASSES) if n != "COMPLEX"}
        conf = np.zeros((len(K16_CLASSES), len(CLASSES)), int)
        np.add.at(conf, (ky, k_ens.argmax(1)), 1)
        r["confusion_ens"] = {n: {CLASSES[j]: int(conf[i, j]) for j in range(len(CLASSES)) if conf[i, j]}
                              for i, n in enumerate(K16_CLASSES)}
        cov, risk = S.apply_threshold(k_ens.max(1)[mapped], ce[mapped], thr_ens)
        r["selective_ens"] = {"threshold": thr_ens, "coverage": cov, "risk": risk,
                              "aurc": S.aurc(k_ens.max(1)[mapped], ce[mapped])}
        sc = [S.apply_threshold(p.max(1)[mapped], correct(p.argmax(1))[mapped], t) for p, t in zip(k_single, thr_single)]
        r["selective_single"] = {"coverage": float(np.mean([c for c, _ in sc])), "risk": float(np.mean([q for _, q in sc]))}
        cx = k_ens[~mapped]
        r["complex_accepted"] = float((cx.max(1) >= thr_ens).mean())
        r["complex_predicted"] = {CLASSES[j]: int(c) for j, c in enumerate(np.bincount(cx.argmax(1), minlength=9)) if c}
        r["non_tissue"] = {}
        for k, v in neg.items():
            p = ens(norm(v))
            r["non_tissue"][k] = {"accepted": float((p.max(1) >= thr_ens).mean()),
                                  "mean_confidence": float(p.max(1).mean()),
                                  "predicted": {CLASSES[j]: int(c) for j, c in enumerate(np.bincount(p.argmax(1), minlength=9)) if c},
                                  "shift_auroc_vs_pathmnist_test": S.auroc(t_ens.max(1), p.max(1))}
        res["configs"][name] = r
        print(f"{name:17s} PathMNIST test {100*r['pathmnist_test_ens_acc']:5.1f} | Kather-2016 single {100*r['single_acc']:5.1f} "
              f"ens+TTA {100*r['ens_tta_acc']:5.1f} | at val threshold: error {100*risk:4.1f}% on {100*cov:4.1f}% answered | "
              + " ".join(f"{k}: {100*v['accepted']:.0f}% accepted" for k, v in r["non_tissue"].items()), flush=True)
    out = ROOT / "results" / "week4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "external_eval.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / "external_eval.json")


if __name__ == "__main__":
    main()
