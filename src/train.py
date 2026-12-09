"""Train the small CNN on PathMNIST 64x64 for one normalisation arm and several seeds.

    python src/train.py --arm none --seeds 0 1 2
    python src/train.py --arm macenko --seeds 0 1 2
    python src/train.py --arm reinhard --seeds 0 1 2
    python src/train.py --arm hedaug --seeds 0 1 2    # stain augmentation, no normalisation
    python src/train.py --arm robust --seeds 0 1 2    # stain colour + blur + JPEG augmentation
    python src/train.py --arm macenko --robust-aug --seeds 0 1 2   # Macenko, then the robust augmentation (tag _rob)

Hyper-parameters are fixed in advance and are the same for every arm. The test
set is not touched here. Checkpoints go to checkpoints/, per-epoch logs to
results/week2/train_logs/.
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

import normalize_batch as nb
from model import ROOT, SmallCNN, augment, build_model, hed_jitter, load_split, predict_logits, robust_augment, to_input


def train_one(arm, seed, train_x, train_y, val_x, val_y, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # channels_last (NHWC) memory layout is fast for bfloat16 convolutions on this
    # GPU but was ~6x slower in float32 (measured), so use it only with AMP.
    layout = torch.channels_last if args.amp else torch.contiguous_format
    model = build_model(args.model, args.width).to(device).to(memory_format=layout)
    steps_per_epoch = len(train_x) // args.batch
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps_per_epoch)
    gx = torch.from_numpy(train_x).to(device)   # uint8 on the GPU: ~1.1 GB
    gy = torch.from_numpy(train_y).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    log = []
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        # Running sums stay on the GPU: calling .item() every step would make
        # the CPU wait for the GPU 350 times per epoch.
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        total = 0
        perm = torch.randperm(len(gx), device=device, generator=gen)
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            tiles = gx[idx]
            if arm == "hedaug":
                tiles = hed_jitter(tiles, generator=gen)
            x = robust_augment(tiles, generator=gen) if arm == "robust" or args.robust_aug else to_input(tiles)
            x = augment(x).contiguous(memory_format=layout)
            y = gy[idx]
            # Mixed precision: convolutions run in bfloat16 (about 2x less memory
            # traffic on the GPU); weights and the optimiser stay in float32.
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(y)
            correct += (logits.argmax(1) == y).sum()
            total += len(y)
        loss_sum, correct = loss_sum.item(), correct.item()
        val_acc = float((predict_logits(model, val_x, device, amp=args.amp).argmax(1) == val_y).mean())
        log.append({"epoch": epoch + 1, "train_loss": loss_sum / total, "train_acc": correct / total,
                    "val_acc": val_acc, "seconds": time.time() - t0})
        print(f"[{arm} seed {seed}] epoch {epoch + 1}/{args.epochs} loss {loss_sum / total:.4f} "
              f"train {correct / total:.4f} val {val_acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    del gx, gy
    return model, log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=nb.ARMS, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--no-amp", dest="amp", action="store_false",
                   help="train in plain float32 (mixed precision is on by default on a GPU)")
    p.add_argument("--limit", type=int, default=0, help="use only N training tiles (smoke test)")
    p.add_argument("--width", type=float, default=1.0, help="channel multiplier (1.0 = 32/64/128)")
    p.add_argument("--model", choices=["small", "resnet18"], default="small")
    p.add_argument("--tag", default="", help="suffix for checkpoint/log names, e.g. _w15e30")
    p.add_argument("--robust-aug", action="store_true",
                   help="apply the robust augmentation on top of the arm's normalisation")
    args = p.parse_args()
    if args.robust_aug and not args.tag:
        args.tag = "_rob"   # never overwrite the plain arm's checkpoints
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.amp = args.amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = True   # pick the fastest conv algorithm for our fixed sizes
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    train_x, train_y = load_split("train")
    val_x, val_y = load_split("val")
    if args.limit:
        train_x, train_y = train_x[:args.limit], train_y[:args.limit]
        val_x, val_y = val_x[:args.limit // 4], val_y[:args.limit // 4]
    # Targets are always fitted on the full training split (seed 0), so every
    # arm and seed sees the same normalisation.
    targets = nb.fit_targets(train_x if not args.limit else load_split("train")[0])
    t0 = time.time()
    train_x, fail_tr = nb.normalize(train_x, args.arm, targets, inplace=True)
    val_x, fail_va = nb.normalize(val_x, args.arm, targets, inplace=True)
    print(f"normalised with '{args.arm}' in {time.time() - t0:.0f}s; "
          f"left unchanged: {fail_tr} train, {fail_va} val", flush=True)

    out_dir = ROOT / "results" / "week2" / "train_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    for seed in args.seeds:
        model, log = train_one(args.arm, seed, train_x, train_y, val_x, val_y, args, device)
        torch.save(model.state_dict(), ROOT / "checkpoints" / f"cnn_{args.arm}{args.tag}_s{seed}.pt")
        (out_dir / f"{args.arm}{args.tag}_s{seed}.json").write_text(json.dumps({
            "arm": args.arm, "tag": args.tag, "robust_augmentation": args.robust_aug or args.arm == "robust", "model": args.model, "width": args.width, "seed": seed, "epochs": args.epochs, "batch": args.batch,
            "max_lr": args.lr, "mixed_precision_bf16": args.amp, "train_tiles": len(train_x), "val_tiles": len(val_x),
            "normalisation_left_unchanged": {"train": fail_tr, "val": fail_va},
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
            "total_minutes": sum(e["seconds"] for e in log) / 60,
            "log": log}, indent=2))


if __name__ == "__main__":
    main()
