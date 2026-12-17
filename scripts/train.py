"""Train the baseline U-Net on 256x256 crops (host baseline recipe: BCE(pos_weight 4) + Dice, AdamW, OneCycle).

  python scripts/train.py --batches b01 --wells 500 --epochs 14 --out checkpoints/baseline_b01.pt

Only wells whose image (raw, or cleaned with --images) and mask are both on disk are used. Runs on CUDA, Apple MPS or CPU.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rogii.crops import crops_of  # noqa: E402
from rogii.model import UNet, device  # noqa: E402
from rogii.paths import RAW, SEED, cleaned_path  # noqa: E402


def available(batch, images=None):
    """Ids of the batch that have both image and mask on disk. With images (a cleaned-scan cache made by
    scripts/clean_cache.py), the cleaned PNG counts as the image: the raw scan need not be on disk."""
    ids = read_curves_ids(batch)
    img, msk = os.path.join(RAW, f"train_images_{batch}"), os.path.join(RAW, f"train_masks_{batch}")
    has_img = (lambda i: os.path.exists(cleaned_path(images, i, batch))) if images else (lambda i: os.path.exists(f"{img}/{i}.tif"))
    return [i for i in ids if has_img(i) and os.path.exists(f"{msk}/{i}.png")]


def read_curves_ids(batch):
    import pandas as pd
    m = pd.read_csv(os.path.join(RAW, "train_manifest.csv"), dtype={"id": str})
    return sorted(m.loc[m.part == batch, "id"])


def pick_wells(batches, n, images=None):
    """The wells training uses: up to n of the batches' wells with image + mask on disk (random, seeded)."""
    jobs = [(i, b) for b in batches.split(",") for i in available(b, images)]
    rng = np.random.default_rng(SEED)
    return [jobs[k] for k in sorted(rng.permutation(len(jobs))[:n])]


def loss_fn(logits, y, pos_weight):
    logits = logits.float()
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + dice.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="b01", help="comma-separated, e.g. b01,b02")
    ap.add_argument("--wells", type=int, default=500, help="max wells in total (random, seeded)")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="checkpoints/baseline.pt")
    ap.add_argument("--images", default=None, help="cleaned-scan cache (scripts/clean_cache.py --out); default raw")
    a = ap.parse_args()

    torch.manual_seed(SEED)
    jobs = pick_wells(a.batches, a.wells, a.images)
    rng = np.random.default_rng(SEED)
    if not jobs:
        sys.exit("no wells with image + mask on disk")

    t0 = time.time()
    with get_context("spawn").Pool(a.procs) as pool:          # images are big: a few workers, one well each
        res = pool.map(crops_of, [(i, b, a.images) for i, b in jobs], chunksize=1)
    Xtr = np.concatenate([r[0] for r in res])
    Ytr = np.concatenate([r[1] for r in res])
    del res
    print(f"{len(Xtr)} crops from {len(jobs)} wells in {time.time() - t0:.0f} s | curve pixels {Ytr.mean():.3f}", flush=True)

    dev = device()
    net = UNet().to(dev)
    steps = len(Xtr) // a.bs
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, a.epochs * steps), pct_start=0.15)
    use_amp = dev == "cuda"
    amp = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=use_amp and amp == torch.float16)
    pos_weight = torch.tensor(4.0, device=dev)
    print(f"device {dev}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M params, {steps} steps/epoch", flush=True)

    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(len(Xtr))
        total, cnt = 0.0, 0
        for b in range(steps):
            idx = np.sort(perm[b * a.bs:(b + 1) * a.bs])
            x = torch.from_numpy(Xtr[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
            y = torch.from_numpy(Ytr[idx]).to(dev).float().unsqueeze(1)
            if rng.random() < .5:                              # augmentation: flips and brightness
                x, y = x.flip(3), y.flip(3)
            if rng.random() < .5:
                x, y = x.flip(2), y.flip(2)
            x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=dev))).clamp_(0, 1)
            with torch.autocast("cuda", dtype=amp, enabled=use_amp):
                logits = net(x)
            loss = loss_fn(logits, y, pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if b % 50 == 0:
                total += loss.item()
                cnt += 1
        print(f"epoch {ep + 1}/{a.epochs} loss~{total / max(1, cnt):.3f}  {time.time() - t0:.0f} s", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(net.state_dict(), a.out)
    meta = dict(vars(a), n_wells=len(jobs), n_crops=int(len(Xtr)), device=dev, train_seconds=round(time.time() - t0))
    json.dump(meta, open(a.out.replace(".pt", ".json"), "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
