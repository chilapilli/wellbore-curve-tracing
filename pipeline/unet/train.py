"""Train the stage 3 U-Net (6 outputs: mask, direction, 3 styles) on crops streamed from whole scans.

  python -m pipeline.unet.train --name r18_mix --batches b01 --steps 3000   # --images mix:outputs/mixed_v3 (default)

Holds out `--hold` wells of the training batches (stratified by scan mode, seeded) and reports the loss and the
pixel checks (metrics.py) on fixed crops of them every `--epoch-steps` steps. b12 is never touched here.
Writes checkpoints/unet3_<name>.pt (last) and _best.pt (lowest held-out loss), each with its config, and
outputs/unet/<name>/log.csv + config.json.
"""
import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import data as D
from .losses import DEFAULTS as LOSS_DEFAULTS, stage3_loss
from .metrics import Accum
from .net import build, device, load_imagenet

ROOT = D.ROOT


def hold_out(wells, n, seed=0):
    """n wells for monitoring, stratified: up to n/6 bilevel, n/6 palette, the rest other modes."""
    rng = np.random.default_rng(seed)
    by = {"1": [], "P": [], "rest": []}
    for w in wells:
        by[w.mode if w.mode in ("1", "P") else "rest"].append(w)
    pick = []
    for key, k in (("1", n // 6), ("P", n // 6)):
        pick += [by[key][i] for i in rng.permutation(len(by[key]))[:k]]
    rest = [by["rest"][i] for i in rng.permutation(len(by["rest"]))[:n - len(pick)]]
    pick += rest
    ids = {w.id for w in pick}
    return [w for w in wells if w.id not in ids], pick


@torch.no_grad()
def evaluate(net, X, Tg, dev, loss_cfg, amp, bs=8, mult_ch=None):
    net.eval()
    acc, tot, n = Accum(mult_ch=mult_ch), 0.0, 0
    sep, pairs = 0, 0
    for b in range(0, len(X), bs):
        x = torch.from_numpy(X[b:b + bs]).to(dev).float() / 255
        t = torch.from_numpy(Tg[b:b + bs]).to(dev).float()
        with torch.autocast(dev if dev != "cpu" else "cpu", dtype=amp, enabled=amp is not None):
            out = net(x)
        loss, tm = stage3_loss(out, t, loss_cfg)
        sep += tm.get("emb_sep", 0)
        pairs += tm.get("emb_pairs", 0)
        tot += float(loss) * len(x)
        n += len(x)
        acc.add(out, t)
    net.train()
    res = dict(loss=tot / n, **acc.result())
    if pairs:
        res["emb_sep"] = sep / pairs                    # share of neighbour curve pairs whose means are > dd apart
    return res


@torch.no_grad()
def ema_update(ema, net, decay):
    for e, p in zip(ema.parameters(), net.parameters()):
        e.mul_(decay).add_(p.detach(), alpha=1 - decay)
    for e, b in zip(ema.buffers(), net.buffers()):
        e.copy_(b)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--batches", default="b01")
    ap.add_argument("--images", default="mix:outputs/mixed_v3",
                    help="cleaned-scan cache; 'raw' for the TIFFs; 'mix:<cache>' cleaned for bilevel scans, raw otherwise")
    ap.add_argument("--max-wells", type=int, default=0, help="use at most this many training wells (0 = all)")
    ap.add_argument("--hold", type=int, default=36, help="held-out wells for monitoring")
    ap.add_argument("--encoder", default="resnet18", choices=["resnet18", "resnet34"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-full-res-skip", action="store_true")
    ap.add_argument("--full-ch", type=int, default=16, help="channels at full resolution (skip and last decoder step)")
    ap.add_argument("--out-ch", type=int, default=6, help="6 = mask + direction + styles; 1 = mask only")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--epoch-steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=16, help="crops per optimiser step (split into --accum passes)")
    ap.add_argument("--accum", type=int, default=1, help="passes per step: bs / accum crops on the GPU at a time")
    ap.add_argument("--mps-cap", type=float, default=0.0,
                    help="> 0: PYTORCH_MPS_HIGH_WATERMARK_RATIO, the most of the GPU's memory PyTorch may take")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--per-well", type=int, default=32)
    ap.add_argument("--oversample", type=float, default=3.0)
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--gap", type=int, default=0, help="> 0: weight the background between curves this close (px)")
    ap.add_argument("--gap-w", type=float, default=1.0, help="loss weight of those gap pixels")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--buffer", type=int, default=96, help="crops each worker keeps to shuffle")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--loss", nargs="*", default=[], help="loss settings, e.g. alpha=0 beta=1 gamma=0.5 pos_weight=4")
    ap.add_argument("--seed", type=int, default=0)
    # Phase 1 heads and losses (docs/stages/3-unet.md; Addendum A3). Every default keeps the r18_v2 behaviour.
    ap.add_argument("--cldice", type=float, default=None, help="clDice weight (loss alpha); 0 turns it off")
    ap.add_argument("--skel-recall", type=float, default=0.0, help="Skeleton Recall weight (needs the extra targets)")
    ap.add_argument("--skel-tube", type=int, default=1, help="skeleton line width in px for Skeleton Recall")
    ap.add_argument("--mult-head", action="store_true", help="add a multiplicity output (two curves within --mult-px)")
    ap.add_argument("--mult-px", type=int, default=3)
    ap.add_argument("--mult-w", type=float, default=0.5)
    ap.add_argument("--embed-dim", type=int, default=0, help="> 0: add an instance-embedding output of this size")
    ap.add_argument("--embed-dv", type=float, default=0.5)
    ap.add_argument("--embed-dd", type=float, default=1.5)
    ap.add_argument("--embed-window", type=int, default=0, help="loss window in rows; the crop (--size) is the window")
    ap.add_argument("--embed-neighbour-px", type=float, default=15.0)
    ap.add_argument("--embed-neighbour-w", type=float, default=3.0)
    ap.add_argument("--embed-exclude-overlap", action="store_true", help="always on: overlap pixels skip the pull")
    ap.add_argument("--embed-w", type=float, default=0.25)
    ap.add_argument("--ema", type=float, default=0.0, help="> 0: keep an EMA of the weights (saved as _ema.pt)")
    ap.add_argument("--wait-clean", action="store_true",
                    help="with mix:, skip bilevel wells until their cleaned PNG exists (cleaning still running)")
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights (same architecture)")
    a = ap.parse_args(argv)
    if a.bs % a.accum:
        sys.exit("--bs must be a multiple of --accum")
    if a.mps_cap > 0:                                   # must be set before the first MPS allocation
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(a.mps_cap)

    torch.manual_seed(a.seed)
    loss_cfg = {**LOSS_DEFAULTS, **{k: float(v) for k, v in (s.split("=", 1) for s in a.loss)}}
    loss_cfg["skel_iter"] = int(loss_cfg["skel_iter"])
    if a.embed_window and a.embed_window != a.size:
        sys.exit("--embed-window must equal --size: the loss window is the crop")
    extras = a.skel_recall > 0 or a.mult_head or a.embed_dim > 0
    heads = {}
    if a.mult_head or a.embed_dim:
        if a.out_ch != 6:
            sys.exit("the extra heads need --out-ch 6")
        nxt = 6
        if a.mult_head:
            heads["mult_ch"], nxt = nxt, nxt + 1
        if a.embed_dim:
            heads["emb_start"], heads["emb_dim"] = nxt, a.embed_dim
            nxt += a.embed_dim
        a.out_ch = nxt
    if a.cldice is not None:
        loss_cfg["alpha"] = a.cldice
    loss_cfg.update(skel_recall=a.skel_recall)
    if a.mult_head:
        loss_cfg.update(mult_w=a.mult_w, mult_ch=heads["mult_ch"])
    if a.embed_dim:
        loss_cfg.update(emb_w=a.embed_w, emb_start=heads["emb_start"], emb_dim=a.embed_dim, emb_dv=a.embed_dv,
                        emb_dd=a.embed_dd, emb_nb_px=a.embed_neighbour_px, emb_nb_w=a.embed_neighbour_w)
    all_wells = D.wells(a.batches.split(","), a.images, wait_clean=a.wait_clean)
    ready = [w for w in all_wells if os.path.exists(w.image)]
    _, hold_w = hold_out(ready, a.hold, a.seed)          # held-out wells only from scans on disk now
    hold_ids = {w.id for w in hold_w}
    train_w = [w for w in all_wells if w.id not in hold_ids]
    if len(ready) < len(all_wells):
        print(f"{len(all_wells) - len(ready)} bilevel wells wait for cleaning: used once their PNG appears", flush=True)
    if a.max_wells:
        rng = np.random.default_rng(a.seed)
        train_w = [train_w[i] for i in sorted(rng.permutation(len(train_w))[:a.max_wells])]
    if not train_w:
        sys.exit("no training wells (scans + labels) on disk; build labels with python -m pipeline.unet.labels")
    modes = {}
    for w in train_w:
        modes[w.mode] = modes.get(w.mode, 0) + 1
    print(f"{len(train_w)} training wells {modes}, {len(hold_w)} held out", flush=True)

    cfg = D.CropCfg(size=a.size, per_well=a.per_well, oversample=a.oversample, width=a.width, sigma=a.sigma,
                    gap=a.gap, gap_w=a.gap_w,
                    augment=not a.no_augment, seed=a.seed, buffer=a.buffer,
                    extra=dict(extras=True, mult_px=a.mult_px, skel_w=a.skel_tube) if extras else {})
    t0 = time.time()
    Xh, Th, Mh = D.fixed_crops(hold_w, cfg, n_per_well=4)
    print(f"{len(Xh)} held-out crops in {time.time() - t0:.0f} s", flush=True)

    net_cfg = dict(encoder=a.encoder, out_ch=a.out_ch, full_res_skip=not a.no_full_res_skip, full_ch=a.full_ch,
                   **heads)
    net = build(net_cfg)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu")["state_dict"])
        print("initialised from", a.init, flush=True)
    elif not a.no_pretrained:
        print("ImageNet weights:", load_imagenet(net, a.encoder) or "not on disk, training from scratch", flush=True)
    dev = device()
    net = net.to(dev)
    ema = copy.deepcopy(net).eval() if a.ema > 0 else None
    mult_ch = heads.get("mult_ch")
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[a.amp]
    if dev == "cpu":
        amp = None
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    loader = DataLoader(D.CropStream(train_w, cfg), batch_size=a.bs // a.accum, num_workers=a.workers,
                        persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)

    out_dir = os.path.join(ROOT, "outputs", "unet", a.name)
    os.makedirs(out_dir, exist_ok=True)
    ck = os.path.join(ROOT, "checkpoints", f"unet3_{a.name}.pt")
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    run = dict(vars(a), net=net_cfg, crop=cfg.__dict__, loss_cfg=loss_cfg, device=dev,
               n_train=len(train_w), train_modes=modes, hold_ids=[w.id for w in hold_w])
    json.dump(run, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    log_f = open(os.path.join(out_dir, "log.csv"), "w", newline="")
    log = None

    print(f"device {dev}, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M params, amp {amp}", flush=True)
    best, step, t0 = float("inf"), 0, time.time()
    run_terms, wait = {}, 0.0
    it = iter(loader)
    net.train()
    while step < a.steps:
        opt.zero_grad(set_to_none=True)
        loss_sum, terms = 0.0, {}
        for _ in range(a.accum):
            tw = time.time()
            x, t = next(it)
            wait += time.time() - tw
            x = x.to(dev, non_blocking=True).float() / 255
            t = t.to(dev, non_blocking=True).float()
            with torch.autocast(dev, dtype=amp or torch.float32, enabled=amp is not None):
                out = net(x)
            loss, tm = stage3_loss(out, t, loss_cfg)
            (loss / a.accum).backward()
            loss_sum += float(loss.detach()) / a.accum
            tm.pop("emb_sep", None)
            tm.pop("emb_pairs", None)
            for k, v in tm.items():
                terms[k] = terms.get(k, 0.0) + v / a.accum
        loss = loss_sum
        opt.step()
        sched.step()
        step += 1
        if ema is not None:
            ema_update(ema, net, a.ema)
        for k, v in dict(terms, total=float(loss)).items():
            run_terms[k] = run_terms.get(k, 0.0) + v
        if step % a.epoch_steps == 0 or step == a.steps:
            n = a.epoch_steps if step % a.epoch_steps == 0 else step % a.epoch_steps
            tr = {f"train_{k}": v / n for k, v in run_terms.items()}
            ev = evaluate(net, Xh, Th, dev, loss_cfg, amp, bs=a.bs // a.accum, mult_ch=mult_ch)
            if ema is not None:
                ev.update({f"ema_{k}": v for k, v in
                           evaluate(ema, Xh, Th, dev, loss_cfg, amp, bs=a.bs // a.accum, mult_ch=mult_ch).items()})
                ema.eval()
            row = dict(step=step, minutes=round((time.time() - t0) / 60, 1), wait_share=round(wait / max(1e-9, time.time() - t0), 2),
                       lr=sched.get_last_lr()[0], **tr, **{f"hold_{k}": v for k, v in ev.items()})
            if log is None:
                log = csv.DictWriter(log_f, fieldnames=list(row))
                log.writeheader()
            log.writerow(row)
            log_f.flush()
            run_terms = {}
            state = dict(state_dict=net.state_dict(), net=net_cfg, step=step, run=a.name)
            torch.save(state, ck)
            if ema is not None:
                torch.save(dict(state, state_dict=ema.state_dict(), ema=a.ema), ck.replace(".pt", "_ema.pt"))
            if ev["loss"] < best:
                best = ev["loss"]
                torch.save(state, ck.replace(".pt", "_best.pt"))
            keys = ["loss", "ap", "f1@0.15", "angle_err", "f1_solid", "f1_dashed", "f1_dotted", "f1_broken", "f1_mult",
                    "emb_sep", "ema_loss", "ema_ap", "ema_emb_sep"]
            print(f"step {step}/{a.steps} {row['minutes']} min (data wait {row['wait_share']:.0%}) "
                  f"train {tr['train_total']:.3f} | held-out " +
                  " ".join(f"{k} {ev[k]:.3f}" for k in keys if k in ev), flush=True)
    json.dump(dict(run, best_hold_loss=best, minutes=round((time.time() - t0) / 60, 1)),
              open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    print("saved", ck)


if __name__ == "__main__":
    main()
