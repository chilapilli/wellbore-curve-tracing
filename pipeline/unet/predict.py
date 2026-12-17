"""Run a stage 3 checkpoint on the b12 validation wells, save the maps, and score the mask with the baseline decoder.

  python -m pipeline.unet.predict --ckpt checkpoints/unet3_r18_base.pt --bp --maps 6 --score

* Curve mask (channel 0): outputs/probs_unet3_<name>/<id>.npz, key p, (H, W) uint8 = 255 p. Compressed: the
  84 val wells take far less than the 7.5 GB of .npy maps. scripts/validate.py, pp_sweep.py, diagnose.py and the
  viewer read them.
* With --maps K, for the first K wells also outputs/unet/<name>/maps/<id>.npz: dir (H, W, 2) int8 = 127 (cos 2θ,
  sin 2θ) and style (H, W, 3) uint8 = 255 p, order solid, dashed, dotted (the data contracts in ARCHITECTURE.md).
  Both are 0 where the mask is under 0.15 (`EXTRAS_FLOOR`): off the curves they mean nothing, and zeros compress,
  so a well takes tens of MB instead of about 320 MB.
* --score runs scripts/validate.py on the maps with the best decoder settings so far (MIN_TRACK 2,400,
  MIN_TRACK_PER_ROW 0.25, JOIN_PX 10): outputs/unet3_<name>_fixed/score.json and per_well.csv.

Tiles of 1,024 px with 64 px of context on every side (white beyond the scan), so tile seams never see an edge.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch

from . import data as D
from .net import build, device

ROOT = D.ROOT
FIXED = ["MIN_TRACK=2400", "MIN_TRACK_PER_ROW=0.25", "JOIN_PX=10"]
EXTRAS_FLOOR = 38                                      # 0.15 x 255: the decoder's threshold


def load(ckpt, dev):
    state = torch.load(ckpt, map_location="cpu")
    net = build(state["net"])
    net.load_state_dict(state["state_dict"])
    return net.to(dev).eval(), state


@torch.no_grad()
def predict_maps(net, image, dev, extras=False, tile=1024, ctx=64, batch=4, amp=torch.bfloat16, floor=None,
                 heads=None):
    """image (H, W, 3) uint8 -> mask (H, W) uint8, and if extras: dir (H, W, 2) int8, style (H, W, 3) uint8, set to 0
    where the mask is under `floor` (0-255; default EXTRAS_FLOOR).

    heads: the net config's Phase 1 heads ({'mult_ch': 6, 'emb_start': 7, 'emb_dim': 12}); when given (and extras),
    a 4th value is returned: dict with 'mult' (H, W) uint8 = 255 p, 0 under the floor, and the embedding stored
    sparse, only where the mask is at or over the floor (a full map would be gigabytes): 'emb_idx' (N,) int64 flat
    pixel indices y * W + x, 'emb' (N, D) float16."""
    floor = EXTRAS_FLOOR if floor is None else floor
    H, W, _ = image.shape
    mask = np.zeros((H, W), np.uint8)
    dirs = np.zeros((H, W, 2), np.int8) if extras else None
    style = np.zeros((H, W, 3), np.uint8) if extras else None
    heads = heads if (extras and heads and ("mult_ch" in heads or "emb_dim" in heads)) else None
    mult = np.zeros((H, W), np.uint8) if heads and "mult_ch" in heads else None
    emb_idx, emb_val = [], []
    side = tile + 2 * ctx
    tiles = [(y, x) for y in range(0, H, tile) for x in range(0, W, tile)]
    use_amp = amp is not None and dev != "cpu"
    for b in range(0, len(tiles), batch):
        sel = tiles[b:b + batch]
        arr = np.full((len(sel), side, side, 3), 255, np.uint8)
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - ctx), max(0, x - ctx)
            crop = image[y0:min(H, y + tile + ctx), x0:min(W, x + tile + ctx)]
            oy, ox = ctx - (y - y0), ctx - (x - x0)           # where the crop starts inside the tile
            arr[j, oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        t = torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(dev, dtype=amp or torch.float32, enabled=use_amp):
            out = net(t).float()
        p = (torch.sigmoid(out[:, 0]) * 255).round().byte().cpu().numpy()
        if extras:
            d = (torch.tanh(out[:, 1:3]) * 127).round().to(torch.int8).permute(0, 2, 3, 1).cpu().numpy()
            s = (torch.sigmoid(out[:, 3:6]) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            off = p < floor
            d[off] = 0
            s[off] = 0
            if mult is not None:
                mc = heads["mult_ch"]
                mm = (torch.sigmoid(out[:, mc]) * 255).round().byte().cpu().numpy()
                mm[off] = 0
            if heads and heads.get("emb_dim"):
                e0, ed = heads["emb_start"], heads["emb_dim"]
                ee = out[:, e0:e0 + ed].permute(0, 2, 3, 1).half().cpu().numpy()
        for j, (y, x) in enumerate(sel):
            hh, ww = min(tile, H - y), min(tile, W - x)
            mask[y:y + hh, x:x + ww] = p[j, ctx:ctx + hh, ctx:ctx + ww]
            if extras:
                dirs[y:y + hh, x:x + ww] = d[j, ctx:ctx + hh, ctx:ctx + ww]
                style[y:y + hh, x:x + ww] = s[j, ctx:ctx + hh, ctx:ctx + ww]
                if mult is not None:
                    mult[y:y + hh, x:x + ww] = mm[j, ctx:ctx + hh, ctx:ctx + ww]
                if heads and heads.get("emb_dim"):
                    keep = p[j, ctx:ctx + hh, ctx:ctx + ww] >= floor
                    yy, xx = np.nonzero(keep)
                    emb_idx.append((yy + y).astype(np.int64) * W + (xx + x))
                    emb_val.append(ee[j, ctx:ctx + hh, ctx:ctx + ww][keep])
    if heads:
        more = dict(mult=mult)
        if heads.get("emb_dim"):
            idx = np.concatenate(emb_idx) if emb_idx else np.zeros(0, np.int64)
            val = np.concatenate(emb_val) if emb_val else np.zeros((0, heads["emb_dim"]), np.float16)
            o = np.argsort(idx, kind="stable")
            more.update(emb_idx=idx[o], emb=val[o])
        return mask, dirs, style, more
    return mask, dirs, style


def val_wells(n=60, bp=False, extra=()):
    from rogii.paths import val_ids
    ids = val_ids(n)
    lists = ([os.path.join(ROOT, "configs", "val_b12_bilevel_palette.txt")] if bp else []) + list(extra)
    for path in lists:
        ids += [s.strip() for s in open(path) if s.strip() and not s.startswith("#") and s.strip() not in ids]
    return ids


def main(argv=None):
    from rogii.io import load_rgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", default=None, help="default: the checkpoint's name without unet3_ and .pt")
    ap.add_argument("--images", default="mix:outputs/mixed_v3",
                    help="cleaned-scan cache; 'raw' for the TIFFs; 'mix:<cache>' cleaned for bilevel scans, raw otherwise")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--bp", action="store_true", help="add the 24 bilevel/palette wells")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--maps", type=int, default=0, help="save direction and style maps for the first K wells")
    ap.add_argument("--score", action="store_true", help="score with scripts/validate.py (best decoder settings)")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)

    name = a.name or os.path.basename(a.ckpt)[:-3].replace("unet3_", "")
    probs = os.path.join(ROOT, "outputs", f"probs_unet3_{name}")
    maps = os.path.join(ROOT, "outputs", "unet", name, "maps")
    os.makedirs(probs, exist_ok=True)
    ids = val_wells(a.n, a.bp, a.extra)
    modes = D.scan_modes()
    dev = device()
    net, state = load(a.ckpt, dev)
    t0 = time.time()
    for k, wid in enumerate(ids):
        extras = k < a.maps
        done = os.path.exists(f"{probs}/{wid}.npz") and (not extras or os.path.exists(f"{maps}/{wid}.npz"))
        if not done:
            src = D.scan_path(wid, "b12", a.images, modes.get(wid, "RGB"))
            res = predict_maps(net, load_rgb(src), dev, extras=extras, heads=state["net"])
            m, d, s = res[:3]
            more = {k: v for k, v in (res[3] if len(res) > 3 else {}).items() if v is not None}
            if not os.path.exists(f"{probs}/{wid}.npz"):     # keep a mask that was already scored
                np.savez_compressed(f"{probs}/{wid}.tmp.npz", p=m)
                os.replace(f"{probs}/{wid}.tmp.npz", f"{probs}/{wid}.npz")
            if extras:
                os.makedirs(maps, exist_ok=True)
                np.savez_compressed(f"{maps}/{wid}.tmp.npz", dir=d, style=s, **more)
                os.replace(f"{maps}/{wid}.tmp.npz", f"{maps}/{wid}.npz")
        if (k + 1) % 10 == 0 or k + 1 == len(ids):
            print(f"  predicted {k + 1}/{len(ids)}  {time.time() - t0:.0f} s", flush=True)
    if a.score:
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "validate.py"), "--probs", probs, "--n", str(a.n),
               "--name", f"unet3_{name}_fixed", "--procs", str(a.procs), "--set", *FIXED]
        if a.bp:
            cmd.append("--bp")
        if a.extra:
            cmd += ["--extra", *a.extra]
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
