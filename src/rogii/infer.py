"""Tiled inference: (H, W, 3) uint8 image -> (H, W) uint8 curve probability (0..255)."""
import numpy as np
import torch

TILE, OVERLAP = 1024, 32


@torch.no_grad()
def predict(net, image, dev, batch=4, tile=TILE, overlap=OVERLAP):
    H, W, _ = image.shape
    out = np.zeros((H, W), np.uint8)
    side = tile + 2 * overlap
    tiles = [(y, x) for y in range(0, H, tile) for x in range(0, W, tile)]
    use_amp = dev == "cuda"
    amp = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    for b in range(0, len(tiles), batch):
        sel = tiles[b:b + batch]
        arr = np.full((len(sel), side, side, 3), 255, np.uint8)
        origin = []
        for j, (y, x) in enumerate(sel):
            y0, x0 = max(0, y - overlap), max(0, x - overlap)
            crop = image[y0:min(H, y + tile + overlap), x0:min(W, x + tile + overlap)]
            arr[j, :crop.shape[0], :crop.shape[1]] = crop
            origin.append((y - y0, x - x0))
        t = torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=amp, enabled=use_amp):
            p = (torch.sigmoid(net(t).float()) * 255).round().byte().cpu().numpy()[:, 0]
        for j, (y, x) in enumerate(sel):
            hh, ww = min(tile, H - y), min(tile, W - x)
            oy, ox = origin[j]
            out[y:y + hh, x:x + ww] = p[j, oy:oy + hh, ox:ox + ww]
    return out
