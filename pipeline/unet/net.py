"""Stage 3 network: a U-Net with a ResNet encoder, in plain PyTorch (no torchvision / segmentation_models_pytorch).

The encoder is torchvision's ResNet (same parameter names), so ImageNet weights saved by torchvision load as they are:
`~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth` (on disk) or `resnet34-b627a593.pth` (download it once).
The decoder follows segmentation_models_pytorch's Unet (channels 256-128-64-32-16), plus a light full-resolution skip
from the input (two 3x3 convs, 16 channels), because the labelled lines are only 3 px wide.

Input (B, 3, h, w) float in 0-1, h and w multiples of 32. Output logits (B, out_ch, h, w).
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LAYERS = {"resnet18": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3)}
WEIGHTS = {"resnet18": "resnet18-f37072fd.pth", "resnet34": "resnet34-b627a593.pth"}
HUB = os.path.expanduser("~/.cache/torch/hub/checkpoints")


class Basic(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        s.bn1 = nn.BatchNorm2d(o)
        s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        s.bn2 = nn.BatchNorm2d(o)
        s.downsample = (nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
                        if stride != 1 or i != o else None)

    def forward(s, x):
        y = F.relu(s.bn1(s.conv1(x)), True)
        y = s.bn2(s.conv2(y))
        return F.relu(y + (x if s.downsample is None else s.downsample(x)), True)


class ResNetEncoder(nn.Module):
    """torchvision ResNet18/34 without the classifier. Returns features at strides 2, 4, 8, 16, 32."""

    def __init__(s, name="resnet18"):
        super().__init__()
        s.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        s.bn1 = nn.BatchNorm2d(64)
        chans, i = (64, 128, 256, 512), 64
        for k, (o, n) in enumerate(zip(chans, LAYERS[name])):
            blocks = [Basic(i, o, 1 if k == 0 else 2)] + [Basic(o, o, 1) for _ in range(n - 1)]
            setattr(s, f"layer{k + 1}", nn.Sequential(*blocks))
            i = o

    def forward(s, x):
        f1 = F.relu(s.bn1(s.conv1(x)), True)                  # /2, 64
        f2 = s.layer1(F.max_pool2d(f1, 3, 2, 1))              # /4, 64
        f3 = s.layer2(f2)                                     # /8, 128
        f4 = s.layer3(f3)                                     # /16, 256
        f5 = s.layer4(f4)                                     # /32, 512
        return [f1, f2, f3, f4, f5]


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Up(nn.Module):
    def __init__(s, i, skip, o):
        super().__init__()
        s.c = nn.Sequential(cbr(i + skip, o), cbr(o, o))

    def forward(s, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return s.c(x if skip is None else torch.cat([x, skip], 1))


class ResUNet(nn.Module):
    def __init__(s, encoder="resnet18", out_ch=1, dec=(256, 128, 64, 32, 16), full_res_skip=True, full_ch=16):
        """full_ch: channels of the full-resolution skip and of the last decoder step (16 as smp's Unet; wider keeps
        more pixel detail for thin, jagged lines at little cost, since only full-resolution layers grow)."""
        super().__init__()
        s.encoder = ResNetEncoder(encoder)
        dec = tuple(dec[:-1]) + (max(dec[-1], full_ch),)
        s.full = nn.Sequential(cbr(3, full_ch), cbr(full_ch, full_ch)) if full_res_skip else None
        skips = (256, 128, 64, 64, full_ch if full_res_skip else 0)
        ins = (512,) + dec[:-1]
        s.ups = nn.ModuleList([Up(i, k, o) for i, k, o in zip(ins, skips, dec)])
        s.head = nn.Conv2d(dec[-1], out_ch, 3, padding=1)
        s.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        s.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(s, x):
        x = (x - s.mean) / s.std
        f1, f2, f3, f4, f5 = s.encoder(x)
        y = f5
        for up, skip in zip(s.ups, (f4, f3, f2, f1, s.full(x) if s.full is not None else None)):
            y = up(y, skip)
        return s.head(y)


def load_imagenet(net, encoder):
    """Load torchvision's ImageNet weights into net.encoder. Returns the path used, or None if not on disk."""
    path = os.path.join(HUB, WEIGHTS[encoder])
    if not os.path.exists(path):
        return None
    sd = {k: v for k, v in torch.load(path, map_location="cpu").items() if not k.startswith("fc.")}
    net.encoder.load_state_dict(sd, strict=True)
    return path


def build(cfg):
    """Network from a run config dict (saved next to each checkpoint)."""
    return ResUNet(cfg.get("encoder", "resnet18"), cfg.get("out_ch", 1), full_res_skip=cfg.get("full_res_skip", True),
                   full_ch=cfg.get("full_ch", 16))


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
