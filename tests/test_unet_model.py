import numpy as np
import torch

from pipeline.unet import targets as T
from pipeline.unet.augment import augment, to_bilevel, to_palette
from pipeline.unet.losses import stage3_loss, soft_skel
from pipeline.unet.metrics import Accum
from pipeline.unet.net import ResUNet, build


def test_net_shapes():
    for enc in ("resnet18", "resnet34"):
        net = ResUNet(enc, out_ch=6).eval()
        with torch.no_grad():
            assert net(torch.rand(1, 3, 64, 96)).shape == (1, 6, 64, 96)
    wide = build(dict(encoder="resnet18", out_ch=6, full_ch=32)).eval()
    with torch.no_grad():
        assert wide(torch.rand(1, 3, 64, 96)).shape == (1, 6, 64, 96)


def test_loss_lower_for_right_answer():
    lab = T.pack('[[[20, 0], [20, 64]], [[0, 0], [40, 64]]]', '[[0, 0, 64, 64]]')
    t = torch.from_numpy(T.draw(lab, 0, 0, 64, 64, styles=[T.SOLID, T.DASHED]))[None]
    good = torch.zeros(1, 6, 64, 64)
    good[:, 0] = (t[:, 0] * 2 - 1) * 8
    good[:, 1:3] = torch.atanh(t[:, 1:3].clamp(-0.99, 0.99))
    good[:, 3:6] = (t[:, 3:6] * 2 - 1) * 8
    lg, terms = stage3_loss(good, t)
    lb, _ = stage3_loss(-good, t)
    assert lg < 0.2 < lb and set(terms) == {"bce", "dice", "cldice", "dir", "style"}
    assert torch.isfinite(lb)


def test_loss_ignores_zero_weight():
    t = torch.zeros(1, 7, 32, 32)
    t[:, 0, :, 10] = 1                       # a line, but weight 0 everywhere except one empty corner
    t[:, 6, :4, 20:] = 1
    a, _ = stage3_loss(torch.full((1, 6, 32, 32), -5.0), t)
    b = torch.full((1, 6, 32, 32), -5.0)
    b[:, 0, :, :16] = 5                      # wrong only where the weight is 0
    bb, _ = stage3_loss(b, t)
    assert abs(float(a) - float(bb)) < 1e-5


def test_soft_skel_thin_line():
    x = torch.zeros(1, 1, 32, 32)
    x[..., 14:19, :] = 1                     # 5 px line
    s = soft_skel(x, 5)
    assert s[0, 0, :, 16].sum() >= 1 and s[0, 0, :, 16].sum() <= 3


def test_augment_modes():
    rng = np.random.default_rng(0)
    img = np.full((64, 64, 3), 255, np.uint8)
    img[:, 30:34] = (0, 200, 0)              # a green curve: bilevel must keep it black
    b = to_bilevel(img, rng)
    assert set(np.unique(b)) <= {0, 255} and b[:, 31].mean() < 10 and b[:, 5].mean() > 245
    p = to_palette(img, rng)
    assert p.shape == img.shape and len(np.unique(p.reshape(-1, 3), axis=0)) <= 24
    for mode in ("RGB", "1", "P"):
        for _ in range(20):
            out, how = augment(img.copy(), mode, rng)
            assert out.shape == img.shape and out.dtype == np.uint8
            if mode == "1":
                assert how == "none"


def test_metrics_perfect():
    lab = T.pack('[[[20, 0], [20, 64]]]', '[[0, 0, 64, 64]]')
    t = torch.from_numpy(T.draw(lab, 0, 0, 64, 64))[None]
    good = torch.zeros(1, 6, 64, 64)
    good[:, 0] = (t[:, 0] * 2 - 1) * 8
    good[:, 1] = 5
    good[:, 3:6] = (t[:, 3:6] * 2 - 1) * 8
    acc = Accum()
    acc.add(good, t)
    r = acc.result()
    assert r["f1@0.5"] == 1 and r["ap"] > 0.99 and r["angle_err"] < 1 and r["f1_solid"] == 1


def test_predict_maps_stitches_in_place():
    from pipeline.unet.predict import predict_maps

    class Echo(torch.nn.Module):
        def forward(self, x):                 # logit = ±8 by the red channel; direction/style echo it too
            r = (x[:, :1] > 0.5).float() * 16 - 8
            return torch.cat([r] * 6, 1)

    rng = np.random.default_rng(0)
    img = (rng.random((300, 230, 3)) > 0.5).astype(np.uint8) * 255
    m, d, s = predict_maps(Echo(), img, "cpu", extras=True, tile=64, ctx=16, batch=3, amp=None)
    on = img[..., 0] > 127
    assert ((m > 127) == on).all()
    assert ((d[..., 0] > 0) == on).all() and ((s[..., 2] > 127) == on).all()
    assert (d[~on] == 0).all() and (s[~on] == 0).all()   # nothing kept off the mask


def test_scan_path_mix(tmp_path, monkeypatch):
    from pipeline.unet import data as D
    cache = tmp_path / "clean"
    (cache / "train_images_b01").mkdir(parents=True)
    (cache / "train_images_b01" / "w1.png").write_bytes(b"x")
    raw = tmp_path / "raw.tif"
    raw.write_bytes(b"x")
    monkeypatch.setattr(D, "image_path", lambda wid, batch: str(raw))
    assert D.scan_path("w1", "b01", f"mix:{cache}", "1").endswith("w1.png")     # bilevel: cleaned
    assert D.scan_path("w1", "b01", f"mix:{cache}", "RGB") == str(raw)          # other modes: raw
    assert D.scan_path("w2", "b01", f"mix:{cache}", "1") == str(raw)            # not cleaned yet: raw
    assert D.scan_path("w2", "b01", str(cache), "1") is None                    # cleaned only: missing
    assert D.scan_path("w1", "b01", "raw", "1") == str(raw)


def test_style_loss_only_on_curve_pixels():
    t = torch.zeros(1, 7, 32, 32)
    t[:, 0, :, 10] = 1                       # a dashed line in a fully weighted crop
    t[:, 4, :, 10] = 1
    t[:, 6] = 1
    base = torch.full((1, 6, 32, 32), -5.0)
    base[:, 0, :, 10] = 5
    base[:, 4, :, 10] = 5                    # right on the line
    off = base.clone()
    off[:, 3:6, :, 20:] = 5                  # styles predicted off the curve: ignored
    _, a = stage3_loss(base, t)
    _, b = stage3_loss(off, t)
    assert abs(a["style"] - b["style"]) < 1e-6
    _, c = stage3_loss(off, t, dict(style_on=0))
    assert c["style"] > b["style"] + 0.1     # the old loss, over every weighted pixel, counts them
    miss = base.clone()
    miss[:, 4, :, 10] = -5                   # missing a dashed line costs style_pw_dashed times more
    _, m1 = stage3_loss(miss, t, dict(style_pw_dashed=1.0))
    _, m2 = stage3_loss(miss, t, dict(style_pw_dashed=2.0))
    assert abs(m2["style"] / m1["style"] - 2) < 0.01


def test_metrics_style_broken_on_curve():
    t = torch.zeros(1, 7, 16, 16)
    t[:, 0, :, 4] = 1
    t[:, 5, :, 4] = 1                        # a dotted line
    t[:, 6] = 1
    lg = torch.full((1, 6, 16, 16), -5.0)
    lg[:, 0, :, 4] = 5
    lg[:, 4, :, 4] = 5                       # called dashed: wrong style, right "broken"
    lg[:, 4, :, 12] = 5                      # off the curve: not counted
    acc = Accum()
    acc.add(lg, t)
    r = acc.result()
    assert r["f1_dotted"] == 0 and r["f1_broken"] == 1.0
