"""Extra heads: extra targets (instance id, multiplicity, skeleton) and their losses."""
import json

import numpy as np
import torch

from pipeline.unet import losses as L
from pipeline.unet import targets as T


def lab_of(curves, zone=((0, 0, 200, 200),)):
    return T.pack(json.dumps(curves), json.dumps([list(z) for z in zone]))


def two_close_curves():
    # curve 0 vertical at x = 50; curve 1 vertical at x = 54 (4 px apart: within 3 px bands); curve 2 far, x = 150
    return lab_of([[[50, y] for y in range(0, 200, 10)], [[54, y] for y in range(0, 200, 10)],
                   [[150, y] for y in range(0, 200, 10)]])


def test_first_seven_channels_unchanged():
    lab = two_close_curves()
    a = T.draw(lab, 0, 0, 128, 200, gap=6, gap_w=5)
    b = T.draw(lab, 0, 0, 128, 200, gap=6, gap_w=5, extras=True)
    assert a.shape == (7, 128, 200) and b.shape == (10, 128, 200)
    assert np.array_equal(a, b[:7])


def test_instance_mult_skeleton():
    lab = two_close_curves()
    t = T.draw(lab, 0, 0, 128, 200, extras=True, mult_px=3, skel_w=1)
    inst, mult, skel = t[7], t[8], t[9]
    assert set(np.unique(inst)) <= {-1, 0, 1, 2, 3}
    assert inst[64, 150] == 3 and inst[64, 50] == 1 and inst[64, 54] == 2
    assert mult[64, 50] == 1 and mult[64, 54] == 1         # 4 px apart: both flagged
    assert mult[64, 150] == 0                               # alone
    assert mult[64, 100] == 0                               # off the curves
    assert skel[64, 150] == 1 and skel[64, 151] == 0        # 1 px centre line
    assert t[0][64, 151] == 1                               # the mask is 3 px


def test_overlap_marked():
    lab = lab_of([[[50, y] for y in range(0, 200, 10)], [[51, y] for y in range(0, 200, 10)]])
    t = T.draw(lab, 0, 0, 64, 100, extras=True)
    assert (t[7] == -1).any()


def test_embedding_loss_finite_and_separates():
    lab = two_close_curves()
    t = torch.from_numpy(T.draw(lab, 0, 0, 128, 200, extras=True))[None]
    ids = t[:, 7].round().long()
    w = t[:, 6] > 0
    E = torch.zeros(1, 4, 128, 200, requires_grad=True)
    loss, sep, pairs = L.embedding_loss(E, ids, w)
    loss.backward()
    assert torch.isfinite(loss) and float(loss) > 0 and torch.isfinite(E.grad).all()
    assert pairs == 1 and sep == 0                         # curves 1, 2 are neighbours; 3 is not; all means equal
    E2 = torch.zeros(1, 4, 128, 200)
    for k in (1, 2, 3):                                     # put each curve's mean 4 apart
        E2[0, k][ids[0] == k] = 4.0
    loss2, sep2, pairs2 = L.embedding_loss(E2, ids, w)
    assert pairs2 == 1 and sep2 == 1 and float(loss2) < float(loss)


def test_stage3_loss_with_heads():
    lab = two_close_curves()
    t = torch.from_numpy(T.draw(lab, 0, 0, 128, 200, extras=True, gap=6, gap_w=5))[None]
    logits = torch.randn(1, 6 + 1 + 8, 128, 200, requires_grad=True)
    cfg = dict(alpha=0, skel_recall=0.5, mult_w=0.5, mult_ch=6, emb_w=0.25, emb_start=7, emb_dim=8)
    total, terms = L.stage3_loss(logits, t, cfg)
    total.backward()
    assert {"skel", "mult", "emb", "emb_sep", "emb_pairs"} <= set(terms) and "cldice" not in terms
    assert torch.isfinite(logits.grad).all()
    base, terms0 = L.stage3_loss(logits[:, :6], t[:, :7])
    assert set(terms0) == {"bce", "dice", "cldice", "dir", "style"}


def test_predict_maps_heads_sparse_embedding():
    from pipeline.unet.predict import predict_maps

    class Echo(torch.nn.Module):
        def forward(self, x):                 # mask by the red channel; mult = mask; embedding zeros
            r = (x[:, :1] > 0.5).float() * 16 - 8
            B, _, H, W = x.shape
            e = torch.zeros(B, 2, H, W)
            return torch.cat([r] * 6 + [r, e], 1)

    rng = np.random.default_rng(0)
    img = (rng.random((150, 130, 3)) > 0.7).astype(np.uint8) * 255
    heads = dict(mult_ch=6, emb_start=7, emb_dim=2)
    m, d, s, more = predict_maps(Echo(), img, "cpu", extras=True, tile=64, ctx=16, batch=3, amp=None, heads=heads)
    on = img[..., 0] > 127
    assert ((more["mult"] > 127) == on).all()
    assert np.array_equal(more["emb_idx"], np.flatnonzero(on.ravel()))      # one row per mask pixel, sorted
    assert more["emb"].shape == (on.sum(), 2) and more["emb"].dtype == np.float16
    assert len(predict_maps(Echo(), img, "cpu", extras=True, tile=64, ctx=16, amp=None)) == 3   # old callers
