"""Stage 3 loss (docs/stages/3-unet.md, "Loss"), all terms masked by the loss weight w (target channel 6):

    L = BCE_w(m) + Dice(m) + α clDice(m) + β Σ y |d̂ - d|² / Σ y + γ Σ y BCE_π(s) / (3 Σ y)

m: mask logit (channel 0), d̂ = tanh(channels 1-2), s: style logits (channels 3-5); y the hard mask target.
clDice (Shit et al., 2021) compares soft skeletons, so a break in a line costs more than a slightly fat edge.

Style is learnt on curve pixels only (style_on=1), like the direction: off the curves there is no style to learn, and
averaging over every pixel (style_on=0, the r18_base / r18_mix runs) let the head answer "not dashed, not dotted"
everywhere: dashed and dotted are 17 % and 3 % of curves, a far smaller share of pixels. π (style_pw_dashed,
style_pw_dotted) weights the rare styles' positives up.
"""
import torch
import torch.nn.functional as F

DEFAULTS = dict(pos_weight=4.0, alpha=0.5, beta=1.0, gamma=0.5, skel_iter=5, style_on=1.0, style_pw_dashed=2.0,
                style_pw_dotted=4.0,
                # Phase 1 heads (Addendum A3), all off by default; they need the 10-channel targets (extras=True)
                skel_recall=0.0,            # weight of Skeleton Recall (Kirchhoff et al., 2024) on target channel 9
                mult_w=0.0, mult_ch=6.0, mult_pw=4.0,       # multiplicity head: BCE on logit mult_ch vs target 8
                emb_w=0.0, emb_start=7.0, emb_dim=0.0,      # embedding head: logits emb_start .. + emb_dim
                emb_dv=0.5, emb_dd=1.5, emb_nb_px=15.0, emb_nb_w=3.0, emb_reg=0.001, emb_pix=4096.0)


def skeleton_recall(p, skel):
    """1 - soft recall of the centre lines: mean over crops that have any."""
    s = skel.sum((1, 2, 3))
    r = (p * skel).sum((1, 2, 3)) / s.clamp_min(1)
    keep = s > 0
    return (1 - r[keep]).mean() if keep.any() else p.sum() * 0


def _norm(v, eps=1e-6):
    return torch.sqrt((v * v).sum(-1) + eps)


def embedding_loss(E, ids, w, dv=0.5, dd=1.5, nb_px=15, nb_w=3.0, reg=0.001, max_pix=4096):
    """Discriminative loss (De Brabandere et al., 2017) per crop (the crop is the 512 px window): pull each pixel to
    within dv of its curve's mean, push the means of two curves at least 2 dd apart, the push weighted nb_w for pairs
    of curves within nb_px px of each other. E (B, D, H, W) float; ids (B, H, W) long: 1..K curve, 0 none, -1 overlap
    (left out). Returns (loss, separated pairs, neighbour pairs): a neighbour pair is separated when its means are
    more than dd apart."""
    losses, n_sep, n_pairs = [], 0, 0
    D = E.shape[1]
    for b in range(E.shape[0]):
        idb = ids[b]
        valid = ((idb > 0) & w[b]).flatten()
        idx = valid.nonzero().squeeze(1)
        if idx.numel() == 0:
            continue
        if idx.numel() > max_pix:
            idx = idx[torch.randperm(idx.numel(), device=idx.device)[:max_pix]]
        lab = idb.flatten()[idx]
        uniq, inv = torch.unique(lab, return_inverse=True)
        K = len(uniq)
        x = E[b].flatten(1)[:, idx].T                         # (N, D)
        cnt = torch.zeros(K, device=E.device).index_add_(0, inv, torch.ones_like(inv, dtype=E.dtype))
        mu = torch.zeros(K, D, device=E.device).index_add_(0, inv, x) / cnt[:, None]
        pull_pix = F.relu(_norm(x - mu[inv]) - dv) ** 2
        loss = (torch.zeros(K, device=E.device).index_add_(0, inv, pull_pix) / cnt).mean()
        loss = loss + reg * _norm(mu).mean()
        if K > 1:
            with torch.no_grad():                              # which curves come within nb_px of each other
                oh = (idb[None] == uniq[:, None, None]).float()[:, None]    # (K, 1, H, W)
                small = F.max_pool2d(oh, 4)
                r = max(1, int(round(nb_px / 4)))
                dil = F.max_pool2d(small, 2 * r + 1, 1, r)
                nb = torch.einsum("khw,lhw->kl", dil[:, 0], small[:, 0]) > 0
            off = ~torch.eye(K, dtype=torch.bool, device=E.device)
            dist = _norm(mu[:, None] - mu[None])
            wt = (1 + (nb_w - 1) * nb.float()) * off.float()
            loss = loss + ((F.relu(2 * dd - dist) ** 2) * wt).sum() / wt.sum()
            with torch.no_grad():
                pairs = nb & off
                n_pairs += int(pairs.sum()) // 2
                n_sep += int((pairs & (dist > dd)).sum()) // 2
        losses.append(loss)
    if not losses:
        return E.sum() * 0, 0, 0
    return torch.stack(losses).mean(), n_sep, n_pairs


def soft_erode(x):
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_skel(x, iters):
    skel = F.relu(x - soft_dilate(soft_erode(x)))
    for _ in range(iters):
        x = soft_erode(x)
        delta = F.relu(x - soft_dilate(soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cl_dice(p, y, iters, eps=1.0):
    sp, sy = soft_skel(p, iters), soft_skel(y, iters)
    tprec = ((sp * y).sum((1, 2, 3)) + eps) / (sp.sum((1, 2, 3)) + eps)
    tsens = ((sy * p).sum((1, 2, 3)) + eps) / (sy.sum((1, 2, 3)) + eps)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()


def stage3_loss(logits, t, cfg=None):
    """logits (B, 6, h, w), t (B, 7, h, w) targets. Returns (total, dict of the terms as floats)."""
    c = {**DEFAULTS, **(cfg or {})}
    logits, t = logits.float(), t.float()
    w = t[:, 6:7]                                       # BCE weight: 0, 1, or gap_w between close curves
    y = t[:, 0:1]
    ws = w.sum().clamp_min(1)
    m = logits[:, 0:1]
    pw = torch.tensor(c["pos_weight"], device=m.device)
    bce = (F.binary_cross_entropy_with_logits(m, y, pos_weight=pw, reduction="none") * w).sum() / ws
    w = (w > 0).float()                                 # every other term: inside the weight or not
    p = torch.sigmoid(m) * w
    yw = y * w
    dice = (1 - (2 * (p * yw).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + yw.sum((1, 2, 3)) + 1)).mean()
    terms = dict(bce=bce, dice=dice)
    total = bce + dice
    if c["alpha"]:
        terms["cldice"] = cl_dice(p, yw, c["skel_iter"])
        total = total + c["alpha"] * terms["cldice"]
    if logits.shape[1] >= 3 and c["beta"]:
        on = (y > 0.5).float() * w
        err = ((torch.tanh(logits[:, 1:3]) - t[:, 1:3]) ** 2).sum(1, keepdim=True)
        terms["dir"] = (err * on).sum() / on.sum().clamp_min(1)
        total = total + c["beta"] * terms["dir"]
    if logits.shape[1] >= 6 and c["gamma"]:
        sm = (y > 0.5).float() * w if c["style_on"] else w
        spw = torch.tensor([1.0, c["style_pw_dashed"], c["style_pw_dotted"]], device=m.device).view(1, 3, 1, 1)
        terms["style"] = (F.binary_cross_entropy_with_logits(logits[:, 3:6], t[:, 3:6], pos_weight=spw,
                                                             reduction="none") * sm).sum() / (3 * sm.sum().clamp_min(1))
        total = total + c["gamma"] * terms["style"]
    extra = {}
    if c["skel_recall"] and t.shape[1] >= 10:
        terms["skel"] = skeleton_recall(p, t[:, 9:10] * w)
        total = total + c["skel_recall"] * terms["skel"]
    if c["mult_w"] and t.shape[1] >= 10:
        mc = int(c["mult_ch"])
        mpw = torch.tensor(c["mult_pw"], device=m.device)
        terms["mult"] = (F.binary_cross_entropy_with_logits(logits[:, mc:mc + 1], t[:, 8:9], pos_weight=mpw,
                                                            reduction="none") * w).sum() / w.sum().clamp_min(1)
        total = total + c["mult_w"] * terms["mult"]
    if c["emb_w"] and c["emb_dim"] and t.shape[1] >= 10:
        e0 = int(c["emb_start"])
        terms["emb"], extra["emb_sep"], extra["emb_pairs"] = embedding_loss(
            logits[:, e0:e0 + int(c["emb_dim"])], t[:, 7].round().long(), t[:, 6] > 0, c["emb_dv"], c["emb_dd"],
            c["emb_nb_px"], c["emb_nb_w"], c["emb_reg"], int(c["emb_pix"]))
        total = total + c["emb_w"] * terms["emb"]
    return total, {**{k: float(v.detach()) for k, v in terms.items()}, **extra}
