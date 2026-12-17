"""Stage 2: track finding v2, on a scan with images removed (rogii.images). Used by rogii.cut and
scripts/clean_cache.py; contact sheets: python scripts/stage2_sheets.py --seed 0. rogii.tracks is the first version.

Per 400-row block (as rogii.tracks), with these changes to what counts as ruling:
  * RULE_INK: ruling ink is measured from the local paper level (median over PAPER_WIN px), at a lower threshold than
    curves (faint grey grids, 3bbf0c91; tinted paper is not ink, 3dd625d6);
  * only THIN horizontal runs are ruling: paper RULE_THIN_PX above and below (stage 1's GRID_COVER_THIN, moved before
    the cut). Image-log stripes, colour maps and solid blocks have ink above and below (55b966ac);
  * bilevel scans bridge gaps up to H_GAP_BILEVEL px (dashed grids, 54018006); ruling is pooled over RULE_SMOOTH
    blocks each side (sparse dotted grids, bd7502e1);
  * a stretch ruled by only 1 line per block counts where vertical grid lines back it (with_sparse: 0018ca82);
  * stretches split where the vertical grid breaks: a gutter or a grid that ends at a line on a stretch's first or
    last gap (split_at_gutters: the depth column crossed by major lines, 38c0e812);
  * an end with no vertical line under it moves out to the next line past a dense curve (past_curves: 20040336).
Then over the whole scan (sustained_tracks), block by block (not merged first: a skewed border drifts a little per
block, c633715c): track ends are linked into borders (chains_of, CHAIN_TOL). A long border covers BORDER_MIN_FRAC of
the rows (or BORDER_MIN_ROWS) and is steady (BORDER_STEADY: label text edges wander). Where BREAK_MIN long borders end
or start together the scan has a new layout (layout_breaks: 7d4a432d, 01eb41d9); each section gets its own long
borders, their x smoothed over neighbouring blocks. Tracks are built from them: a long left border and the next long
right border; a long border whose partner is short runs to the next long border or the scan's edge (a border that
comes and goes never cuts a track short). A ruled area between long borders that no track covers becomes a track if
ruled over GAP_RULED_SHARE of its rows (a curve column with only label underlines: 38c0e812). A section with no long
border is not trusted (kept whole).

Which pixels are in a track: label_map(bands, y0, n_rows, W) gives k inside track k, 0 outside, -1 on untrusted rows;
border_rows gives each border's x row by row (slanted on skewed scans). A track on the scan's edge has its border at
x = 0 or W - 1.
"""
import cv2
import numpy as np
from PIL import Image

from rogii import tracks as T
from rogii.images import remove_images

RULE_INK = 15            # darkness 0-255 (flattened) for ruling; faint grids missed -> lower; paper texture -> raise
PAPER_WIN = 31           # px: window of the median that gives the local paper level ruling ink is measured from
RULE_THIN_PX = 4         # px: paper this far above and below a ruling pixel (stage 1's GRID_COVER_THIN test)
RULE_THIN_WIN = 40       # px along the row
RULE_THIN_SHARE = 0.5
H_GAP_BILEVEL = 25       # px: dashed bilevel grids (gaps 15-20 px); text rows are not thin
RULE_SMOOTH = 1          # blocks each side whose ruling counts too (see stretches_of)...
RULE_SMOOTH_BILEVEL = 2  # ...bilevel: sparse dotted grids
BORDER_MIN_FRAC = 0.3    # a border must be found over this share of the rows...
BORDER_MIN_ROWS = 20000  # ...or this many rows
CHAIN_TOL = 35           # px between ends of consecutive blocks on one border (skew; ends that snap to the border line or
                         # the grid line next to it, 18 px apart: 0018ca82; or to either line of a double border, 30 px
                         # apart: c633715c). Ends join the nearest chain of their side: borders of one side are further apart
SMOOTH_N = 3             # a border's x at a band: median of its ends at the 2 x SMOOTH_N + 1 nearest bands (no jumps)
CHAIN_GAP = 2000         # rows a border may vanish for (titles)
GAP_RULED_SHARE = 0.5    # a ruled area between long borders is a track if ruled over this share of its rows (curve and
                         # label columns 0.67-0.92; a depth column crossed by ruling now and then 0.12: 01eb41d9)
SECTION_MIN = 4000       # rows: a layout section is at least this long...
BREAK_TOL = 1200         # ...and starts where BREAK_MIN long borders end (or start) within this many rows
BREAK_MIN = 2
BORDER_STEADY = 6.0      # px: mean move between consecutive blocks of a long border (borders 0-3.6 with skew and double
                         # lines; label text edges 7.8-10.2 cut a curve column and made a false layout break: 38c0e812)
SAME = 20                # px: a detected end this close to a long border is that border
SPARSE_V_LINES = 4       # a sparsely ruled stretch (1 line per block: 0018ca82's left track, 2 per block) is a track if
                         # it holds this many vertical grid lines and touches no stretch found by the strict rule (so
                         # depth lines never join two tracks across the depth column: 461bc809)
OCCLUDE_INK = 40         # darkness of curve ink (stage 1's ink threshold)
OCCLUDE_REACH = 150      # px: an end with no vertical line under it moves out to the next line this close...
OCCLUDE_SHARE = 0.3      # ...if this share of the rows between are inked: a dense curve hides the grid up to the
                         # border (20040336: ruling seemed to end at the curve's edge, 458, border line at 530); a
                         # depth column's numbers ink < 0.1
SPARSE_GROW_LINES = 2    # ...and at least this many vertical lines inside the part it grows by (461bc809's grid has
                         # lines ~95 px apart: the 40 px depth column passed the gap test alone)
GUTTER_RATIO = 2.0       # a gap between vertical lines this many times its two (equal within GRID_EVEN) neighbours,
GRID_EVEN = 0.25         # narrower than a track, is the depth column between two tracks (major lines cross it: 38c0e812)
GRID_END_RATIO = 4.0     # a stretch's first or last gap, wider than a track and this many times the even gaps beside
                         # it: the grid ends at that line, a track border (an unruled curve track next to a ruled one:
                         # 38c0e812 at x 717)
SPARSE_GAP = 1.5         # x the strict stretch's median vertical-line gap: widest gap allowed where it grows (with_sparse)


def thin_runs(ink, length, gap):
    """Horizontal runs >= length (gaps <= gap bridged) that are thin lines: paper RULE_THIN_PX above and below."""
    h = T.runs(ink, length, gap, True)
    k = RULE_THIN_PX
    above = np.zeros_like(ink); above[k:] = ink[:-k]
    below = np.zeros_like(ink); below[:-k] = ink[k:]
    thin = h & ~above & ~below
    win = (2 * RULE_THIN_WIN + 1, 1)
    n_thin = cv2.boxFilter(thin.astype(np.float32), -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    n_h = cv2.boxFilter(h.astype(np.float32), -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    return h & (n_thin >= RULE_THIN_SHARE * np.maximum(n_h, 1))


def block_evidence(rgb, m0, m1, gap):
    """Per column of one block: rows on thin horizontal runs, separate lines, the block's vertical lines, and the share
    of rows inked (OCCLUDE_INK)."""
    dark = T.darkness(rgb)
    dark = cv2.subtract(dark, cv2.medianBlur(dark, PAPER_WIN))   # above the local paper: tinted or speckled paper
    ink = dark >= RULE_INK                                        # (3dd625d6, paper darkness 32) is not all ink
    h = thin_runs(ink, T.H_LEN, gap)[m0:m1]
    rows = h.sum(axis=0).astype(np.int32)
    nlines = h[0].astype(np.int32) + (h[1:] & ~h[:-1]).sum(axis=0)
    return rows, nlines, T.vertical_lines(ink, dark, m0, m1), (dark[m0:m1] >= OCCLUDE_INK).mean(axis=0)


def stretches_of(rows, nlines, n_rows, n_blocks=1, per_block=T.H_LINES):
    # a window of n blocks: as many rows as one block needs, and per_block lines per block (bilevel: 1, sparse dotted
    # grids show 1-5 broken lines per block inside a track and none outside, bd7502e1; others H_LINES, else the depth
    # lines join the tracks across the depth column: 461bc809)
    on = ((rows >= T.H_TRACK * n_rows / n_blocks) & (nlines >= max(T.H_LINES, per_block * n_blocks))).astype(np.uint8)[None]
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((1, T.H_CLOSE), np.uint8))[0]
    ends = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(ends[::2], ends[1::2]) if b - a >= T.MIN_TRACK_W]


def gaps(xs, a, b):
    """Gaps between vertical lines in [a, b], its ends included."""
    return np.diff(np.r_[a, np.sort(xs[(xs > a) & (xs < b)]), b])


def with_sparse(strict, sparse, xs):
    """Add sparsely ruled stretches (1 line per block) to the strict ones. A sparse stretch touching no strict stretch is
    a track if it holds SPARSE_V_LINES vertical grid lines. Inside one that does, each strict stretch grows towards its
    neighbours (never past the next strict stretch) where no gap between vertical lines in the part it adds is wider
    than SPARSE_GAP x the strict part's median gap, with SPARSE_GROW_LINES lines in it: curve steps made a strict stretch end short of a sparse grid's border (0018ca82); the depth
    column has no vertical lines, so tracks never grow across it (461bc809)."""
    out = sorted(strict)
    for a, b in sparse:
        hit = [i for i, (c, d) in enumerate(out) if a < d and c < b]
        if not hit:
            if ((xs > a + 2) & (xs < b - 3)).sum() >= SPARSE_V_LINES:
                out.append((a, b))
                out.sort()
            continue
        for i in hit:
            c, d = out[i]
            g = max(float(np.median(gaps(xs, c, d))), 1.0) * SPARSE_GAP
            lo = max(a, out[i - 1][1] if i else 0)
            hi = min(b, out[i + 1][0] if i + 1 < len(out) else b)
            if lo < c and len(gaps(xs, lo, c)) > SPARSE_GROW_LINES and gaps(xs, lo, c).max() <= g:
                c = lo
            if hi > d and len(gaps(xs, d, hi)) > SPARSE_GROW_LINES and gaps(xs, d, hi).max() <= g:
                d = hi
            out[i] = (c, d)
    return out


def split_at_gutters(stretches, xs):
    """Split stretches where the vertical grid breaks: at a gutter (cut out) or where a regular grid ends (cut at
    that line). Only next to a regular grid: two equal gaps in a row on that side."""
    out = []
    for a, b in stretches:
        p = np.r_[a, np.sort(xs[(xs > a + 2) & (xs < b - 3)]), b]
        g = np.diff(p)
        cuts = []                                    # (left piece's end, right piece's start)
        for i in range(2, len(g) - 2):
            l2, l1, r1, r2 = g[i - 2], g[i - 1], g[i + 1], g[i + 2]
            even_l = abs(l1 - l2) <= GRID_EVEN * max(l1, l2)
            even_r = abs(r1 - r2) <= GRID_EVEN * max(r1, r2)
            if g[i] < T.MIN_TRACK_W and even_l and even_r and abs(l1 - r1) <= GRID_EVEN * max(l1, r1) \
                    and g[i] >= GUTTER_RATIO * max(l1, r1):
                cuts.append((p[i], p[i + 1]))
        for i in [len(g) - 1] if len(g) >= 3 else []:    # the stretch's last gap only: inside, a log grid's
            if g[i] >= T.MIN_TRACK_W and abs(g[i - 1] - g[i - 2]) <= GRID_EVEN * max(g[i - 1], g[i - 2]) \
                    and g[i] >= GRID_END_RATIO * g[i - 1]:
                cuts.append((p[i], p[i]))
        for i in [0] if len(g) >= 3 else []:              # ...and its first
            if g[i] >= T.MIN_TRACK_W and abs(g[i + 1] - g[i + 2]) <= GRID_EVEN * max(g[i + 1], g[i + 2]) \
                    and g[i] >= GRID_END_RATIO * g[i + 1]:
                cuts.append((p[i + 1], p[i + 1]))
        lo = a
        for e, s0 in sorted(set(cuts)):
            if e - lo >= T.MIN_TRACK_W:
                out.append((int(lo), int(round(e))))
            lo = max(lo, int(round(s0)))
        if b - lo >= T.MIN_TRACK_W:
            out.append((int(lo), b))
    return out


def past_curves(stretches, lines, inked):
    """Ends with no vertical line under them move out to the next vertical line (OCCLUDE_REACH) if the columns between
    are inked over OCCLUDE_SHARE of the rows (a dense curve hides the grid), never into the next stretch."""
    xs = np.array(sorted(l["x"] for l in lines))
    out = []
    for i, (a, b) in enumerate(stretches):
        lo = stretches[i - 1][1] if i else 0
        hi = stretches[i + 1][0] if i + 1 < len(stretches) else len(inked)
        if T.snap(b - 1, lines) is None:
            nxt = xs[(xs > b - 1) & (xs <= min(b - 1 + OCCLUDE_REACH, hi - 1))]
            if len(nxt) and inked[b:int(nxt[0])].mean() >= OCCLUDE_SHARE:
                b = int(nxt[0]) + 1
        if T.snap(a, lines) is None:
            prv = xs[(xs < a) & (xs >= max(a - OCCLUDE_REACH, lo))]
            if len(prv) and inked[int(prv[-1]) + 1:a].mean() >= OCCLUDE_SHARE:
                a = int(prv[-1])
        out.append((a, b))
    return out


def block_layouts(img, bilevel):
    """[(y0, y1, tracks)]: ruling judged over the block and RULE_SMOOTH blocks each side (sparse dotted grids leave
    too little in one block: bd7502e1), ends snapped to the block's own vertical lines."""
    H, W = img.height, img.width
    gap = H_GAP_BILEVEL if bilevel else T.H_GAP
    ev = []
    for y0 in range(0, H, T.BLOCK):
        y1 = min(H, y0 + T.BLOCK)
        if y1 - y0 < T.V_LEN and ev:
            ev.append((y0, y1) + ev[-1][2:])
            continue
        a, b = max(0, y0 - T.MARGIN), min(H, y1 + T.MARGIN)
        rgb, _ = remove_images(T.to_rgb(img.crop((0, a, W, b))))
        ev.append((y0, y1) + block_evidence(rgb, y0 - a, y1 - a, gap))
    S = RULE_SMOOTH_BILEVEL if bilevel else RULE_SMOOTH
    out = []
    for i, (y0, y1, _, _, lines, inked) in enumerate(ev):
        nb = ev[max(0, i - S):i + S + 1]
        rows = sum(e[2] for e in nb)
        nl = sum(e[3] for e in nb)
        n = sum(e[1] - e[0] for e in nb)
        tracks = []
        found = stretches_of(rows, nl, n, len(nb), 1 if bilevel else T.H_LINES)
        if not bilevel:
            found = with_sparse(found, stretches_of(rows, nl, n, len(nb), 1), np.array([l["x"] for l in lines]))
        found = split_at_gutters(found, np.array([l["x"] for l in lines]))
        found = past_curves(found, lines, inked)
        for a, b in found:
            left, right = T.snap(a, lines), T.snap(b - 1, lines)
            tracks.append(dict(xl=left["x"] if left else float(a), xr=right["x"] if right else float(b - 1),
                               snapped=[left is not None, right is not None], dividers=[]))
        out.append((y0, y1, tracks))
    return out


def chains_of(bands):
    """Borders: track ends of consecutive bands on the same side within CHAIN_TOL px (gaps up to CHAIN_GAP rows).
    [dict(side, rows, at={band: x})]."""
    chains = []
    for bi, b in enumerate(bands):
        for xl, xr in b["tracks"]:
            for side, x in (("l", xl), ("r", xr)):
                best = None
                for c in chains:
                    if c["side"] == side and abs(c["x"] - x) <= CHAIN_TOL and b["y0"] - c["y1"] <= CHAIN_GAP \
                            and bi not in c["at"] and (best is None or abs(c["x"] - x) < abs(best["x"] - x)):
                        best = c
                if best is None:
                    best = dict(side=side, rows=0, at={})
                    chains.append(best)
                best.update(x=x, y1=b["y1"])
                best["at"][bi] = x
                best["rows"] += b["y1"] - b["y0"]
    return chains


def x_at(chain, bi, bands):
    """The border's x at band bi: the median of its ends at the 2 x SMOOTH_N + 1 bands nearest bi (a skewed border
    drifts slowly; a jumping one is held steady). Inside its span only, and up to CHAIN_GAP rows past its first and
    last ends (scan tops and bottoms are often unruled for a few blocks)."""
    keys = sorted(chain["at"])
    if bi < keys[0] and bands[keys[0]]["y0"] - bands[bi]["y1"] > CHAIN_GAP:
        return None
    if bi > keys[-1] and bands[bi]["y0"] - bands[keys[-1]]["y1"] > CHAIN_GAP:
        return None
    k = np.searchsorted(keys, bi)
    near = keys[max(0, k - SMOOTH_N):k + SMOOTH_N + 1]
    return float(np.median([chain["at"][j] for j in near]))


def is_long(chain, need):
    """A border: found over `need` rows and steady (mean move between consecutive blocks <= BORDER_STEADY)."""
    keys = sorted(chain["at"])
    moves = np.abs(np.diff([chain["at"][k] for k in keys]))
    return chain["rows"] >= need and (not len(moves) or moves.mean() <= BORDER_STEADY)


def layout_breaks(bands, H):
    """Rows where the layout changes: at least BREAK_MIN long borders end (or start) within BREAK_TOL rows of each
    other, SECTION_MIN rows or more from the scan's ends (7d4a432d's last 12,000 rows are drawn at another scale;
    01eb41d9's last 20,000 have other tracks). Snapped to a block boundary."""
    need = min(BORDER_MIN_FRAC * H, BORDER_MIN_ROWS)
    ys = []
    for c in chains_of(bands):
        keys = sorted(c["at"])
        if not is_long(c, need):
            continue
        first, last = bands[keys[0]]["y0"], bands[keys[-1]]["y1"]
        if first >= SECTION_MIN:
            ys.append(first)
        if last <= H - SECTION_MIN:
            ys.append(last)
    ys.sort()
    breaks, group = [], []
    for y in ys + [None]:
        if y is not None and (not group or y - group[-1] <= BREAK_TOL):
            group.append(y)
            continue
        if len(group) >= BREAK_MIN:
            b = int(round(np.median(group) / T.BLOCK)) * T.BLOCK
            if (not breaks or b - breaks[-1] >= SECTION_MIN) and SECTION_MIN <= b <= H - SECTION_MIN:
                breaks.append(b)
        group = [y] if y is not None else []
    return breaks


def sustained_tracks(bands, H, W):
    """Per block: tracks from long borders, layout section by section (layout_breaks)."""
    cuts = [0] + layout_breaks(bands, H) + [H]
    out = []
    for s0, s1 in zip(cuts, cuts[1:]):
        sub = [b for b in bands if s0 <= b["y0"] < s1]
        if sub:
            out += section_tracks(sub, s1 - s0, W)
    merged = []
    for b in out:
        if merged and merged[-1]["tracks"] == b["tracks"] and merged[-1]["trusted"] == b["trusted"]:
            merged[-1]["y1"] = b["y1"]
        else:
            merged.append(b)
    return merged


def section_tracks(bands, H, W):
    chains = chains_of(bands)
    need = min(BORDER_MIN_FRAC * H, BORDER_MIN_ROWS)
    long = [c for c in chains if is_long(c, need)]
    if not long:
        return [dict(y0=bands[0]["y0"], y1=bands[-1]["y1"], tracks=[], dividers=[], trusted=False)]
    per_band, gaps_rows, gaps_all = [], {}, {}
    for bi, b in enumerate(bands):
        borders = sorted((x, c["side"], id(c)) for c in long if (x := x_at(c, bi, bands)) is not None)
        tracks = []
        for i, (x, side, _) in enumerate(borders):      # a long border without a long partner: the track runs to
            if side == "l":                              # the next long border or the scan's edge (never cut short
                nxt = borders[i + 1] if i + 1 < len(borders) else None    # by a border that comes and goes)
                tracks.append([x, nxt[0] if nxt and nxt[1] == "r" else (nxt[0] - 1 if nxt else W - 1)])
            else:
                prv = borders[i - 1] if i else None
                if not (prv and prv[1] == "l"):
                    tracks.append([prv[0] + 1 if prv else 0, x])
        # ruled areas between long borders that no track covers (a curve track with no grid of its own, whose only
        # ruling is label underlines: 38c0e812): keyed by the borders around them, kept if ruled long enough
        bounds = [(0, "edge", "L")] + borders + [(W - 1, "edge", "R")]
        gaps = []
        for (xa, sa, ia), (xb, sb, ib) in zip(bounds, bounds[1:]):
            if sa == "l" or sb == "r":
                continue                                 # inside a track
            lo, hi = (xa + 1 if sa == "r" else xa), (xb - 1 if sb == "l" else xb)
            ruled = sum(max(0, min(hi, r) - max(lo, l)) for l, r in b["tracks"])
            if hi - lo >= T.MIN_TRACK_W:
                gaps.append(((ia, ib), lo, hi))
                gaps_all[(ia, ib)] = gaps_all.get((ia, ib), 0) + b["y1"] - b["y0"]
                if ruled >= T.MIN_TRACK_W:
                    gaps_rows[(ia, ib)] = gaps_rows.get((ia, ib), 0) + b["y1"] - b["y0"]
        per_band.append((b, tracks, gaps))
    out = []
    for b, tracks, gaps in per_band:
        tracks = tracks + [[lo, hi] for key, lo, hi in gaps
                           if gaps_rows.get(key, 0) >= max(need, GAP_RULED_SHARE * gaps_all[key])]
        tracks = sorted([int(round(l)), int(round(r))] for l, r in tracks if r - l >= T.MIN_TRACK_W)
        out.append(dict(y0=b["y0"], y1=b["y1"], tracks=tracks, dividers=[], trusted=True))
    return out


def find_tracks(path):
    import preprocessing as pp
    with Image.open(path) as img:
        img.load()
        H, W = img.height, img.width
        probe = T.to_rgb(img.crop((0, H // 2, W, min(H, H // 2 + 2000))))
        bilevel = bool(pp.is_bilevel(probe))
        bands = [dict(y0=y0, y1=y1, tracks=[[t["xl"], t["xr"]] for t in ts]) for y0, y1, ts in block_layouts(img, bilevel)]
    return sustained_tracks(bands, H, W)      # per block, not merged first: a skewed border drifts block by block


def label_map(bands, y0, n_rows, W, pad=0):
    """int16 (n_rows, W) for scan rows y0..y0+n_rows: k inside track k of its row (counted from 1, widened by pad px
    each side), 0 outside; -1 on rows with no tracks (scan not trusted there: keep whole). Borders are interpolated
    between neighbouring bands (a skewed border is a slant, not steps) unless they jump by more than CHAIN_TOL."""
    lab = np.zeros((n_rows, W), np.int16)
    ys = np.arange(y0, y0 + n_rows)
    cols = np.arange(W)
    xl, xr = border_rows(bands, ys)
    for k in range(xl.shape[1]):
        ok = ~np.isnan(xl[:, k])
        if ok.any():
            a, b = np.round(xl[ok, k]) - pad, np.round(xr[ok, k]) + pad
            inside = (cols[None] >= a[:, None]) & (cols[None] <= b[:, None])
            sub = lab[ok]
            sub[inside & (sub == 0)] = k + 1
            lab[ok] = sub
    none = np.all(np.isnan(xl), axis=1)
    lab[none] = -1
    return lab


def border_rows(bands, ys):
    """(xl, xr): float arrays (len(ys), max tracks) of each track's borders at rows ys, NaN where a row has fewer
    tracks. Within a run of bands with the same number of tracks, borders ramp linearly over half a block either side
    of a band boundary when they move by <= CHAIN_TOL; otherwise they step."""
    n = max((len(b["tracks"]) for b in bands), default=0)
    xl = np.full((len(ys), n), np.nan)
    xr = np.full((len(ys), n), np.nan)
    for i, b in enumerate(bands):
        sel = (ys >= b["y0"]) & (ys < b["y1"])
        if not sel.any():
            continue
        y = ys[sel].astype(float)
        for k, (l, r) in enumerate(b["tracks"]):
            vl, vr = np.full(len(y), float(l)), np.full(len(y), float(r))
            for j, sgn in ((i - 1, -1), (i + 1, 1)):             # ramp towards the neighbour across the shared boundary
                if 0 <= j < len(bands) and len(bands[j]["tracks"]) == len(b["tracks"]):
                    nl, nr = bands[j]["tracks"][k]
                    edge = b["y0"] if sgn < 0 else b["y1"]
                    half = min(T.BLOCK, b["y1"] - b["y0"], bands[j]["y1"] - bands[j]["y0"]) / 2
                    w = np.clip(1 - np.abs(y + 0.5 - edge) / half, 0, 1) / 2   # 1/2 at the boundary, 0 half a block in
                    if abs(nl - l) <= CHAIN_TOL:
                        vl += w * (nl - l)
                    if abs(nr - r) <= CHAIN_TOL:
                        vr += w * (nr - r)
            xl[sel, k], xr[sel, k] = vl, vr
    return xl, xr
