"""Picture page of random windows of an obstacle (v8) set: per window, what v6 trained on (rock left standing, old
mountain rule) beside the v8 window (the before-obstacle layer as cond; dug and bridged cells in the loss).

Usage: python -I tools/obstacle_preview.py <set dir> [--n 50] [--out docs/history/v8_obstacle/<date>_windows]
Half the windows come from verified blueprints (true terrain, terrain_known = 1), half from the rest; both random.
"""
import argparse
import html
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "train"))
import render  # noqa: E402
import windows  # noqa: E402

ROCK = np.array((112, 104, 96), np.uint8)
WATER = np.array((40, 80, 150), np.uint8)
DUG = np.array((240, 150, 40), np.uint8)


def old_rock(cfg, vocab, sid, extract_dir):
    """The v6 cond of the whole padded snapshot: rock left standing by the extract's (old) mountain mask."""
    c = dict(cfg)
    c.pop("obstacle", None)
    windows._init(c, vocab)
    e, nat = windows.natural_free(np.load(os.path.join(extract_dir, sid + ".npz")))
    cat = windows._cats.grid(e)
    empty_id = windows._cats.ids[cfg["categories"][0]["name"]]
    cat[nat] = empty_id
    rock = windows.rock_mask(e, cat, empty_id) | nat
    P = cfg["window"]
    H = int(e["valid"].any(1).nonzero()[0].max()) + 1 if e["valid"].any() else 0
    if cfg.get("stretch_rock") and H > 0:
        rp = np.pad(rock[:H], ((P, P + rock.shape[0] - H), (P, P)), mode="edge")
        rp[P + H:, :] = False
        return rp
    return np.pad(rock, P)


def water_truth(sid, shape, P):
    p = os.path.join(HERE, "..", "data", "terrain", sid + ".txt")
    out = np.zeros((shape[0] + 2 * P, shape[1] + 2 * P), bool)
    if not os.path.exists(p):
        return out
    lines = [l for l in open(p, encoding="utf-8").read().split("\n")[1:] if l]
    for z, l in enumerate(lines[:shape[0]]):
        row = np.array([ch in "Ww," for ch in l[:shape[1]]], bool)
        out[P + z, P:P + len(row)] = row
    return out


OUTSIDE = np.array((95, 60, 150), np.uint8)
EXTENT = np.array((235, 215, 60), np.uint8)
EDGE = {0: (80, 190, 90), 1: (235, 235, 235), 2: (125, 115, 165), 3: (160, 100, 50)}   # base, exposed, unknown, blocked
BAR = 7


def panel(cells, lut, obst, water, loss, empty_id, scale, mark_dug, outside):
    img = lut[cells].copy()
    free = obst & (cells == empty_id)
    img[free] = ROCK
    img[free & water] = WATER
    if mark_dug:
        dug = obst & (cells != empty_id)
        img[dug] = (0.55 * img[dug] + 0.45 * DUG).astype(np.uint8)
    img[~loss & ~free] = (img[~loss & ~free] * 0.45).astype(np.uint8)
    if outside.any():
        # beyond the captured rectangle: tinted; the capture line in yellow (the first cell outside)
        img[outside] = (0.6 * img[outside] + 0.4 * OUTSIDE).astype(np.uint8)
        line = outside & ndimage.binary_dilation(~outside, np.ones((3, 3), bool))
        img[line] = EXTENT
    return img[::-1].repeat(scale, 0).repeat(scale, 1)


def edge_frame(img, quarters):
    """A BAR-pixel frame around a north-up picture: per side (N, E, S, W) four segments coloured by the quarter's edge
    label (N and S west to east, E and W south to north)."""
    h, w, _ = img.shape
    out = np.full((h + 2 * BAR, w + 2 * BAR, 3), 12, np.uint8)
    out[BAR:BAR + h, BAR:BAR + w] = img
    for q in range(4):
        cs = slice(BAR + q * w // 4, BAR + (q + 1) * w // 4)
        rs = slice(BAR + h - (q + 1) * h // 4, BAR + h - q * h // 4)      # south to north = bottom up
        out[:BAR, cs] = EDGE[int(quarters[0][q])]
        out[BAR + h:, cs] = EDGE[int(quarters[2][q])]
        out[rs, BAR + w:] = EDGE[int(quarters[1][q])]
        out[rs, :BAR] = EDGE[int(quarters[3][q])]
    return out


def outside_mask(shape, z, x, W):
    """(W, W) True beyond the snapshot's captured rectangle (shape = its grid) for a window at snapshot (z, x)."""
    zz, xx = np.indices((W, W))
    zz, xx = zz + z, xx + x
    return (zz < 0) | (zz >= shape[0]) | (xx < 0) | (xx >= shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--split", default="train")
    ap.add_argument("--extract", default=os.path.join(HERE, "..", "data", "extract"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "history", "v8_obstacle", "2026-11-30_windows"))
    ap.add_argument("--scale", type=int, default=4)
    args = ap.parse_args()
    man = json.load(open(os.path.join(args.set, "manifest.json"), encoding="utf-8"))
    cfg = man["config"]
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    d = np.load(os.path.join(args.set, args.split + ".npz"))
    names = {c["id"]: c["name"] for c in cfg["categories"]}
    empty_id = cfg["categories"][0]["id"]
    lut = np.array([render.COLORS.get(names.get(i, ""), (255, 0, 255)) for i in range(max(names) + 1)], np.uint8)
    known = d["terrain_known"].astype(bool)
    rng = np.random.default_rng(3)
    a = np.nonzero(known)[0]
    b = np.nonzero(~known)[0]
    pick = list(rng.choice(a, min(len(a), args.n // 2), replace=False)) + \
        list(rng.choice(b, min(len(b), args.n - min(len(a), args.n // 2)), replace=False))
    os.makedirs(args.out, exist_ok=True)
    P, W = cfg["window"], cfg["window"]

    # share of each window beyond the captured rectangle (all windows of the split), to choose a limit
    shapes = {}

    def shape_of(si):
        if si not in shapes:
            shapes[si] = np.load(os.path.join(args.extract, man["snapshots"][si] + ".npz"))["valid"].shape
        return shapes[si]

    out_share = np.empty(len(d["source"]))
    for i, (si, z, x) in enumerate(d["source"]):
        H, Wd = shape_of(si)
        oz = max(0, -z) + max(0, z + W - H)
        ox = max(0, -x) + max(0, x + W - Wd)
        out_share[i] = 1 - (W - min(oz, W)) * (W - min(ox, W)) / (W * W)
    edges_ = [0, 1e-9, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 1.01]
    whole = d["whole"].astype(bool)
    rows_ = []
    for lo, hi in zip(edges_[:-1], edges_[1:]):
        sel = (out_share >= lo) & (out_share < hi)
        lab = "0%" if hi < 1e-6 else f"{lo:.0%} to {min(hi, 1):.0%}"
        rows_.append(f"<tr><td>{lab}</td><td>{sel.sum():,}</td><td>{sel.mean():.1%}</td>"
                     f"<td>{(sel & whole).sum():,}</td><td>{(sel & known).sum():,}</td></tr>")
    cum = "".join(f"<tr><td>more than {t:.0%}</td><td>{(out_share > t).sum():,}</td><td>{(out_share > t).mean():.1%}</td>"
                  f"<td>{(whole & (out_share > t)).sum():,}</td><td>{(known & (out_share > t)).sum():,}</td></tr>"
                  for t in (0.25, 0.4, 0.5, 0.6, 0.75))

    figs = []
    cache = {}
    for j, i in enumerate(pick):
        si, z, x = d["source"][i]
        sid = man["snapshots"][si]
        if sid not in cache:
            cache = {sid: old_rock(cfg, vocab, sid, args.extract)}
        old = cache[sid][z + P:z + P + W, x + P:x + P + W]
        cells, cond, loss = d["cells"][i], d["cond"][i] == 1, d["loss_mask"][i]
        shape = shape_of(si)
        outside = outside_mask(shape, z, x, W)
        if known[i]:
            water = water_truth(sid, shape, P)[z + P:z + P + W, x + P:x + P + W]
        else:
            water = np.zeros_like(cond)
        # v6 had no out-of-loss obstacle beyond its rock: v8's unbuilt obstacle cells are plain ground there
        left = panel(cells, lut, old, np.zeros_like(cond), loss | old | (cond & (cells == empty_id)), empty_id,
                     args.scale, False, outside)
        left = np.pad(left, ((BAR, BAR), (BAR, BAR), (0, 0)), constant_values=12)
        right = edge_frame(panel(cells, lut, cond, water, loss, empty_id, args.scale, True, outside), d["exposed_q"][i])
        gap = np.full((left.shape[0], 8, 3), 12, np.uint8)
        f = f"w{j:02d}.png"
        Image.fromarray(np.concatenate([left, gap, right], 1)).save(os.path.join(args.out, f))
        dug = int((cond & (cells != empty_id)).sum())
        q = d["exposed_q"][i]
        edge_txt = " ".join(s + ":" + "".join("BXUK"[int(v)] for v in q[k]) for k, s in enumerate("NESW"))
        cap = (f"#{j} {'verified' if known[i] else 'rebuilt'} · {sid[:8]} · {'whole base · ' if d['whole'][i] else ''}"
               f"beyond blueprint {out_share[i]:.0%} · rock v6 {old.mean():.0%} → obstacle v8 {cond.mean():.0%}"
               f"{f' (water {(water & cond).mean():.0%})' if water.any() else ''} · dug/bridged in loss {dug}"
               f" · edges {edge_txt}")
        figs.append(f"<figure><img src='{f}'><figcaption>{html.escape(cap)}</figcaption></figure>")
    st = man["filter_counts"]
    sp = man["splits"]
    page = f"""<!doctype html><meta charset="utf-8"><title>v8 obstacle windows</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:20px;max-width:1500px}}
img{{image-rendering:pixelated;max-width:100%}}figure{{display:inline-block;margin:10px 14px 10px 0;vertical-align:top}}
figcaption{{color:#aaa;font-size:12px;max-width:{2 * (W * args.scale + 2 * BAR) + 8}px}}
table{{border-collapse:collapse;margin:8px 16px 20px 0;display:inline-table;vertical-align:top}}
td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}td:first-child,th:first-child{{text-align:left}}
.k{{display:inline-block;width:12px;height:12px;vertical-align:middle;margin:0 4px 0 12px}}</style>
<h1>v8 windows: the "before" obstacle layer, edges and blueprint extent</h1>
<p>Set {html.escape(cfg["name"])} ({args.split}: {sp[args.split]["windows"]:,} windows, of them
{int(known.sum()):,} from verified blueprints). {len(pick)} windows: the first {min(len(a), args.n // 2)}
random among verified blueprints (true terrain, terrain_known = 1), the rest random among the others (rock rebuilt
from the blueprint). Snapshots {st.get("snapshots_with_windows", 0):,} with windows; terrain known for
{st.get("snapshots_terrain_known", 0):,}.</p>
<h2>How much of each window lies beyond the blueprint ({args.split}, all {len(out_share):,} windows)</h2>
<p>Windows are cut from the snapshot padded by one window of empty ground (stretched rock where the capture ends in
rock), so a window can reach past what RealRuins captured. Nothing is known there: it is shown as open ground, and
the edge labels there come from the capture margin rule (tools/windows.py exposed_sides).</p>
<table><tr><th>beyond blueprint</th><th>windows</th><th>share</th><th>whole base</th><th>verified</th></tr>
{''.join(rows_)}</table>
<table><tr><th>a limit would drop</th><th>windows</th><th>share</th><th>whole base</th><th>verified</th></tr>{cum}</table>
<h2>Windows</h2>
<p>Each window, north up: <b>left</b> what v6 trained on (rock left standing, old mountain rule); <b>right</b> the
v8 window, framed by its edge input (each side in four quarters; N and S west to east, E and W south to north):
<span class=k style="background:#50be5a"></span>base (B: more base beyond)
<span class=k style="background:#ebebeb"></span>exposed (X: open ground beyond)
<span class=k style="background:#7d73a5"></span>unknown (U)
<span class=k style="background:#a06432"></span>blocked (K: mostly rock beyond).<br>
<span class=k style="background:#5f3c96"></span>purple tint: beyond the blueprint's captured rectangle
<span class=k style="background:#ebd73c"></span>yellow: the capture line (first cell outside) ·
<span class=k style="background:#706860"></span>obstacle (cond 1, nothing built: out of the loss)
<span class=k style="background:#285096"></span>water (true terrain, verified windows only)
<span class=k style="background:#f09628"></span>orange tint: built on an obstacle cell (dug or bridged; in the loss)
· dimmed: out of the loss (cut buildings, ships, killboxes). Room colours as in the sample sheets.</p>
{''.join(figs)}"""
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"report in {args.out}/index.html")


if __name__ == "__main__":
    main()
