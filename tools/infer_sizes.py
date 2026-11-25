"""Infer the footprint of furniture defs whose size isn't known (modded defs not installed) from where they stand.

Usage: python -I infer_sizes.py [furniture set config (default ../configs/f1.json)] [--extract DIR] [--workers N]
       [--limit N] [--mult M] [--add A] [--min-n N]

A building can't share a cell with a wall, door, rock or another building. For every classed piece (furniture_set
tables) and every candidate size sx x sz (1-6 each), placed at the piece's position and rotation by RimWorld's
OccupiedRect, count the pieces where that rect would hit a wall, door, rock, the map's edge, another piece's position
cell or a cell of another piece of known size. Every size hits now and then (stacked mod things, wall-mounted pieces
recorded inside the room: 5-15% for vanilla defs at their true size), but one size too large hits far more often
(beds: 10% at 1x2, 86% at 1x3). Per def: the largest candidate (by cells) whose hit rate is at most
min rate x --mult + --add, ties to the lower rate; defs with fewer than --min-n pieces are left out. Lights don't count as obstacles (mods hang wall lamps
over furniture).

The same rule runs on defs of known size, as a check: the report gives the share of their pieces whose size the rule
gets right, for a few values of mult and add.

Output (data/, never released): data/def_sizes_inferred.csv (def, sizeX, sizeZ, pieces, hit rate) for defs without a
known size; data/def_sizes_inferred.json (the check, overlaps between known pieces by class pair).
"""
import argparse
import collections
import csv
import json
import multiprocessing
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import categories  # noqa: E402
import furniture_set  # noqa: E402
import windows  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, ".."))
CAND = [(sx, sz) for sx in range(1, 7) for sz in range(1, 7)]
_g = {}


def _init(lcfg, vocab, tables):
    _g.update(cats=categories.Categories(lcfg, vocab), tables=tables)
    _g["empty_id"] = _g["cats"].ids[lcfg["categories"][0]["name"]]


def sat(a):
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.int64)
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s


def rect_sum(s, z0, x0, h, w):
    return s[z0 + h, x0 + w] - s[z0, x0 + w] - s[z0 + h, x0] + s[z0, x0]


def rects(cz, cx, rot, sx, sz):
    """Vectorised furniture_set.occupied over arrays of positions and rotations."""
    if sx == 1 and sz == 1:
        return cz, cx, np.ones_like(cz), np.ones_like(cz)
    hor = (rot == 1) | (rot == 3)
    w = np.where(hor, sz, sx)
    h = np.where(hor, sx, sz)
    cz = cz - (((rot == 1) | (rot == 2)) & (h % 2 == 0))
    cx = cx - (((rot == 2) | (rot == 3)) & (w % 2 == 0))
    return cz - (h - 1) // 2, cx - (w - 1) // 2, h, w


def overlap(a, b):
    (az, ax, ah, aw), (bz, bx, bh, bw) = a, b
    dz = np.minimum(az + ah, bz + bh) - np.maximum(az, bz)
    dx = np.minimum(ax + aw, bx + bw) - np.maximum(ax, bx)
    return np.maximum(dz, 0) * np.maximum(dx, 0)


def one(path):
    cls, size, light = _g["tables"]
    e = np.load(path)
    cat = _g["cats"].grid(e)
    rock = windows.rock_mask(e, cat, _g["empty_id"])
    blocked = ((e["edifice_flag"] & 3) > 0) | rock | ~e["valid"]
    H, W = blocked.shape
    t = e["things"]
    tz, tx = t["z"].astype(np.int64), t["x"].astype(np.int64)
    ok = (tz >= 0) & (tz < H) & (tx >= 0) & (tx < W)
    d = t["def"][ok].astype(np.int64)
    tz, tx, rot = tz[ok], tx[ok], (t["rot"][ok].astype(np.int64) & 3)
    sel = cls[d] >= 0
    d, tz, tx, rot = d[sel], tz[sel], tx[sel], rot[sel]
    if not len(d):
        return {}, collections.Counter()
    obst = ~light[cls[d]]
    anchors = np.zeros((H, W), np.int64)
    np.add.at(anchors, (tz[obst], tx[obst]), 1)
    sx, sz = size[d, 0].astype(np.int64), size[d, 1].astype(np.int64)
    known = (sx > 0) & obst
    cover = np.zeros((H, W), np.int64)
    paint = np.full((H, W), -1, np.int64)
    pairs = collections.Counter()
    for j in np.nonzero(known)[0]:
        z0, x0, h, w = furniture_set.occupied(int(tz[j]), int(tx[j]), int(rot[j]), int(sx[j]), int(sz[j]))
        za, xa, zb, xb = max(z0, 0), max(x0, 0), min(z0 + h, H), min(x0 + w, W)
        cover[za:zb, xa:xb] += 1
        p = paint[za:zb, xa:xb]
        for q in np.unique(p[p >= 0]):
            pairs[tuple(sorted((int(cls[d[q]]), int(cls[d[j]]))))] += 1
        p[p < 0] = j
    # anchors of other pieces inside a known footprint (lights included: that's how they show up)
    for j in range(len(d)):
        q = paint[tz[j], tx[j]]
        if q >= 0 and q != j:
            pairs[tuple(sorted((int(cls[d[q]]), int(cls[d[j]]))))] += 1
    S_b, S_a, S_c = sat(blocked.astype(np.int64)), sat(anchors), sat(cover)
    hits = np.zeros((len(d), len(CAND)), bool)
    true_r = None
    if known.any():
        true_r = [np.zeros_like(tz) for _ in range(4)]
        for j in np.nonzero(known)[0]:
            r = furniture_set.occupied(int(tz[j]), int(tx[j]), int(rot[j]), int(sx[j]), int(sz[j]))
            for i in range(4):
                true_r[i][j] = r[i]
    for k, (cx_, cz_) in enumerate(CAND):
        z0, x0, h, w = rects(tz, tx, rot, cx_, cz_)
        z0 = np.broadcast_to(z0, tz.shape)
        x0 = np.broadcast_to(x0, tz.shape)
        h, w = np.broadcast_to(h, tz.shape), np.broadcast_to(w, tz.shape)
        inside = (z0 >= 0) & (x0 >= 0) & (z0 + h <= H) & (x0 + w <= W)
        zc, xc = np.clip(z0, 0, H), np.clip(x0, 0, W)
        hc, wc = np.clip(z0 + h, 0, H) - zc, np.clip(x0 + w, 0, W) - xc
        b = rect_sum(S_b, zc, xc, hc, wc)
        a = rect_sum(S_a, zc, xc, hc, wc) - obst
        c = rect_sum(S_c, zc, xc, hc, wc)
        if true_r is not None:
            c = c - np.where(known, overlap((zc, xc, hc, wc), tuple(true_r)), 0)
        hits[:, k] = ~inside | (b > 0) | (a > 0) | (c > 0)
    out = {}
    for di in np.unique(d):
        m = d == di
        out[int(di)] = (int(m.sum()), hits[m].sum(0))
    return out, pairs


def decide(n, hit, mult, add):
    rate = hit / max(n, 1)
    tau = rate.min() * mult + add
    best = None
    for k, (sx, sz) in enumerate(CAND):
        if rate[k] <= tau:
            key = (sx * sz, -rate[k])
            if best is None or key > best[0]:
                best = (key, k)
    return (CAND[best[1]], float(rate[best[1]])) if best else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=os.path.join(ROOT, "configs", "f1.json"))
    ap.add_argument("--extract", default=os.path.join(ROOT, "data", "extract"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mult", type=float, default=1.2)
    ap.add_argument("--add", type=float, default=0.03)
    ap.add_argument("--min-n", type=int, default=30)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    lcfg = dict(windows.DEFAULTS)
    lcfg.update(json.load(open(os.path.join(ROOT, cfg["layout_config"]), encoding="utf-8")))
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    index = json.load(open(os.path.join(args.extract, "index.json"), encoding="utf-8"))
    sids = sorted(s for s, m in index.items() if "error" not in m)
    sids, _ = windows.snapshot_filter(sids, lcfg["snapshot_filter"])
    if args.limit:
        sids = sids[:args.limit]
    cls, size, anchor, covered, tokens, rot, info = furniture_set.build_tables(cfg, vocab, inferred=False)
    source = info["size_source"]
    classes = info["classes"]
    # sizes from facts / xml / name only (not the assumed 1x1)
    raw = size.copy()
    for i, s in enumerate(source):
        if s == "assumed_1x1":
            raw[i] = 0
    light = np.array([c == "light" for c in classes])
    print(f"{len(sids)} snapshots", flush=True)
    n_tot = collections.Counter()
    hit_tot = collections.defaultdict(lambda: np.zeros(len(CAND), np.int64))
    pairs = collections.Counter()
    paths = [os.path.join(args.extract, s + ".npz") for s in sids]
    with multiprocessing.Pool(args.workers, _init, (lcfg, vocab, (cls, raw, light))) as pool:
        for k, (res, pr) in enumerate(pool.imap_unordered(one, paths, chunksize=8), 1):
            for di, (n, h) in res.items():
                n_tot[di] += n
                hit_tot[di] += h
            pairs.update(pr)
            if k % 2000 == 0:
                print(f"  {k}/{len(paths)}", flush=True)

    names = vocab["thing"]["names"]
    check = {}
    for mult, add in [(m, a) for m in (1.2, 1.5, 2.0) for a in (0.01, 0.03, 0.05)]:
        right = total = 0
        wrong = collections.Counter()
        for di, n in n_tot.items():
            if raw[di, 0] == 0 or n < args.min_n:
                continue
            (s, _), truth = decide(n, hit_tot[di], mult, add), (int(raw[di, 0]), int(raw[di, 1]))
            total += n
            if s == truth:
                right += n
            else:
                wrong[f"{names[di]} {truth} -> {s}"] += n
        check[f"mult {mult} add {add}"] = {"right_share": right / max(total, 1), "pieces": total,
                           "largest_misses": wrong.most_common(15)}
        print(f"mult {mult} add {add}: known defs sized right for {right / max(total, 1):.1%} of {total:,} pieces", flush=True)

    rows = []
    for di, n in n_tot.items():
        if raw[di, 0] or source[di] not in ("unknown", "assumed_1x1") or n < args.min_n:
            continue
        s, r = decide(n, hit_tot[di], args.mult, args.add)
        if s:
            rows.append((names[di], s[0], s[1], n, round(r, 4), classes[cls[di]]))
    rows.sort(key=lambda r: -r[3])
    with open(os.path.join(ROOT, "data", "def_sizes_inferred.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["def", "sizeX", "sizeZ", "pieces", "hit_rate", "class"])
        w.writerows(rows)
    unk = sum(n for di, n in n_tot.items() if raw[di, 0] == 0)
    done = sum(r[3] for r in rows)
    print(f"inferred {len(rows)} defs covering {done:,} of {unk:,} pieces of unknown size (mult {args.mult}, add {args.add})")
    json.dump({"mult": args.mult, "add": args.add, "min_n": args.min_n, "check": check,
               "overlaps_by_class_pair": {f"{classes[a]} / {classes[b]}": v for (a, b), v in pairs.most_common(40)}},
              open(os.path.join(ROOT, "data", "def_sizes_inferred.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
