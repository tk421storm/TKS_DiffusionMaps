"""Quality per window: installed wealth inside the window, and how much of its structure bounds rooms (PLAN_v6).

wealth   market value (data/blueprint_defs.csv, the in-game "Blueprint wealth and defs" action) of the installed
         buildings and floors on the window's cells that are in the loss: walls and doors (the extract keeps no stuff
         for them, so a def's count-weighted mean over stuffs), other buildings at their origin cell (by def and
         stuff), floors. Items and minified things count nothing, nor defs that are not loaded (other mods), except
         wall-like edifices, valued as a granite wall like the wealth action does. Natural edifices (fleshmass) count
         nothing.
wealth_score  percentile of the window's wealth among windows of the same tech level (the snapshot's highest
         research, data/quality/quality.csv; none = neolithic); wealth_bucket its quartile.
room     walled area (v6 of the report, 2026-11-24): the window's cells in the loss inside spaces walled in on every
         side: open cells (no wall, door or rock; one-cell wall gaps closed as in the set, cfg close_gaps) not
         reaching the capture edge, MIN_ROOM..MAX_ROOM cells, roofed or not, with walls and doors making at least
         WALL_BORDER of the space's border (cell-neighbour pairs, a wall shared by two spaces counts for both), so
         pockets in rock drop out. An amount, not a share: a window with one small box scores its box's cells.
         room_roofed: the same count for roofed, typed rooms only (tools/rooms.py), for comparison.
         room_score / room_bucket: percentile and quartile over all windows.
quality  the training input (user, 2026-11-24): (ROOM_WEIGHT * room_score + WEALTH_WEIGHT * wealth_score) /
         (ROOM_WEIGHT + WEALTH_WEIGHT), ranked again over all windows: quality_score, quality_bucket (quartile).
         Rooms lean slightly ahead (1.0 against 0.8); --combine recomputes it from the saved scores in seconds.

Usage: python -I tools/window_quality.py [set dir] [--snapshot NAME]
       python -I tools/window_quality.py --combine [--room-weight 1.0] [--wealth-weight 0.8]
Output: <set>/quality.npz (quality bucket per window, read by training), data/quality/windows_<split>.npz (wealth, base cells, wealth_score, wealth_bucket, room, room_score,
room_bucket per window, in set order), report_windows.html and img_windows/; --snapshot copies the report to
docs/history/quality/NAME/.
"""
import argparse
import csv
import html
import json
import multiprocessing
import os
import random
import re
import shutil
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import window_report as wr  # noqa: E402
import windows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "data", "quality")
TECH = {"Undefined": "Neolithic", "": "Neolithic"}
MIN_STRUCT = 20
MIN_ROOM, MAX_ROOM = 4, 2500
WALL_BORDER = 0.5
BUCKETS = 4
ROOM_WEIGHT, WEALTH_WEIGHT = 1.0, 0.8
WALL_FALLBACK = 7.92          # granite block wall, as the wealth action values unloaded wall-like defs
_v = None


def value_tables(vocab, natural):
    """Per vocab id: edifice value, terrain value, and a dict (thing id, stuff id) -> value with per-thing means."""
    pair, mean_num, mean_den, terr = {}, {}, {}, {}
    with open(os.path.join(ROOT, "data", "blueprint_defs.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                v = float(r["marketValue"])
            except ValueError:
                continue
            if r["kind"] == "terrain":
                terr[r["def"]] = v
            elif r["category"] == "Building":
                pair[(r["def"], r["stuff"])] = v
                n = int(r["count"] or 0)
                mean_num[r["def"]] = mean_num.get(r["def"], 0) + v * n
                mean_den[r["def"]] = mean_den.get(r["def"], 0) + n
    nat = re.compile(natural) if natural else None
    mean = {d: mean_num[d] / mean_den[d] for d in mean_num if mean_den[d]}

    def ok(d):
        return not (nat and nat.search(d))
    ed = np.array([mean.get(d, WALL_FALLBACK if d else 0.0) if ok(d) else 0.0 for d in vocab["edifice"]["names"]],
                  np.float32)
    te = np.array([terr.get(d, 0.0) for d in vocab["terrain"]["names"]], np.float32)
    things, stuffs = vocab["thing"]["names"], vocab["stuff"]["names"]
    th_mean = np.array([mean.get(d, 0.0) if ok(d) else 0.0 for d in things], np.float32)
    return ed, te, th_mean, pair, things, stuffs


def _init(vocab, natural, cfg):
    global _v
    _v = value_tables(vocab, natural)
    windows._init(cfg, vocab)


def wealth_grid(sid):
    ed, te, th_mean, pair, things, stuffs = _v
    e = np.load(os.path.join(ROOT, "data", "extract", sid + ".npz"))
    g = ed[e["edifice_id"]] + te[e["terrain_id"]]
    t = e["things"]
    if len(t):
        val = th_mean[t["def"]].copy()
        for k, (d, s) in enumerate(zip(t["def"], t["stuff"])):
            v = pair.get((things[d], stuffs[s]))
            if v is not None and val[k] > 0:
                val[k] = v
        np.add.at(g, (t["z"], t["x"]), val)
    g[~e["valid"].astype(bool)] = 0
    return g


def room_grids(sid):
    """Snapshot grids: wall-like structure, walled spaces, roofed typed rooms."""
    cats = windows._cats
    e, nat = windows.natural_free(np.load(os.path.join(ROOT, "data", "extract", sid + ".npz")))
    cat = cats.grid(e)
    cat[nat] = cats.ids["empty"]
    rock = windows.rock_mask(e, cat, cats.ids["empty"]) | nat
    valid = e["valid"].astype(bool)
    walls = (e["edifice_flag"] & 3) > 0
    L = {}
    windows._rooms.assign(e, cat, walls | rock, valid, L)
    roofed = L["room_type"][L["lab"]] > 0
    open_ = ~walls & ~rock & valid
    lab, k = ndimage.label(open_)
    size = np.bincount(lab.ravel(), minlength=k + 1)
    edge = np.zeros(k + 1, bool)
    edge[np.unique(lab[~ndimage.binary_erosion(valid, border_value=0) & open_])] = True
    # border of each space as (open cell, 4-neighbour) pairs: walls/doors against walls, rock and the capture edge
    bw, bd = np.zeros(k + 1), np.zeros(k + 1)
    H, W = lab.shape
    pw, pb = np.pad(walls, 1), np.pad(walls | rock | ~valid, 1, constant_values=True)
    inside = lab > 0
    for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        np.add.at(bw, lab[inside & pw[1 + dz:1 + dz + H, 1 + dx:1 + dx + W]], 1)
        np.add.at(bd, lab[inside & pb[1 + dz:1 + dz + H, 1 + dx:1 + dx + W]], 1)
    good = ~edge & (size >= MIN_ROOM) & (size <= MAX_ROOM) & (bw >= WALL_BORDER * np.maximum(bd, 1))
    good[0] = False
    struct = np.isin(cat, [cats.ids[n] for n in ("wall", "door", "embrasure", "wall_mounted")])
    return struct, good[lab], roofed


def crop(g, z, x, n):
    out = np.zeros((n, n), g.dtype)
    H, W = g.shape
    z0, x0, z1, x1 = max(z, 0), max(x, 0), min(z + n, H), min(x + n, W)
    if z1 > z0 and x1 > x0:
        out[z0 - z:z1 - z, x0 - x:x1 - x] = g[z0:z1, x0:x1]
    return out


def job(args):
    sid, items = args          # items: [(row, z, x, loss)]
    g = wealth_grid(sid)
    st, ne, nr = room_grids(sid)
    out = []
    for row, z, x, loss in items:
        n = loss.shape[0]
        s = crop(st, z, x, n) & loss
        k = int(s.sum())
        out.append((row, float(crop(g, z, x, n)[loss].sum()), k,
                    float((crop(ne, z, x, n) & loss).sum()), float((crop(nr, z, x, n) & loss).sum())))
    return out


def combine(room_weight=ROOM_WEIGHT, wealth_weight=WEALTH_WEIGHT, set_dir=None):
    """Adds quality_score / quality_bucket to the saved data/quality/windows_<split>.npz (ranked over both splits) and,
    with set_dir, writes <set_dir>/quality.npz for training (train/data.py): per split the bucket and the window
    sources it was scored on, so a recut set is caught."""
    paths = [os.path.join(OUT, f"windows_{sp}.npz") for sp in ("train", "val")]
    data = [dict(np.load(p)) for p in paths]
    mix = np.concatenate([(room_weight * d["room_score"] + wealth_weight * d["wealth_score"]) /
                          (room_weight + wealth_weight) for d in data])
    qs = ranks(mix)
    qb = np.minimum(BUCKETS - 1, (qs * BUCKETS).astype(int))
    a = 0
    for p, d in zip(paths, data):
        n = len(d["room_score"])
        d.update(quality_score=qs[a:a + n].astype(np.float32), quality_bucket=qb[a:a + n].astype(np.uint8),
                 quality_weights=np.array([room_weight, wealth_weight], np.float32))
        a += n
        np.savez_compressed(p, **d)
    if set_dir:
        out = {"buckets": np.array(BUCKETS), "weights": np.array([room_weight, wealth_weight], np.float32)}
        a = 0
        for sp, d in zip(("train", "val"), data):
            n = len(d["room_score"])
            out[sp] = qb[a:a + n].astype(np.uint8)
            out[sp + "_source"] = np.load(os.path.join(set_dir, sp + ".npz"))["source"]
            if len(out[sp + "_source"]) != n:
                raise SystemExit(f"{set_dir} {sp} has {len(out[sp + '_source'])} windows, the scores {n}: rescore")
            a += n
        np.savez_compressed(os.path.join(set_dir, "quality.npz"), **out)
    return qs, qb


def ranks(v):
    v = np.asarray(v, float)
    return (np.argsort(np.argsort(v, kind="stable"), kind="stable") + 0.5) / max(len(v), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", nargs="?", default=os.path.join(ROOT, "data", "sets", "v5_64_preview"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--snapshot", default="")
    ap.add_argument("--combine", action="store_true", help="only recompute the quality score from saved scores")
    ap.add_argument("--room-weight", type=float, default=ROOM_WEIGHT)
    ap.add_argument("--wealth-weight", type=float, default=WEALTH_WEIGHT)
    args = ap.parse_args()
    if args.combine:
        combine(args.room_weight, args.wealth_weight, args.set)
        print(f"quality = ({args.room_weight} room + {args.wealth_weight} wealth), written to {OUT}")
        return
    man = json.load(open(os.path.join(args.set, "manifest.json"), encoding="utf-8"))
    cfg = man["config"]
    snaps = man["snapshots"]
    cats = {c["name"]: c["id"] for c in cfg["categories"]}
    tech = {}
    with open(os.path.join(OUT, "quality.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            tech[r["sid"]] = r["tech"]
    vocab = json.load(open(os.path.join(ROOT, "data", "extract", "vocab.json"), encoding="utf-8"))

    splits = {sp: np.load(os.path.join(args.set, sp + ".npz")) for sp in ("train", "val")}
    allw = []                    # (split, i)
    res = {}
    for sp, d in splits.items():
        n = len(d["cells"])
        loss, src = d["loss_mask"].astype(bool), d["source"]
        r = {"wealth": np.zeros(n, np.float32), "room": np.zeros(n, np.float32),
             "room_roofed": np.zeros(n, np.float32), "struct": np.zeros(n, np.int32)}
        groups = {}
        for i in range(n):
            groups.setdefault(int(src[i, 0]), []).append((i, int(src[i, 1]), int(src[i, 2]), loss[i]))
        jobs = [(snaps[s], items) for s, items in groups.items()]
        with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2), _init,
                                  (vocab, cfg.get("natural_edifices", ""), cfg)) as pool:
            for out in pool.imap_unordered(job, jobs, chunksize=8):
                for i, w, k, rm, rr_ in out:
                    r["wealth"][i], r["struct"][i], r["room"][i], r["room_roofed"][i] = w, k, rm, rr_
        r["tech"] = np.array([TECH.get(tech.get(snaps[s], ""), tech.get(snaps[s], "Neolithic")) for s in src[:, 0]])
        res[sp] = r
        allw += [(sp, i) for i in range(n)]
        print(sp, n, "windows")

    # scores over train and val together
    W = np.concatenate([res[sp]["wealth"] for sp in splits])
    T = np.concatenate([res[sp]["tech"] for sp in splits])
    R = np.concatenate([res[sp]["room"] for sp in splits])
    RR = np.concatenate([res[sp]["room_roofed"] for sp in splits])
    S = np.concatenate([res[sp]["struct"] for sp in splits])
    ws = np.zeros(len(W))
    for t in np.unique(T):
        m = T == t
        ws[m] = ranks(W[m])
    rs = np.zeros(len(R))
    ok = np.ones(len(S), bool)        # v6: every window gets a room score
    rs[ok] = ranks(R[ok])
    wb = np.minimum(BUCKETS - 1, (ws * BUCKETS).astype(int))
    rb = np.where(ok, np.minimum(BUCKETS - 1, (rs * BUCKETS).astype(int)), 0)
    a = 0
    for sp in splits:
        r = res[sp]
        n = len(r["wealth"])
        r.update(wealth_score=ws[a:a + n].astype(np.float32), wealth_bucket=wb[a:a + n].astype(np.uint8),
                 room_score=rs[a:a + n].astype(np.float32), room_bucket=rb[a:a + n].astype(np.uint8))
        a += n
        np.savez_compressed(os.path.join(OUT, f"windows_{sp}.npz"),
                            **{k: v for k, v in r.items() if k != "tech"})
    combine(args.room_weight, args.wealth_weight, args.set)

    # report
    rng = random.Random(args.seed)
    pal = wr.palette(cfg)
    img_dir = os.path.join(OUT, "img_windows")
    shutil.rmtree(img_dir, ignore_errors=True)
    os.makedirs(img_dir)
    idx = np.arange(len(W))
    corr = np.corrcoef(ws[ok], rs[ok])[0, 1]

    def pick(mask, k):
        pool = idx[mask].tolist()
        return rng.sample(pool, min(k, len(pool)))
    sections = [
        ("W4", "Top wealth quarter (within tech level), random", pick(wb == 3, 15)),
        ("W1", "Lowest wealth quarter, random", pick(wb == 0, 15)),
        ("R4", "Top room quarter, random", pick(ok & (rb == 3), 15)),
        ("R1", "Lowest room quarter, random", pick(ok & (rb == 0), 15)),
        ("HH", "Top wealth and top room quarter", pick((wb == 3) & ok & (rb == 3), 10)),
        ("HL", "Top wealth, lowest room quarter", pick((wb == 3) & ok & (rb == 0), 10)),
        ("LH", "Lowest wealth, top room quarter", pick((wb == 0) & ok & (rb == 3), 10)),
        ("LL", "Lowest wealth and lowest room quarter", pick((wb == 0) & ok & (rb == 0), 10)),
    ]
    flagged = [k for k, (sp, i) in enumerate(allw)
               if snaps[int(splits[sp]["source"][i, 0])][:8] in ("B37DBD16", "12986D21")]
    if flagged:
        sections.append(("F", "Windows of the user's cards Q1-11 (B37DBD16) and Q1-12 (12986D21)",
                         rng.sample(flagged, min(10, len(flagged)))))
    cross = np.zeros((BUCKETS, BUCKETS), int)
    for w_, r_ in zip(wb[ok], rb[ok]):
        cross[w_, r_] += 1
    med = {t: float(np.median(W[T == t])) for t in np.unique(T)}
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Window quality</title><style>
body{{background:#121417;color:#ddd;font:14px system-ui,sans-serif;margin:16px}} h1{{font-size:20px}}
h2{{font-size:16px;margin-top:28px}} .grid{{display:flex;flex-wrap:wrap;gap:12px}}
.card{{background:#1c1f24;padding:8px;border-radius:6px;font-size:12px;max-width:100%}} .card img{{display:block;max-width:100%}}
code{{color:#9cf}} table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #333;padding:2px 8px;text-align:right}}
</style></head><body><h1>Window quality: installed wealth and rooms, per window</h1>
<p>{len(W):,} windows of <code>{html.escape(cfg['name'])}</code>. <b>Wealth</b> = market value of the installed buildings
and floors on the window's cells in the loss (items, minified things, ships and fleshmass count nothing), ranked
within the snapshot's tech level. <b>Room</b> = walled area: the window's cells inside spaces walled in on every side
(roofed or not, {MIN_ROOM}-{MAX_ROOM:,} cells, walls and doors at least {WALL_BORDER:.0%} of the border so rock pockets
drop out; one-cell wall gaps closed), ranked over all windows. Quartile edges: {', '.join(f'{v:,.0f}' for v in
np.quantile(R, [0.25, 0.5, 0.75]))} cells. Correlation of the two scores: {corr:.2f}.</p>
<table><tr><th>tech</th><th>windows</th><th>median window wealth</th></tr>
{''.join(f'<tr><td>{t}</td><td>{(T == t).sum():,}</td><td>{med[t]:,.0f}</td></tr>' for t in sorted(med, key=med.get))}</table>
<table><tr><th>wealth \\ room</th>{''.join(f'<th>R{b + 1}</th>' for b in range(BUCKETS))}</tr>
{''.join('<tr><th>W' + str(w_ + 1) + '</th>' + ''.join(f'<td>{cross[w_, r_]:,}</td>' for r_ in range(BUCKETS)) + '</tr>' for w_ in reversed(range(BUCKETS)))}</table>
<p>Cards: the window as training sees it (north up, rock brown, out of the loss hatched, edge quarters as bars).
Tell me a label (like W4-3) if a bucket looks wrong.</p>"""]
    for key, title, ks in sections:
        parts.append(f"<h2>{key}. {html.escape(title)}</h2><div class='grid'>")
        for j, k in enumerate(ks, 1):
            sp, i = allw[k]
            d = splits[sp]
            label = f"{key}-{j}"
            cells = d["cells"][i]
            zero = np.zeros(cells.shape, bool)
            wr.picture(cells, d["loss_mask"][i].astype(bool), d["cond"][i], d["exposed"][i], zero, zero, pal,
                       scale=4, quarters=d["exposed_q"][i]).save(os.path.join(img_dir, label + ".png"))
            sid = snaps[int(d["source"][i, 0])]
            parts.append(f"<div class='card'><b>{label}</b> <code>{sid[:8]}</code> {T[k]}{' whole' if d['whole'][i] else ''}"
                         f"<br>wealth {W[k]:,.0f} (score {ws[k]:.2f}, W{wb[k] + 1}); walled area {R[k]:,.0f} cells "
                         f"(R{rb[k] + 1}; roofed rooms {RR[k]:,.0f}; {S[k]} wall-like cells)"
                         f"<img src='img_windows/{label}.png'></div>")
        parts.append("</div>")
    parts.append("</body></html>")
    open(os.path.join(OUT, "report_windows.html"), "w", encoding="utf-8").write("\n".join(parts))
    print("medians", {t: round(v) for t, v in med.items()}, "corr", round(corr, 2), "cross\n", cross[::-1])
    print("report:", os.path.abspath(os.path.join(OUT, "report_windows.html")))
    if args.snapshot:
        dest = os.path.join(ROOT, "docs", "history", "quality", args.snapshot)
        os.makedirs(dest, exist_ok=True)
        shutil.copy(os.path.join(OUT, "report_windows.html"), os.path.join(dest, "report.html"))
        shutil.copytree(img_dir, os.path.join(dest, "img_windows"), dirs_exist_ok=True)
        print("snapshot:", os.path.abspath(dest))


if __name__ == "__main__":
    main()
