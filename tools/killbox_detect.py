"""Killbox detection (docs/PLAN_v6.md, defense spread): find the killbox regions of each base, so the defense model can
learn them as "concentrated" and keep the rest of the base's defense as it is.

A killbox: players leave one way in (an open door or a gap) so raiders path through it, and pack turrets and traps
around it. Per snapshot that passes the set's filter (configs/v4.json), regions rather than whole bases, so a large base
that defends all round can still have its killbox marked:

  base       walls, doors, room cells (as tools/furniture_survey.py); hull = base closed by CLOSE cells, holes filled
  outside    open ground connected to the snapshot's edge without crossing a wall or door
  defense    weight per cell: turret 3, trap 2, cover 1 (embrasures are walls, not counted)
  ring       cells within RING of the hull's edge, inside or out: where defense goes; ring mean = all defense weight
             per ring cell (what an even spread would give)
  regions    repeatedly the densest pack of turrets + traps (most within DENSE_R cells), then that pack's R + 4 cells
             are taken out and the next is searched, up to MAX_REGIONS, while a pack holds at least MIN_CANDIDATE
  per region dense    turrets + traps within DENSE_R of its centre
             peak     defense weight within R; ratio = peak per cell / ring mean (how much denser than an even spread)
             entrance distance to the nearest way in on the hull's edge: a door with outside ground next to it, or
                      open outside ground crossing the edge (a gap)
             inside   share of its turrets + traps inside the hull; walled = share of its R cells that are wall
  killbox    dense >= MIN_DENSE, ratio >= MIN_RATIO, an entrance within ENTRANCE cells, inside >= MIN_INSIDE,
             walled >= MIN_WALLED. The region marked "concentrated" for training is the centre's R + 4 cells.

Notes from checking the pictures (2026-11-24): the user's labels on 48 random detections (20 killboxes; the rest trap
fields or turret clusters in front of an entrance, i.e. ordinary concentrated defense) split on where the defense
sits: median 100% inside the hull for killboxes against 3%, walls 19% of the region against 8%. Hence inside and
walled (on those cards: 17 of 20 kept, 4 of 28 let through). Labels and features: docs/history/killbox/2026-11-24_v4_regions/.
Earlier, a test on few ways in (or a walled-in hull) rejected clear killboxes,
since most bases aren't fully walled; whole-base tests (share of all defense, the rest of the edge bare) missed
killboxes in large bases that also defend elsewhere. Both are gone.

Usage: python -I tools/killbox_detect.py [config] [--limit N] [--workers N] [--seed N]
Output: data/killbox/regions.csv (every candidate region), cards.csv (report card -> region),
data/killbox/report.html with its
images in data/killbox/img/: detected killboxes (the strongest and a random sample), near misses (which test failed),
and well defended bases without a killbox, for checking the labels by eye. --snapshot NAME also copies them to
docs/history/killbox/NAME/ (in git: derived pictures and tables are fine, raw blueprints are not).
"""
import argparse
import csv
import html
import json
import multiprocessing
import os
import random
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import categories  # noqa: E402
import rooms  # noqa: E402
import windows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "killbox")
CLOSE, R, ENTRANCE, RING = 4, 10, 12, 12
DENSE_R, MIN_DENSE, MIN_CANDIDATE, MAX_REGIONS = 6, 8, 5, 6
MIN_RATIO = 3.0
MIN_INSIDE, MIN_WALLED = 0.4, 0.10   # turrets + traps inside the hull; wall share of the region (a walled corridor or room)
WEIGHT = {"turret": 3, "trap": 2, "cover": 1}
FIELDS = ["sid", "region", "base_cells", "defense", "dense", "peak", "ratio", "entrance", "inside", "walled", "cz", "cx",
          "killbox", "fails"]
_c = None


def _init(cfg, vocab):
    global _c
    cats = categories.Categories(cfg, vocab)
    _c = (cfg, cats, rooms.RoomTyper(cfg, vocab, cats))


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.float32)


def analyse(path, keep_grids=False):
    """(candidate regions, base summary, grids or None); None for bases too small or without defense."""
    cfg, cats, rt = _c
    e = np.load(path)
    cat = cats.grid(e)
    ids = cats.ids
    rock = windows.rock_mask(e, cat, ids[cfg["categories"][0]["name"]])
    walls = (e["edifice_flag"] & 3) > 0
    doors = (e["edifice_flag"] & 2) > 0
    L = {}
    rt.assign(e, cat, walls | rock, e["valid"], L)
    rooms_ = L["room_type"][L["lab"]] > 0
    base = walls | rooms_
    if base.sum() < 150:
        return None
    w = np.zeros(cat.shape, np.float32)
    hard = np.zeros(cat.shape, bool)
    for name, wt in WEIGHT.items():
        m = cat == ids[name]
        w[m] = wt
        if name != "cover":
            hard |= m
    total = float(w.sum())
    if hard.sum() < MIN_CANDIDATE:
        return None
    sid = os.path.basename(path)[:-4]
    valid = e["valid"].astype(bool)
    hull = ndimage.binary_fill_holes(ndimage.binary_closing(base, iterations=CLOSE, border_value=0) | base)
    open_ = valid & ~walls & ~rock
    lab, _ = ndimage.label(open_)
    edge = ~ndimage.binary_erosion(valid, border_value=0)
    out_labels = np.unique(lab[edge & open_])
    outside = np.isin(lab, out_labels[out_labels > 0])
    outer_door = doors & ndimage.binary_dilation(outside, structure=ndimage.generate_binary_structure(2, 1))
    hull_edge = hull & ~ndimage.binary_erosion(hull)
    edge_band = ndimage.binary_dilation(hull_edge, iterations=1) & hull
    ent_cells = (outer_door | (outside & hull)) & edge_band
    ring = valid & ndimage.binary_dilation(hull_edge, iterations=RING)
    ring_mean = total / max(ring.sum(), 1)
    zz, xx = np.ogrid[:cat.shape[0], :cat.shape[1]]
    area = float(disk(R).sum())
    hard_left, w_left = hard.copy(), w.copy()
    regions = []
    for k in range(MAX_REGIONS):
        hd = ndimage.convolve(hard_left.astype(np.float32), disk(DENSE_R), mode="constant")
        cz, cx = np.unravel_index(int(np.argmax(hd)), hd.shape)
        dense = int(hd[cz, cx])
        if dense < MIN_CANDIDATE:
            break
        d2 = (zz - cz) ** 2 + (xx - cx) ** 2
        peak = float(w_left[d2 <= R * R].sum())
        ratio = peak / area / ring_mean if ring_mean > 0 else 0.0
        ent = ent_cells & (d2 <= ENTRANCE * ENTRANCE)
        entrance = float(np.sqrt(d2[ent].min())) if ent.any() else float("nan")
        reg = d2 <= R * R
        inside = float((hull & hard & reg).sum() / max((hard & reg).sum(), 1))
        walled = float((walls & reg).sum() / reg.sum())
        fails = [f for f, bad in (("dense", dense < MIN_DENSE), ("ratio", ratio < MIN_RATIO), ("entrance", not ent.any()),
                                  ("inside", inside < MIN_INSIDE), ("walled", walled < MIN_WALLED)) if bad]
        regions.append(dict(sid=sid, region=k, base_cells=int(base.sum()), defense=round(total, 1), dense=dense,
                            peak=round(peak, 1), ratio=round(ratio, 2), entrance=round(entrance, 1), inside=round(inside, 2),
                            walled=round(walled, 3), cz=int(cz), cx=int(cx),
                            killbox=int(not fails), fails="+".join(fails)))
        taken = d2 <= (R + 4) ** 2
        hard_left &= ~taken
        w_left[taken] = 0
    # the weight hotspot, for pictures of bases without a killbox
    dens = ndimage.convolve(w, disk(R), mode="constant")
    hz, hx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    summary = dict(sid=sid, defense=total, hz=int(hz), hx=int(hx), killboxes=sum(r["killbox"] for r in regions))
    grids = None
    if keep_grids:
        grids = dict(cat=cat, walls=walls, doors=doors, rooms=rooms_, rock=rock, hull=hull, gap=outside & hull & ~base,
                     outer_door=outer_door, valid=valid)
    return regions, summary, grids


# ---------------------------------------------------------------- report

def picture(g, cats, cz, cx, crop, scale, circles):
    """RGB image of the snapshot (north up), cropped around (cz, cx) or whole; circles: [(z, x, r, colour)]."""
    from PIL import Image, ImageDraw
    ids = cats.ids
    H, W = g["cat"].shape
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (18, 20, 24)
    img[g["valid"]] = (34, 38, 34)
    img[g["hull"] & g["valid"]] = (48, 50, 56)
    img[g["rooms"]] = (92, 92, 100)
    img[g["rock"]] = (70, 60, 52)
    img[g["gap"]] = (70, 40, 90)
    img[g["walls"]] = (200, 200, 205)
    img[g["doors"]] = (150, 100, 60)
    img[g["outer_door"]] = (255, 60, 255)
    for name, col in (("turret", (230, 40, 40)), ("trap", (255, 140, 0)), ("cover", (240, 220, 60)),
                      ("embrasure", (60, 220, 230))):
        img[g["cat"] == ids[name]] = col
    oz = ox = 0
    if crop:
        oz, ox = cz - crop, cx - crop
        pad = np.zeros((2 * crop + 1, 2 * crop + 1, 3), np.uint8)
        pad[:] = (10, 10, 12)
        sz0, sx0, sz1, sx1 = max(oz, 0), max(ox, 0), min(cz + crop + 1, H), min(cx + crop + 1, W)
        if sz1 > sz0 and sx1 > sx0:
            pad[sz0 - oz:sz1 - oz, sx0 - ox:sx1 - ox] = img[sz0:sz1, sx0:sx1]
        img = pad
    h = img.shape[0]
    im = Image.fromarray(img[::-1].repeat(scale, 0).repeat(scale, 1))
    d = ImageDraw.Draw(im)
    for z, x, r, col in circles:
        py, px = (h - 1 - (z - oz)) * scale + scale / 2, (x - ox) * scale + scale / 2
        d.ellipse([px - r * scale, py - r * scale, px + r * scale, py + r * scale], outline=col, width=2)
    return im


def _grids(args):
    path, = args
    res = analyse(path, True)
    return res[2] if res else None


def report(regions, bases, cfg, vocab, n_top=12, n_sample=48, n_near=36, n_none=12, seed=7):
    _init(cfg, vocab)
    cats = _c[1]
    rng = random.Random(seed)
    kb = [r for r in regions if r["killbox"]]
    top = sorted(kb, key=lambda r: -r["dense"] * r["ratio"])[:n_top]
    rest = [r for r in kb if r not in top]
    sample = rng.sample(rest, min(n_sample, len(rest)))
    near = [r for r in regions if not r["killbox"] and "+" not in r["fails"]]
    near = rng.sample(near, min(n_near, len(near)))
    none_ = [b for b in bases if b["killboxes"] == 0 and b["defense"] >= 80]
    none_ = rng.sample(none_, min(n_none, len(none_)))
    by_sid = {}
    for r in regions:
        by_sid.setdefault(r["sid"], []).append(r)
    n_kb_bases = len({r["sid"] for r in kb})
    sections = [("A", f"Detected killboxes: the {len(top)} strongest (packed turrets+traps x ratio)", top),
                ("B", f"Detected killboxes: random sample of {len(sample)} of {len(rest)}", sample),
                ("C", "Near misses: regions that failed exactly one test (named on the card)", near),
                ("D", "Well defended bases (weight 80+) with no killbox region, at their strongest spot", none_)]
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    legend = [("wall", (200, 200, 205)), ("door", (150, 100, 60)), ("outer door", (255, 60, 255)),
              ("turret", (230, 40, 40)), ("trap", (255, 140, 0)), ("cover", (240, 220, 60)),
              ("embrasure", (60, 220, 230)), ("room", (92, 92, 100)), ("inside hull", (48, 50, 56)),
              ("outside ground in hull", (70, 40, 90)), ("rock", (70, 60, 52))]
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Killbox check</title><style>
body{{background:#121417;color:#ddd;font:14px system-ui,sans-serif;margin:16px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}} .grid{{display:flex;flex-wrap:wrap;gap:12px}}
.card{{background:#1c1f24;padding:8px;border-radius:6px;max-width:100%}} .card img{{display:block;max-width:100%}}
.imgs{{display:flex;gap:6px;align-items:flex-start;flex-wrap:wrap}} code{{color:#9cf}} .k{{color:#8f8}} .f{{color:#f98}}
.legend span{{display:inline-block;margin-right:14px}} .sw{{display:inline-block;width:12px;height:12px;vertical-align:middle;margin-right:4px}}
</style></head><body><h1>Killbox check</h1>
<p>{len(bases)} bases with at least {MIN_CANDIDATE} turrets and traps (snapshots passing the v4 filter);
<b>{len(kb)}</b> killbox regions in <b>{n_kb_bases}</b> bases ({n_kb_bases / max(len(bases), 1):.1%}).
A region is a killbox when it packs at least {MIN_DENSE} turrets and traps within {DENSE_R} cells, its defense within
{R} cells is at least {MIN_RATIO:g} times as dense as an even spread over the base's defensive ring (cells within
{RING} of the base's outline), a way in (outer door or open gap in the outline) is within {ENTRANCE} cells, at least
{MIN_INSIDE:.0%} of its turrets and traps are inside the base's outline, and at least {MIN_WALLED:.0%} of its cells are
wall (a walled corridor or room, not a trap field or turret cluster in front of the base).</p>
<p>Each card: left the region ({2 * 36 + 1} cells around it), right the whole base. North up. Green circle: the region
that would be marked "concentrated" ({R + 4} cells); other killbox regions of the same base in dark green, rejected
candidates in grey. Tell me a card's label (like B17) if it looks wrong.</p>
<p class="legend">""" + "".join(f'<span><i class="sw" style="background:rgb{c}"></i>{n}</span>' for n, c in legend)
             + "</p>"]
    cards = []
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2), _init, (cfg, vocab)) as pool:
        for key, title, rs in sections:
            parts.append(f"<h2>{key}. {html.escape(title)}</h2><div class='grid'>")
            gs = pool.map(_grids, [(os.path.join(HERE, "..", "data", "extract", r["sid"] + ".npz"),) for r in rs])
            for i, (r, g) in enumerate(zip(rs, gs), 1):
                label = f"{key}{i}"
                if key == "D":
                    cz, cx, circles = r["hz"], r["hx"], []
                    text = f"all defense {r['defense']:.0f}, no killbox region"
                    cards.append(dict(label=label, sid=r["sid"], region="", killbox=0))
                else:
                    cz, cx = r["cz"], r["cx"]
                    circles = [(o["cz"], o["cx"], R + 4, (60, 230, 90) if o is r else (30, 120, 50) if o["killbox"]
                                else (110, 110, 110)) for o in by_sid[r["sid"]]]
                    verdict = "<span class='k'>killbox</span>" if r["killbox"] else f"<span class='f'>failed: {r['fails']}</span>"
                    text = (f"{verdict}<br>{r['dense']} turrets+traps packed, {r['ratio']:.1f}x an even spread, way in "
                            f"{r['entrance']} cells, {r['inside']:.0%} inside the outline, walls {r['walled']:.0%}; "
                            f"base defense {r['defense']:.0f}")
                    cards.append(dict(label=label, sid=r["sid"], region=r["region"], killbox=r["killbox"]))
                picture(g, cats, cz, cx, 36, 5, circles).save(os.path.join(OUT, "img", f"{label}_hot.png"))
                big = max(g["cat"].shape)
                picture(g, cats, cz, cx, None, 2 if big <= 180 else 1, circles).save(
                    os.path.join(OUT, "img", f"{label}_base.png"))
                parts.append(f"<div class='card'><b>{label}</b> <code>{r['sid'][:8]}</code> {text}"
                             f"<div class='imgs'><img src='img/{label}_hot.png'><img src='img/{label}_base.png'></div></div>")
            parts.append("</div>")
    parts.append("</body></html>")
    open(os.path.join(OUT, "report.html"), "w", encoding="utf-8").write("\n".join(parts))
    # card label -> region, so labels given by eye map back to regions
    with open(os.path.join(OUT, "cards.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, ["label", "sid", "region", "killbox"])
        wr.writeheader()
        wr.writerows(cards)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=os.path.join(HERE, "..", "configs", "v4.json"))
    ap.add_argument("--extract", default=os.path.join(HERE, "..", "data", "extract"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7, help="which random cards the report shows")
    ap.add_argument("--snapshot", default="", help="also copy the report to docs/history/killbox/<name>/")
    args = ap.parse_args()
    cfg = dict(windows.DEFAULTS)
    cfg.update(json.load(open(args.config, encoding="utf-8")))
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)
    index = json.load(open(os.path.join(args.extract, "index.json"), encoding="utf-8"))
    sids = sorted(s for s, m in index.items() if "error" not in m)
    sids, dropped = windows.snapshot_filter(sids, cfg["snapshot_filter"])
    if args.limit:
        sids = sids[:args.limit]
    print(f"{len(sids)} snapshots", flush=True)
    paths = [os.path.join(args.extract, s + ".npz") for s in sids]
    regions, bases = [], []
    with multiprocessing.Pool(args.workers, _init, (cfg, vocab)) as pool:
        for res in pool.imap_unordered(analyse, paths, chunksize=8):
            if res:
                regions += res[0]
                bases.append(res[1])
    regions.sort(key=lambda r: (r["sid"], r["region"]))
    with open(os.path.join(OUT, "regions.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(regions)
    kb = [r for r in regions if r["killbox"]]
    n_kb = len({r["sid"] for r in kb})
    print(f"{len(bases)} bases with at least {MIN_CANDIDATE} turrets and traps; {len(regions)} candidate regions; "
          f"{len(kb)} killbox regions in {n_kb} bases ({n_kb / max(len(bases), 1):.1%})")
    fails = {}
    for r in regions:
        if not r["killbox"]:
            fails[r["fails"]] = fails.get(r["fails"], 0) + 1
    print("rejected candidates by failed tests:", dict(sorted(fails.items(), key=lambda kv: -kv[1])))
    report(regions, bases, cfg, vocab, seed=args.seed)
    print("report:", os.path.abspath(os.path.join(OUT, "report.html")))
    if args.snapshot:
        import shutil
        dest = os.path.join(HERE, "..", "docs", "history", "killbox", args.snapshot)
        os.makedirs(dest, exist_ok=True)
        for name in ("report.html", "regions.csv", "cards.csv"):
            shutil.copy(os.path.join(OUT, name), dest)
        shutil.copytree(os.path.join(OUT, "img"), os.path.join(dest, "img"), dirs_exist_ok=True)
        print("snapshot:", os.path.abspath(dest))
    print("done")


if __name__ == "__main__":
    main()
