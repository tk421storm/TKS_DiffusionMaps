"""Rebuild the "before" obstacle layer (natural rock and water as the map was, before the player dug in or bridged)
from a blueprint alone, and score the rebuild against the in-game terrain check of verified blueprints.

Blueprints don't store natural rock. What they keep: any roof (natural rock roof included, and mining leaves the roof),
walls, things, floors, bridges. The rock left standing ("after" rock) is unenclosed roof with nothing on it in a
mountain blob (segment.mountain_labels), plus smoothed rock walls. Where the player dug, the rock is gone but the roof
mostly stays; where they bridged, the bridge floor stays.

Rebuild: after rock (and smoothed walls), closed k times (dilate k, erode k, 8-neighbourhood; beyond the capture edge
the edge row/column carries on), limited by a cap:
  none        everything the closing fills
  roofed      roofed cells, walls, doors, smoothed walls (mined ground keeps its roof)
  roofed_rooms  roofed, plus every roofed enclosed space whose walls mostly touch rock (a room dug into a mountain)
Water: bridge cells, closed the same way, capped to cells with nothing but floor (bridges don't come with walls).

Truth (data/terrain/<name>.txt, rows z ascending, same cells as the blueprint): rock = M/m/r/C/c, water = W/w,
soft = ','. Scored over the rows the blueprint holds (a truncated upload stops early).
Per setting, summed over blueprints: precision, recall and IoU of rock; "dug": truth rock that isn't after rock (what
the rebuild has to find), its recall; "false fill": rebuilt cells that are open ground in truth, per dug cell.

Usage: python -I tools/rock_rebuild.py [--limit N] [--pictures N] [--out docs/history/rock_rebuild/<date>]
"""
import argparse
import html
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rr_snapshot  # noqa: E402
import segment  # noqa: E402

K8 = np.ones((3, 3), bool)
ROCK, WATER, SOFT = set("MmrCc"), set("Ww"), set(",")
# blueprints downloaded in game (RealRuins' own folder) as well as data/raw, as tools/terrain_score.py reads them
GAME_DIR = os.path.join(os.environ.get("USERPROFILE", ""), "AppData", "LocalLow", "Ludeon Studios",
                        "RimWorld by Ludeon Studios", "RealRuins")
_paths = None


def bp_path(name):
    global _paths
    if _paths is None:
        _paths = {}
        for top in ("data/raw", GAME_DIR):
            for r, _, fs in os.walk(top):
                for f in fs:
                    if f.endswith(".bp"):
                        _paths.setdefault(f[:-3], os.path.join(r, f))
    return _paths.get(name)


def parse(name):
    """Grids plus `things` (any item) and `bridge` (bridge terrain), or None."""
    p = bp_path(name)
    if not p:
        return None
    root, trunc = rr_snapshot.load(p)
    g = rr_snapshot.Grids(root, trunc)
    g.things = np.zeros(g.wall.shape, bool)
    g.bridge = np.zeros(g.wall.shape, bool)
    for c in root.iter("cell"):
        x, z = int(c.get("x")), int(c.get("z"))
        if x >= g.width or z >= g.height:
            continue
        if c.find("item") is not None:
            g.things[z, x] = True
        t = c.find("terrain")
        if t is not None and "Bridge" in t.get("def", ""):
            g.bridge[z, x] = True
    return g


FAR = 7    # a constructed roof needs a support within 6 cells: roof farther from every wall and thing is natural


def after_rock(g, rule="new"):
    """Rock left standing. rule "old": segment.mountain_labels as extract.py uses it (drops a blob whose boundary is
    mostly next to walls, which also drops dug-in bases: their tunnels' and rooms' walls line the blob); "new": also
    keeps a blob with roofed cells FAR or more from every wall and thing."""
    open_ = np.pad(~g.barrier, 1, constant_values=True)
    lab, _ = ndimage.label(open_)
    outside = (lab == lab[0, 0])[1:-1, 1:-1]
    mlab, msizes, _ = segment.mountain_labels(g, outside)
    keep = msizes > 0
    if rule == "new":
        far = ndimage.distance_transform_cdt(~(g.barrier | g.things), metric="chessboard") >= FAR
        nfar = np.bincount(mlab[far & (mlab > 0)], minlength=len(msizes))
        size = np.bincount(mlab.ravel(), minlength=len(msizes))
        keep |= (nfar >= 1) & (size >= segment.MIN_MOUNTAIN)
        keep[0] = False
    blob = keep[mlab] & (mlab > 0)
    return (blob & ~g.things & ~g.floor) | g.smooth


def free_buildings(g):
    """Cells (with walls) of buildings segment classifies as free-standing: constructed roofs, not mountain."""
    out = np.zeros(g.wall.shape, bool)
    for b in list(segment.classify(g))[:-1]:
        if b["cls"] in ("free_standing", "unroofed_enclosure"):
            m = b["mask"]
            out |= m | (ndimage.binary_dilation(m, K8) & g.barrier)
    return out


def close(mask, k):
    if k <= 0 or not mask.any():
        return mask.copy()
    p = np.pad(mask, k + 1, mode="edge")
    p = ndimage.binary_dilation(p, K8, iterations=k)
    p = ndimage.binary_erosion(p, K8, iterations=k, border_value=1)
    return p[k + 1:-(k + 1), k + 1:-(k + 1)] | mask


def dug_rooms(g, rock):
    """Roofed enclosed spaces (with their walls) whose wall ring is mostly next to rock."""
    lab, n = ndimage.label(~g.barrier & ~rock)
    if n == 0:
        return np.zeros_like(rock)
    out = np.zeros_like(rock)
    near_rock = ndimage.binary_dilation(rock, K8)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    objs = ndimage.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if i in border or sl is None:
            continue
        sl2 = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in sl)
        m = lab[sl2] == i
        if m.sum() > 2500 or g.roof[sl2][m].mean() < 0.9:
            continue
        ring = ndimage.binary_dilation(m, K8) & ~m
        if (near_rock[sl2][ring]).mean() >= 0.5:
            out[sl2] |= m | (ring & g.barrier[sl2])
    return out


def rebuild(g, rock0, k, cap):
    if cap == "roof":
        # every roof is rock, except free-standing buildings' own roofs; then closed like the others
        base = rock0 | ((g.roof | g.smooth) & ~g.free)
        return base | (close(base, k) & (g.roof | g.wall | g.door | g.smooth) & ~g.free)
    closed = close(rock0, k)
    if cap == "none":
        allow = np.ones_like(rock0)
    else:
        allow = g.roof | g.wall | g.door | g.smooth
    pred = rock0 | (closed & allow)
    if cap.startswith("roofed_rooms"):
        # roofed_roomsN: N passes, each may take rooms next to rooms the last pass took (halls among dug rooms)
        for _ in range(int(cap[12:] or 1)):
            more = dug_rooms(g, pred) & ~pred
            if not more.any():
                break
            pred |= more
    return pred


def truth(name, shape):
    lines = [l for l in open(os.path.join("data/terrain", name + ".txt"), encoding="utf-8").read().split("\n")[1:] if l]
    H, W = shape
    t = np.full(shape, " ", "<U1")
    for z, l in enumerate(lines[:H]):
        row = list(l[:W])
        t[z, :len(row)] = row
    return t, min(len(lines), H)


SETTINGS = ([(0, "none"), (0, "roof")] + [(k, cap) for k in (2, 4, 6, 10) for cap in ("none", "roofed", "roofed_rooms")]
            + [(k, "roof") for k in (2, 4)] + [(k, f"roofed_rooms{n}") for k in (6, 10) for n in (3, 6)])


def blueprint_panel(g):
    """The blueprint as stored: roof (shaded), floors, things, walls, smoothed rock walls, doors, bridges."""
    H, W = g.wall.shape
    a = np.full((H, W, 3), (34, 37, 30), np.uint8)
    a[g.roof] = (64, 60, 74)
    a[g.floor] = (150, 130, 100)
    a[g.floor & g.roof] = (120, 104, 82)
    a[g.things] = (200, 190, 120)
    a[g.bridge] = (60, 160, 170)
    a[g.wall] = (215, 215, 215)
    a[g.smooth] = (150, 145, 140)
    a[g.door] = (230, 140, 40)
    return a


def tile(t, after, pred, water_pred, g, scale=2):
    """Picture: the blueprint (left), the truth (middle) and the rebuild (right). Truth: rock grey, water blue.
    Rebuild: rebuilt-and-true green, rebuilt but open red, missed rock orange, after rock (given) dark grey,
    bridged water cyan."""
    H, W = after.shape
    rock_t = np.isin(t, list(ROCK))
    water_t = np.isin(t, list(WATER | SOFT))
    a = np.full((H, W, 3), (34, 37, 30), np.uint8)
    a[water_t] = (40, 70, 130)
    a[rock_t] = (120, 112, 104)
    b = np.full((H, W, 3), (34, 37, 30), np.uint8)
    b[water_t] = (25, 45, 80)
    b[pred & rock_t] = (90, 170, 90)
    b[pred & ~rock_t & ~water_t] = (200, 60, 50)
    b[pred & water_t] = (150, 120, 60)
    b[rock_t & ~pred] = (230, 150, 40)
    b[after] = (90, 86, 80)
    b[water_pred] = (90, 220, 230)
    gap = np.full((H, 3, 3), 10, np.uint8)
    img = np.concatenate([blueprint_panel(g), gap, a, gap, b], 1)[::-1]
    return Image.fromarray(img.repeat(scale, 0).repeat(scale, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pictures", type=int, default=12)
    ap.add_argument("--out", default="docs/history/rock_rebuild/2026-11-30")
    args = ap.parse_args()
    names = [l.strip() for l in open("data/terrain_verified.txt", encoding="utf-8") if l.strip()]
    if args.limit:
        names = names[:args.limit]
    tot = {s: np.zeros(6, np.int64) for s in SETTINGS}   # tp, fp, fn, dug, dug_found, false_fill
    water = np.zeros(4, np.int64)                         # bridge cells, on truth water/soft, truth water cells, maps
    per_map = []
    kept = []
    after_tot = {"old": np.zeros(3, np.int64), "new": np.zeros(3, np.int64)}   # on rock, off rock, truth rock
    for i, name in enumerate(names):
        g = parse(name)
        if g is None or not os.path.exists(os.path.join("data/terrain", name + ".txt")):
            continue
        t, rows = truth(name, g.wall.shape)
        rows = min(rows, g.usable_height)
        if rows < 8:
            continue
        sl = slice(0, rows)
        t = t[sl]
        g.free = free_buildings(g)
        old = after_rock(g, "old")[sl]
        rock0 = after_rock(g, "new")[sl]
        for a in ("wall", "door", "roof", "floor", "smooth", "raw_rock", "things", "bridge", "free"):
            setattr(g, a, getattr(g, a)[sl])
        rock_t = np.isin(t, list(ROCK))
        water_t = np.isin(t, list(WATER | SOFT))
        dug = rock_t & ~rock0
        for key, a in (("old", old), ("new", rock0)):
            after_tot[key] += [(a & rock_t).sum(), (a & ~rock_t).sum(), rock_t.sum()]
        row = {"name": name, "rock": int(rock_t.sum()), "after_old": int(old.sum()), "after": int(rock0.sum()),
               "dug": int(dug.sum())}
        for s in SETTINGS:
            pred = rebuild(g, rock0, *s)
            tot[s] += [(pred & rock_t).sum(), (pred & ~rock_t).sum(), (~pred & rock_t).sum(), dug.sum(),
                       (pred & dug).sum(), (pred & ~rock0 & ~rock_t & ~water_t).sum()]
            row[f"{s[0]}_{s[1]}"] = [int((pred & dug).sum()), int((pred & ~rock0 & ~rock_t & ~water_t).sum())]
        wpred = close(g.bridge, 4) & (g.bridge | ~(g.wall | g.door | g.things))
        water += [g.bridge.sum(), (g.bridge & water_t).sum(), water_t.sum(), int(g.bridge.any())]
        row["bridge"], row["bridge_on_water"] = int(g.bridge.sum()), int((g.bridge & water_t).sum())
        per_map.append(row)
        kept.append((name, t, g, rock0, wpred))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)

    print(f"\n{len(per_map)} verified blueprints scored; truth rock {sum(r['rock'] for r in per_map)} cells, after "
          f"rock {sum(r['after'] for r in per_map)}, dug {sum(r['dug'] for r in per_map)}")
    after_res = {k: {"rock_found": int(v[0]), "off_rock": int(v[1]), "truth_rock": int(v[2]),
                     "recall": v[0] / max(v[2], 1), "precision": v[0] / max(v[0] + v[1], 1)}
                 for k, v in after_tot.items()}
    for k, v in after_res.items():
        print(f"after rock, {k} mountain rule: recall {v['recall']:.3f} precision {v['precision']:.3f}")
    res = {}
    for s, (tp, fp, fn, dug, found, ff) in tot.items():
        res[f"k{s[0]} {s[1]}"] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                                  "iou": tp / max(tp + fp + fn, 1), "dug_recall": found / max(dug, 1),
                                  "false_fill_per_dug": ff / max(dug, 1)}
    for k, v in res.items():
        print(f"  {k:18}", "  ".join(f"{a} {b:.3f}" for a, b in v.items()))
    print(f"water: {water[3]} maps with bridges, {water[0]} bridge cells, {water[1]} on truth water/soft; "
          f"truth water/soft cells {water[2]}")

    # pick the best setting by IoU, pictures of the maps with most dug cells
    best = max(res, key=lambda k: res[k]["iou"])
    bk, bcap = int(best.split()[0][1:]), best.split()[1]
    os.makedirs(args.out, exist_ok=True)
    # half the maps with the most dug rock, half picked at random among maps with some rock
    by_dug = sorted(kept, key=lambda r: -int((np.isin(r[1], list(ROCK)) & ~r[3]).sum()))
    top = by_dug[:args.pictures // 2]
    rest = [r for r in by_dug[args.pictures // 2:] if np.isin(r[1], list(ROCK)).mean() > 0.05]
    rng = np.random.default_rng(1)
    pics = top + [rest[i] for i in sorted(rng.choice(len(rest), min(len(rest), args.pictures - len(top)),
                                                     replace=False))]
    pic_html = []
    for j, (name, t, g, rock0, wpred) in enumerate(pics):
        pred = rebuild(g, rock0, bk, bcap)
        f = f"map{j:02d}.png"
        tile(t, rock0, pred, wpred, g).save(os.path.join(args.out, f))
        rt = np.isin(t, list(ROCK))
        dug = rt & ~rock0
        cap = (f"{name[:8]}: truth rock {rt.sum():,}, after rock {rock0.sum():,}, dug {dug.sum():,}, rebuilt "
               f"{(pred & dug).sum():,} of it ({(pred & dug).sum() / max(dug.sum(), 1):.0%}), wrongly filled "
               f"{(pred & ~rock0 & ~rt).sum():,}")
        pic_html.append(f"<figure><img src='{f}'><figcaption>{cap}</figcaption></figure>")
    json.dump({"after": after_res, "settings": res, "best": best, "water": water.tolist(), "maps": per_map},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=1)

    rows_html = "".join(f"<tr><td>{html.escape(k)}</td>" + "".join(f"<td>{x:.3f}</td>" for x in v.values()) + "</tr>"
                        for k, v in res.items())
    page = f"""<!doctype html><meta charset="utf-8"><title>Rock rebuild</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:20px;max-width:1500px}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img{{image-rendering:pixelated;max-width:100%}}
figure{{display:block;margin:14px 0}}figcaption{{color:#999;font-size:12px}}
.k{{display:inline-block;width:12px;height:12px;vertical-align:middle;margin:0 4px 0 12px}}</style>
<h1>"Before" rock from blueprints, scored against the in-game terrain</h1>
<p>{len(per_map)} verified blueprints (mountain reproduced, water not contradicting). Truth rock
{sum(r['rock'] for r in per_map):,} cells; rock left standing in the blueprints ("after")
{sum(r['after'] for r in per_map):,}; dug (truth rock that isn't after rock: what the rebuild has to find)
{sum(r['dug'] for r in per_map):,}.</p>
<h2>Rock left standing ("after" rock, what training sees as rock)</h2>
<table><tr><th>mountain rule</th><th>truth rock found</th><th>recall</th><th>precision</th></tr>
{''.join(f"<tr><td>{k}</td><td>{v['rock_found']:,}</td><td>{v['recall']:.3f}</td><td>{v['precision']:.3f}</td></tr>" for k, v in after_res.items())}
</table><p>old = segment.mountain_labels as the extract uses it: a roof blob whose boundary is mostly next to walls is
dropped as a constructed roof leaking out, which also drops dug-in bases (their tunnels and rooms line the blob with
walls). new = also keep a blob with roofed cells {FAR}+ cells from every wall and thing (a constructed roof needs a
support within 6). The rebuild below starts from the new rule.</p>
<h2>Rebuilding the dug rock</h2>
<p>kN = closing N times (dilate N, erode N). Caps: none; roofed = only roofed cells and walls/doors (mining keeps the
roof); roofed_rooms = roofed plus roofed rooms whose walls mostly touch rock; roof = every roofed cell (and walls among
them) except free-standing buildings (segment.classify). dug_recall = share of dug cells
rebuilt; false_fill_per_dug = rebuilt cells that are open ground in truth, per dug cell.</p>
<table><tr><th>setting</th><th>precision</th><th>recall</th><th>IoU</th><th>dug recall</th><th>false fill / dug</th></tr>
{rows_html}</table>
<p>Water: {water[3]} of these maps have bridges ({water[0]:,} bridge cells, {water[1]:,} of them on truth water or
soft ground); truth water/soft cells {water[2]:,}.</p>
<h2>Maps, best setting by IoU ({html.escape(best)})</h2>
<p>The first {args.pictures // 2}: the maps with the most dug rock. The rest: picked at random among maps with at
least 5% rock.</p>
<p>Each map, same scale, north up. <b>Left: the blueprint</b>, all the rebuild sees:
<span class=k style="background:#403c4a"></span>roof
<span class=k style="background:#968264"></span>floor
<span class=k style="background:#c8be78"></span>thing
<span class=k style="background:#d7d7d7"></span>wall
<span class=k style="background:#96918c"></span>smoothed rock wall
<span class=k style="background:#e68c28"></span>door
<span class=k style="background:#3ca0aa"></span>bridge.<br>
<b>Middle: the truth</b> from the in-game terrain check
<span class=k style="background:#787068"></span>rock
<span class=k style="background:#284682"></span>water or soft ground.<br>
<b>Right: the rebuild</b>, scored against the truth:
<span class=k style="background:#5a5650"></span>after rock (given)
<span class=k style="background:#5aaa5a"></span>rebuilt, right
<span class=k style="background:#c83c32"></span>rebuilt, open in truth
<span class=k style="background:#e69628"></span>rock missed
<span class=k style="background:#5adce6"></span>bridged water</p>
{''.join(pic_html)}"""
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"best {best}; report in {args.out}/index.html")


if __name__ == "__main__":
    main()
