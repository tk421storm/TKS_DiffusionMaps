"""Gravship detection: find ships in the snapshots so training can leave them out (docs/PLAN_v6.md).

A gravship (Odyssey) stands on substructure terrain, walled with gravship hull, flown from a grav engine, pilot console
and thrusters. Players land it on temporary maps (often next to RealRuins ruins) or at their base, and its layout is a
ship's, not a base's. Save Our Ship 2 ships (ship hull tiles and beams) are found the same way and kept apart.

Per snapshot (all extracts; `filter` says whether it passes the set's snapshot_filter, configs/v4.json):
  ship cells   gravship: substructure-type terrain and gravship hull, thruster and armour edifices;
               sos2: ship hull tiles (things) and ship beams, corners and airlocks (edifices).
               Closed by 2 cells (hull doors) and holes filled: players floor over the substructure, and a snapshot
               keeps only the top terrain, so the ship's rooms are what the hull encloses. Then grown over the
               structure joined to it (a gravship is continuous, but players floor over and wall it with ordinary
               walls): a free-standing structure (at most MAX_EXTRA outside the seed's convex outline) is all ship;
               one joined to a base adds the built cells in that outline and rooms touching only the ship.
               Components of at least MIN_SHIP cells are ships.
  core         a ship component holding a grav engine, pilot console, thruster or grav field extender (gravship), or a
               ship bridge / engine / reactor (sos2). Without one: a substructure pad or a wreck.
  outside      base cells (walls, doors, room cells) more than PAD cells from any ship; rooms_outside = room cells there
  class        none; ship_only (outside < MIN_BASE); docked (base within DOCKED cells of the ship); near (within NEAR);
               apart (further)
  site         ship_only; base = a permanent base outside the ship (at least MIN_ROOMS room cells, MIN_ROOFED of them
               roofed); ruins = only wall fragments and unroofed buildings outside (a temporary map: RealRuins scatters
               ruins there)

Usage: python -I tools/gravship_detect.py [config] [--workers N] [--seed N] [--snapshot NAME]
Output: data/gravship/ships.csv (one row per snapshot with a ship), masks.npz (ship cells per snapshot, for
windows.py), cards.csv, report.html and img/; --snapshot NAME
also copies the report to docs/history/gravship/NAME/.
"""
import argparse
import collections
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
from skimage.morphology import convex_hull_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import categories  # noqa: E402
import rooms  # noqa: E402
import windows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "gravship")
MIN_SHIP, PAD, MIN_BASE, DOCKED, NEAR = 40, 2, 150, 3, 20
MIN_ROOMS, MIN_ROOFED = 150, 0.6
MAX_EXTRA = 1.0   # a structure joined to the ship is all ship if what lies outside the ship's outline is at most this
                  # share of the ship (a free-standing ship); otherwise only the outline and leaf rooms are added     # a permanent base outside the ship: enclosed rooms, mostly roofed

GRAV_TERRAIN = re.compile(r"(?i)substructure|GravshipSub|Subscaffold")
NOT_GRAV_TERRAIN = re.compile(r"(?i)^NotSubstructure$")
GRAV_EDIFICE = re.compile(r"(?i)GravshipHull|GravshipArmor|GravshipEmbrasure|Thruster")
GRAV_CORE = re.compile(r"(?i)^GravEngine|PilotConsole|Thruster|GravFieldExtender|GravjumperEngine")
SOS_THING = re.compile(r"^ShipHullTile")
SOS_EDIFICE = re.compile(r"^Ship_Beam|^Ship_Corner|^ShipAirlock|^ShipInside_")
SOS_CORE = re.compile(r"^ShipPilotSeat|^ShipBridge|^Ship_Engine|^ShipReactor|^Ship_Reactor|^ShipComputerCore")
FIELDS = ["sid", "filter", "kind", "cls", "site", "ship_cells", "ships", "core", "outside", "rooms_outside",
          "roofed_outside", "distance", "core_defs"]
_c = None


def _init(cfg, vocab, passing):
    global _c
    cats = categories.Categories(cfg, vocab)

    def lut(names, rx, not_rx=None):
        return np.array([bool(n and rx.search(n) and not (not_rx and not_rx.search(n))) for n in names], bool)
    tn, en, thn = vocab["terrain"]["names"], vocab["edifice"]["names"], vocab["thing"]["names"]
    luts = dict(g_ter=lut(tn, GRAV_TERRAIN, NOT_GRAV_TERRAIN), g_edi=lut(en, GRAV_EDIFICE), g_core=lut(thn, GRAV_CORE),
                g_core_e=lut(en, GRAV_CORE), s_thing=lut(thn, SOS_THING), s_edi=lut(en, SOS_EDIFICE),
                s_core=lut(thn, SOS_CORE), s_core_e=lut(en, SOS_CORE))
    _c = (cfg, cats, rooms.RoomTyper(cfg, vocab, cats), luts, thn, en, passing)


def ship_masks(e, luts):
    """{kind: (ship cells, core cells, core def ids)}"""
    H, W = e["valid"].shape
    t = e["things"]
    inb = (t["z"] >= 0) & (t["z"] < H) & (t["x"] >= 0) & (t["x"] < W)
    t = t[inb]
    out = {}
    for kind, cells_t, cells_e, core_t, core_e in (
            ("gravship", None, "g_edi", "g_core", "g_core_e"), ("sos2", "s_thing", "s_edi", "s_core", "s_core_e")):
        m = luts[cells_e][e["edifice_id"]]
        if kind == "gravship":
            m = m | luts["g_ter"][e["terrain_id"]]
        else:
            sel = luts[cells_t][t["def"]]
            m[t["z"][sel], t["x"][sel]] = True
        core = luts[core_e][e["edifice_id"]].copy()
        sel = luts[core_t][t["def"]]
        core[t["z"][sel], t["x"][sel]] = True
        out[kind] = (m, core, set(t["def"][sel].tolist()))
    return out


EIGHT = np.ones((3, 3), bool)


def grow(seed, built, room_lab, room_ok):
    """Extend ship cells over the structure joined to them. A gravship is one continuous piece, but players floor over
    its substructure (a snapshot keeps only the top terrain) and wall it with ordinary walls, so the seed (exposed
    substructure, gravship hull) often covers only part of it."""
    ship = seed.copy()
    lab, n = ndimage.label(ndimage.binary_closing(built | seed, EIGHT) | built | seed, EIGHT)
    for i in np.unique(lab[seed]):
        if i == 0:
            continue
        comp = lab == i
        s = seed & comp
        # the outline: built cells inside the convex hull of the seed
        outline = ndimage.binary_fill_holes((convex_hull_image(s) & comp) | s)
        extra = comp & ~outline
        if extra.sum() <= MAX_EXTRA * outline.sum():
            ship |= ndimage.binary_fill_holes(comp)        # free-standing: the whole structure is the ship
            continue
        ship |= outline
        # joined to a base: add rooms that touch the ship and no other room (wings, domes, bays)
        near = ndimage.binary_dilation(outline, EIGHT, iterations=2)
        others = room_ok & ~outline
        for r in np.unique(room_lab[near & others]):
            if r == 0:
                continue
            R = room_lab == r
            ring = ndimage.binary_dilation(R, EIGHT, iterations=3) & ~R
            if not (ring & others).any():
                ship |= ndimage.binary_dilation(R, EIGHT) & comp
    return ndimage.binary_fill_holes(ship)


def analyse(path, keep_grids=False):
    cfg, cats, rt, luts, thn, en, passing = _c
    e = np.load(path)
    sid = os.path.basename(path)[:-4]
    masks = ship_masks(e, luts)
    if all(m.sum() < MIN_SHIP for m, _, _ in masks.values()):
        return None
    cat = cats.grid(e)
    ids = cats.ids
    rock = windows.rock_mask(e, cat, ids[cfg["categories"][0]["name"]])
    walls = (e["edifice_flag"] & 3) > 0
    L = {}
    rt.assign(e, cat, walls | rock, e["valid"], L)
    rooms_ = L["room_type"][L["lab"]] > 0
    valid = e["valid"].astype(bool)
    built = (walls | rooms_ | (e["edifice_id"] > 0) | (e["roof"] > 0)) & ~rock & valid
    room_lab = np.where(rooms_, L["lab"], 0)
    found = []
    for kind, (m, core, core_ids) in masks.items():
        if m.sum() < MIN_SHIP:
            continue
        # players floor over the substructure (a snapshot keeps only the top terrain), so the ship's rooms show as
        # ordinary floor: everything the hull encloses is ship (closed by 2 to bridge hull doors), then grown
        closed = grow(ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=2) | m), built, room_lab, rooms_)
        lab, n = ndimage.label(closed)
        sizes = np.bincount(lab.ravel())
        keep = [i for i in range(1, n + 1) if sizes[i] >= MIN_SHIP]
        if not keep:
            continue
        ship = np.isin(lab, keep)
        has_core = [i for i in keep if core[lab == i].any()]
        found.append((kind, ship, len(keep), len(has_core), core_ids))
    if not found:
        return None
    base = walls | rooms_
    all_ship = np.zeros(base.shape, bool)
    for f in found:
        all_ship |= f[1]
    dist = ndimage.distance_transform_edt(~all_ship)
    outside = base & (dist > PAD)
    n_out = int(outside.sum())
    d = float(dist[outside].min()) if n_out else float("nan")
    cls = ("ship_only" if n_out < MIN_BASE else "docked" if d <= DOCKED + PAD else "near" if d <= NEAR else "apart")
    kind = "+".join(f[0] for f in found)
    out_rooms = rooms_ & outside
    roofed = float((out_rooms & e["roof"].astype(bool)).sum() / out_rooms.sum()) if out_rooms.any() else 0.0
    site = ("ship_only" if cls == "ship_only" else
            "base" if out_rooms.sum() >= MIN_ROOMS and roofed >= MIN_ROOFED else "ruins")
    core_names = sorted({thn[i] for f in found for i in f[4] if i < len(thn)})
    row = dict(sid=sid, filter=int(sid in passing), kind=kind, cls=cls, site=site, ship_cells=int(all_ship.sum()),
               ships=sum(f[2] for f in found), core=sum(f[3] for f in found), outside=n_out,
               rooms_outside=int(out_rooms.sum()), roofed_outside=round(roofed, 2), distance=round(d, 1), core_defs=" ".join(core_names[:6]))
    row["_ship"] = all_ship
    if keep_grids:
        row["_g"] = dict(cat=cat, walls=walls, doors=(e["edifice_flag"] & 2) > 0, rooms=rooms_, rock=rock,
                         valid=e["valid"].astype(bool), ship=all_ship, roof=e["roof"].astype(bool))
    return row


def picture(g, cats, max_px=420):
    from PIL import Image
    ids = cats.ids
    H, W = g["cat"].shape
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (18, 20, 24)
    img[g["valid"]] = (34, 38, 34)
    img[g["rooms"]] = (92, 92, 100)
    img[g["rock"]] = (70, 60, 52)
    img[g["walls"]] = (200, 200, 205)
    img[g["doors"]] = (150, 100, 60)
    for name, col in (("turret", (230, 40, 40)), ("trap", (255, 140, 0)), ("cover", (240, 220, 60))):
        img[g["cat"] == ids[name]] = col
    # ship cells tinted teal; its walls bright teal
    s = g["ship"]
    img[s] = (img[s] * 0.35 + np.array([20, 150, 150]) * 0.65).astype(np.uint8)
    img[s & g["walls"]] = (90, 240, 230)
    scale = max(1, min(4, max_px // max(H, W)))
    return Image.fromarray(img[::-1].repeat(scale, 0).repeat(scale, 1))


def _grids(path):
    r = analyse(path, True)
    return r["_g"] if r else None


def report(rows, cfg, vocab, passing, seed):
    _init(cfg, vocab, passing)
    cats = _c[1]
    rng = random.Random(seed)
    grav = [r for r in rows if r["kind"] == "gravship"]
    sos = [r for r in rows if "sos2" in r["kind"]]

    def pick(rs, n):
        return rng.sample(rs, min(n, len(rs)))
    sections = [
        ("A", "Gravship only: no base outside the ship", pick([r for r in grav if r["cls"] == "ship_only" and r["core"]], 24)),
        ("B", "Gravship landed at a permanent base (rooms outside the ship, mostly roofed)",
         pick([r for r in grav if r["site"] == "base" and r["core"]], 30)),
        ("C", "Gravship with only ruins outside (wall fragments, unroofed: a temporary map?)",
         pick([r for r in grav if r["site"] == "ruins" and r["core"]], 30)),
        ("E", "Substructure without engine, console or thrusters (pad, wreck, or a floor?)",
         pick([r for r in grav if not r["core"]], 18)),
        ("F", "Save Our Ship 2 ships", pick(sos, 12)),
    ]
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    for f in os.listdir(os.path.join(OUT, "img")):
        os.remove(os.path.join(OUT, "img", f))
    n_all = len(rows)
    counts = collections.Counter((r["kind"], r["site"], bool(r["core"])) for r in rows)
    fcounts = collections.Counter((r["kind"], r["site"], bool(r["core"])) for r in rows if r["filter"])
    table = "".join(f"<tr><td>{k[0]}</td><td>{k[1]}</td><td>{'yes' if k[2] else 'no'}</td><td>{n}</td><td>{fcounts[k]}</td></tr>"
                    for k, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Gravship check</title><style>
body{{background:#121417;color:#ddd;font:14px system-ui,sans-serif;margin:16px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}} .grid{{display:flex;flex-wrap:wrap;gap:12px}}
.card{{background:#1c1f24;padding:8px;border-radius:6px;max-width:100%}} .card img{{display:block;max-width:100%}}
code{{color:#9cf}} table{{border-collapse:collapse}} td,th{{border:1px solid #333;padding:2px 8px;text-align:right}}
.legend span{{display:inline-block;margin-right:14px}} .sw{{display:inline-block;width:12px;height:12px;vertical-align:middle;margin-right:4px}}
</style></head><body><h1>Gravship check</h1>
<p>{n_all} snapshots with a ship of at least {MIN_SHIP} cells, of {len(_c[6]) and 'all'} extracts
({sum(r['filter'] for r in rows)} of them pass the v4 snapshot filter). Site: ship only (no base outside), base (at least {MIN_ROOMS} room cells outside
the ship, at least {MIN_ROOFED:.0%} roofed), ruins (the rest: wall fragments, unroofed buildings). Ship cells: substructure terrain and gravship
hull / thrusters (gravship), ship hull tiles and beams (Save Our Ship 2). Core: grav engine, pilot console, thruster or
grav field extender on the ship. Outside base: walls and rooms more than {PAD} cells from the ship.</p>
<table><tr><th>kind</th><th>site</th><th>core</th><th>snapshots</th><th>pass filter</th></tr>{table}</table>
<p>Each card: the whole snapshot, north up. Ship cells tinted teal, ship walls bright teal. Tell me a card's label
(like D7) if it looks wrong.</p><p class="legend">""" + "".join(
        f'<span><i class="sw" style="background:rgb{c}"></i>{n}</span>' for n, c in [
            ("ship", (20, 150, 150)), ("ship wall", (90, 240, 230)), ("wall", (200, 200, 205)), ("door", (150, 100, 60)),
            ("room", (92, 92, 100)), ("rock", (70, 60, 52)), ("turret", (230, 40, 40)), ("trap", (255, 140, 0)),
            ("cover", (240, 220, 60))]) + "</p>"]
    cards = []
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2), _init, (cfg, vocab, passing)) as pool:
        for key, title, rs in sections:
            parts.append(f"<h2>{key}. {html.escape(title)} ({len(rs)} shown)</h2><div class='grid'>")
            gs = pool.map(_grids, [os.path.join(HERE, "..", "data", "extract", r["sid"] + ".npz") for r in rs])
            for i, (r, g) in enumerate(zip(rs, gs), 1):
                label = f"{key}{i}"
                picture(g, cats).save(os.path.join(OUT, "img", f"{label}.png"))
                cards.append(dict(label=label, sid=r["sid"], kind=r["kind"], cls=r["cls"], site=r["site"]))
                parts.append(f"<div class='card'><b>{label}</b> <code>{r['sid'][:8]}</code> {r['kind']}, {r['site']}, "
                             f"{r['cls']}<br>"
                             f"ship {r['ship_cells']} cells ({r['ships']} ship{'s' if r['ships'] != 1 else ''}, "
                             f"{r['core']} with core), base outside {r['outside']} cells ({r['rooms_outside']} in rooms, "
                             f"{float(r['roofed_outside']):.0%} roofed), "
                             f"gap {r['distance']}<br><small>{html.escape(r['core_defs'])}</small>"
                             f"<img src='img/{label}.png'></div>")
            parts.append("</div>")
    parts.append("</body></html>")
    open(os.path.join(OUT, "report.html"), "w", encoding="utf-8").write("\n".join(parts))
    with open(os.path.join(OUT, "cards.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, ["label", "sid", "kind", "cls", "site"])
        wr.writeheader()
        wr.writerows(cards)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=os.path.join(HERE, "..", "configs", "v4.json"))
    ap.add_argument("--extract", default=os.path.join(HERE, "..", "data", "extract"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--snapshot", default="")
    args = ap.parse_args()
    cfg = dict(windows.DEFAULTS)
    cfg.update(json.load(open(args.config, encoding="utf-8")))
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    index = json.load(open(os.path.join(args.extract, "index.json"), encoding="utf-8"))
    sids = sorted(s for s, m in index.items() if "error" not in m)
    passing, _ = windows.snapshot_filter(sids, cfg["snapshot_filter"])
    passing = set(passing)
    print(f"{len(sids)} snapshots, {len(passing)} pass the filter", flush=True)
    os.makedirs(OUT, exist_ok=True)
    rows, masks = [], {}
    with multiprocessing.Pool(args.workers, _init, (cfg, vocab, passing)) as pool:
        for r in pool.imap_unordered(analyse, [os.path.join(args.extract, s + ".npz") for s in sids], chunksize=16):
            if r:
                masks[r["sid"]] = r.pop("_ship")
                rows.append(r)
    rows.sort(key=lambda r: r["sid"])
    np.savez_compressed(os.path.join(OUT, "masks.npz"), **masks)     # ship cells per snapshot, read by windows.py
    with open(os.path.join(OUT, "ships.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    c = collections.Counter((r["kind"], r["site"], bool(r["core"])) for r in rows)
    fc = collections.Counter((r["kind"], r["site"], bool(r["core"])) for r in rows if r["filter"])
    print(f"{len(rows)} snapshots with a ship ({sum(r['filter'] for r in rows)} pass the filter)")
    for k, n in sorted(c.items(), key=lambda kv: -kv[1]):
        print(f"  {k[0]:16} {k[1]:10} core {'yes' if k[2] else 'no ':3}  {n:6}  (filter {fc[k]})")
    report(rows, cfg, vocab, passing, args.seed)
    print("report:", os.path.abspath(os.path.join(OUT, "report.html")))
    if args.snapshot:
        dest = os.path.join(HERE, "..", "docs", "history", "gravship", args.snapshot)
        os.makedirs(dest, exist_ok=True)
        for name in ("report.html", "ships.csv", "cards.csv"):
            shutil.copy(os.path.join(OUT, name), dest)
        shutil.copytree(os.path.join(OUT, "img"), os.path.join(dest, "img"), dirs_exist_ok=True)
        print("snapshot:", os.path.abspath(dest))
    print("done")


if __name__ == "__main__":
    main()
