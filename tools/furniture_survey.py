"""Survey of furniture and defense in the blueprints, for the v5 furniture and defense models (docs/PLAN_v5.md).

Usage: python -I furniture_survey.py <set config.json> [--extract DIR] [--out DIR] [--workers N] [--limit N]
  defaults: --extract ../data/extract  --out ../data/furniture   (config: ../configs/v4.json; its snapshot_filter,
  categories and room rules are used, so rooms are typed exactly as in the training windows)

Per snapshot that passes the filter:
  rooms      every typed room (rooms.py): type, area, bounding box, things placed in it (by def), and how many of
             those are furniture candidates (Building defs that aren't structure, power, pipes or floors; see
             def_kind)
  things     every thing def, counted per room type it stands in (or outside any room), and per rotation
  defense    cells of the categories turret / trap / cover / embrasure, and their distance (cells) to the base:
             walls, doors and room cells
Def facts come from data/blueprint_defs.csv (the in-game "Blueprint wealth and defs" action): category, designation,
size, bed/table/workTable/sittable flags. Defs not loaded in that game have no facts (kind "unknown").

Output (data/): <out>/survey.json, <out>/defs.csv (one row per def seen in a room, most common first).
"""
import argparse
import collections
import csv
import json
import multiprocessing
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import categories  # noqa: E402
import rooms  # noqa: E402
import windows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NOT_FURNITURE = {"Structure", "Power", "Floors", "AM_FLOOR", "VCHE_PipeNetworks", "FFF_DevCategory"}
DEFENSE = ("turret", "trap", "cover", "embrasure")
DIST_BINS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 10 ** 6]      # cells; bin i = [DIST_BINS[i], DIST_BINS[i+1])

_cfg = _cats = _rooms = _kind = None


def load_def_facts(path):
    """def name -> facts of its most common row in blueprint_defs.csv (rows are per def + stuff)."""
    facts, seen = {}, collections.Counter()
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] != "thing":
                continue
            n = int(r["count"])
            seen[r["def"]] += n
            if r["def"] not in facts or n > facts[r["def"]]["_n"]:
                facts[r["def"]] = dict(r, _n=n)
    return facts


def def_kind(name, f):
    """'furniture' (candidate), 'item', 'plant', 'other' (structure, power, filth...), or 'unknown' (not loaded)."""
    if f is None or f.get("loaded") != "1":
        return "unknown"
    if f["category"] == "Item":
        return "item"
    if f["category"] == "Plant":
        return "plant"
    if f["category"] == "Building" and f["designation"] not in NOT_FURNITURE:
        return "furniture"
    return "other"


def _init(cfg, vocab, kind):
    global _cfg, _cats, _rooms, _kind
    _cfg, _kind = cfg, kind
    _cats = categories.Categories(cfg, vocab)
    _rooms = rooms.RoomTyper(cfg, vocab, _cats)


def survey_one(path):
    cats = _cats
    e = np.load(path)
    cat = cats.grid(e)
    empty_id = cats.ids[_cfg["categories"][0]["name"]]
    rock = windows.rock_mask(e, cat, empty_id)
    walls = (e["edifice_flag"] & 3) > 0
    L = {}
    _rooms.assign(e, cat, walls | rock, e["valid"], L)
    lab, rt = L["lab"], L["room_type"]

    t = e["things"]
    tz, tx = t["z"].astype(int), t["x"].astype(int)
    inside = (tz >= 0) & (tz < lab.shape[0]) & (tx >= 0) & (tx < lab.shape[1])
    t, tz, tx = t[inside], tz[inside], tx[inside]
    tl = lab[tz, tx]
    trc = rt[tl]                                          # room type of the thing's cell, 0 = no room
    by_room = collections.Counter(zip(t["def"].tolist(), trc.tolist()))
    by_rot = collections.Counter(zip(t["def"].tolist(), t["rot"].tolist()))
    present = set(t["def"].tolist())

    room_rows = []
    labels = np.nonzero(rt)[0]
    if len(labels):
        boxes = ndimage.find_objects(lab)
        area = ndimage.sum(np.ones_like(lab), lab, labels)
        cand = _kind[t["def"]] == 1
        n_cand = collections.Counter(tl[cand].tolist())
        n_def = collections.Counter()
        for l, d in set(zip(tl[cand].tolist(), t["def"][cand].tolist())):
            n_def[l] += 1
        for l, a in zip(labels.tolist(), area.tolist()):
            bz, bx = boxes[l - 1]
            room_rows.append((int(rt[l]), int(a), bz.stop - bz.start, bx.stop - bx.start, n_cand[l], n_def[l]))

    # defense cells and their distance to the base (walls, doors, room cells)
    ids = cats.ids
    base = walls | (rt[lab] > 0)
    dist = ndimage.distance_transform_edt(~base) if base.any() else None
    defense = {}
    for name in DEFENSE:
        m = cat == ids[name]
        if m.any() and dist is not None:
            defense[name] = np.histogram(dist[m], DIST_BINS)[0].tolist()
    return os.path.basename(path)[:-4], by_room, by_rot, present, room_rows, defense


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=os.path.join(HERE, "..", "configs", "v4.json"))
    ap.add_argument("--extract", default=os.path.join(HERE, "..", "data", "extract"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "furniture"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = dict(windows.DEFAULTS)
    cfg.update(json.load(open(args.config, encoding="utf-8")))
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    index = json.load(open(os.path.join(args.extract, "index.json"), encoding="utf-8"))
    sids = sorted(s for s, m in index.items() if "error" not in m)
    sids, dropped = windows.snapshot_filter(sids, cfg["snapshot_filter"])
    if args.limit:
        sids = sids[:args.limit]
    print(f"{len(sids)} snapshots (filter dropped {dropped})", flush=True)

    names = vocab["thing"]["names"]
    facts = load_def_facts(os.path.join(HERE, "..", "data", "blueprint_defs.csv"))
    kinds = [def_kind(n, facts.get(n)) if n else "other" for n in names]
    kind_arr = np.array([1 if k == "furniture" else 0 for k in kinds], np.int8)
    cat_names = {c["id"]: c["name"] for c in cfg["categories"]}

    by_room, by_rot, present = collections.Counter(), collections.Counter(), collections.Counter()
    room_rows, defense = [], collections.defaultdict(lambda: np.zeros(len(DIST_BINS) - 1, np.int64))
    snaps_defense = collections.Counter()
    paths = [os.path.join(args.extract, s + ".npz") for s in sids]
    with multiprocessing.Pool(args.workers, _init, (cfg, vocab, kind_arr)) as pool:
        for k, (sid, br, bro, pr, rr, df) in enumerate(pool.imap_unordered(survey_one, paths, chunksize=8), 1):
            by_room.update(br)
            by_rot.update(bro)
            present.update(pr)
            room_rows += rr
            total = 0
            for name, h in df.items():
                defense[name] += np.array(h)
                total += sum(h)
            snaps_defense[min(total, 100) // 10 * 10 if total >= 10 else total] += 1
            if k % 2000 == 0:
                print(f"  {k}/{len(paths)}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    # per def: totals, room-type split, rotation split
    per_def = collections.defaultdict(lambda: {"total": 0, "in_rooms": 0, "rooms": collections.Counter(), "rot": {}})
    for (d, rc), n in by_room.items():
        p = per_def[d]
        p["total"] += n
        if rc:
            p["in_rooms"] += n
            p["rooms"][cat_names[rc]] += n
    for (d, r), n in by_rot.items():
        per_def[d]["rot"][r] = per_def[d]["rot"].get(r, 0) + n
    rows = []
    for d, p in per_def.items():
        n = names[d]
        f = facts.get(n) or {}
        rows.append({"def": n, "kind": kinds[d], "total": p["total"], "in_rooms": p["in_rooms"],
                     "blueprints": present[d], "mod": f.get("mod", ""), "designation": f.get("designation", ""),
                     "thingClass": f.get("thingClass", ""), "size": f"{f.get('sizeX', '')}x{f.get('sizeZ', '')}",
                     "bed": f.get("bed", ""), "table": f.get("table", ""), "workTable": f.get("workTable", ""),
                     "sittable": f.get("sittable", ""), "beauty": f.get("beauty", ""),
                     "top_rooms": "; ".join(f"{k} {v}" for k, v in p["rooms"].most_common(4)),
                     "rot": " ".join(f"{k}:{v}" for k, v in sorted(p["rot"].items()))})
    rows.sort(key=lambda r: -r["in_rooms"])
    with open(os.path.join(args.out, "defs.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    rr = np.array(room_rows, np.int64).reshape(-1, 6)
    room_stats = {}
    for c in sorted(set(rr[:, 0].tolist())):
        s = rr[rr[:, 0] == c]
        side = np.maximum(s[:, 2], s[:, 3])
        room_stats[cat_names[c]] = {
            "rooms": int(len(s)), "with_furniture": int((s[:, 4] > 0).sum()),
            "furniture_median": float(np.median(s[:, 4])), "furniture_p90": float(np.percentile(s[:, 4], 90)),
            "defs_median": float(np.median(s[:, 5])),
            "area_median": float(np.median(s[:, 1])), "side_p50": float(np.median(side)),
            "side_p90": float(np.percentile(side, 90)), "side_p99": float(np.percentile(side, 99))}
    side = np.maximum(rr[:, 2], rr[:, 3])
    kind_totals = collections.Counter()
    for r in rows:
        kind_totals[r["kind"]] += r["in_rooms"]
    out = {"snapshots": len(sids), "rooms": int(len(rr)), "room_side_share_le": {
               str(s): float((side <= s).mean()) for s in (8, 12, 16, 20, 24, 32, 48)},
           "things_in_rooms_by_kind": dict(kind_totals), "room_types": room_stats,
           "defense_distance_bins": DIST_BINS[:-1], "defense_cells_by_distance": {k: v.tolist() for k, v in defense.items()},
           "snapshots_by_defense_cells": {str(k): v for k, v in sorted(snaps_defense.items())}}
    json.dump(out, open(os.path.join(args.out, "survey.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "room_types"}, indent=1))
    for c, s in room_stats.items():
        print(f"  {c:14s} {s}")


if __name__ == "__main__":
    main()
