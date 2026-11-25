"""Build the furniture training set (v5 furniture model, docs/PLAN_v5.md): one example per typed room.

Usage: python -I furniture_set.py [config (default ../configs/f1.json)] [--extract DIR] [--out DIR] [--workers N]
       [--limit N] [--selftest]

Config keys: layout_config (the set config whose snapshot filter, categories, room rules and train/val split are used),
classes (furniture class config, applied to data/furniture/defs.csv as tools/furniture_classes.py does), window (crop
side), max_side (largest room bounding-box side kept), skip_classes (classes not placed by this model),
assume_1x1_share (a def without a known size counts as 1x1 when at least this share of its class's pieces are 1x1; a
room holding any other piece of unknown size is dropped), rooms_things_replace ([[old, new], ...] text replacements in
the layout config's room rules).

Per room: a window x window crop centred on the room's bounding box.
  cond   0 = a cell of the room (the model fills these), 1 = wall or rock, 2 = door, 3 = anything else (other rooms,
         outdoors, off the map)
  cells  0 = empty; per class: anchor tokens (the piece's position cell, one per rotation 0-3 = N E S W) and, for classes
         with pieces bigger than 1x1, a "covered" token for the piece's other cells
  rtype  room type (index into manifest room_types)
Footprints follow RimWorld's GenAdj.OccupiedRect (even sizes shift by rotation), so turning the grid by 90 degrees
(np.rot90 / torch.rot90 on (z, x)) turns every piece about its own position cell: the anchor stays the anchor and its
rotation goes up by one. manifest "token_rot"[k][t] is the token t becomes after k such turns (training augments with
the 4 turns only: a mirror image would move the anchor of even-sized pieces). --selftest checks this.
Pieces are written largest first; a piece whose cells are taken already (a lamp on a table, for example) is dropped,
and cells of a piece outside the room are left out (counted).

Output (data/, never released): <out>/train.npz, val.npz (cells uint16, cond uint8, loss_mask bool = cond == 0,
rtype uint8, source int32 [snapshot, room label, z0, x0], pieces uint16), manifest.json (tokens, classes, room
types, token_rot, counts).
"""
import argparse
import collections
import csv
import json
import multiprocessing
import os
import re
import string
import sys
import zlib

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import categories  # noqa: E402
import furniture_classes  # noqa: E402
import furniture_survey  # noqa: E402
import rooms  # noqa: E402
import windows  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, ".."))
NOT_ROOM = {"empty", "wall", "door", "floor", "bridge", "fence", "wall_mounted", "embrasure", "cover", "trap", "turret"}
SIZE = re.compile(r"(\d)x(\d)")

_g = {}


def occupied(cz, cx, rot, sx, sz):
    """RimWorld GenAdj.OccupiedRect: (z0, x0, height, width) of a def of size (sx, sz) at (cz, cx) with rotation rot."""
    if sx == 1 and sz == 1:
        return cz, cx, 1, 1
    if rot in (1, 3):
        sx, sz = sz, sx
    if rot == 1 and sz % 2 == 0:
        cz -= 1
    elif rot == 2:
        cx -= sx % 2 == 0
        cz -= sz % 2 == 0
    elif rot == 3 and sx % 2 == 0:
        cx -= 1
    return cz - (sz - 1) // 2, cx - (sx - 1) // 2, sz, sx


def selftest():
    """np.rot90 of a grid (k=1) maps every piece's rect to the rect of its turned anchor with rotation + 1."""
    W = 16
    for sx in range(1, 6):
        for sz in range(1, 6):
            for rot in range(4):
                g = np.zeros((W, W), bool)
                cz, cx = 7, 8
                z0, x0, h, w = occupied(cz, cx, rot, sx, sz)
                g[z0:z0 + h, x0:x0 + w] = True
                a = np.zeros((W, W), bool)
                a[cz, cx] = True
                g2, a2 = np.rot90(g), np.rot90(a)
                nz, nx = map(int, np.argwhere(a2)[0])
                z0, x0, h, w = occupied(nz, nx, (rot + 1) % 4, sx, sz)
                e = np.zeros((W, W), bool)
                e[z0:z0 + h, x0:x0 + w] = True
                assert (e == g2).all(), (sx, sz, rot)
    print("selftest ok: a 90-degree turn of the grid = rotation + 1 for every size 1-5 x 1-5")


def read_sizes(path):
    if not os.path.exists(path):
        return {}
    return {r["def"]: (int(r["sizeX"]), int(r["sizeZ"])) for r in csv.DictReader(open(path, encoding="utf-8"))}


def build_tables(cfg, vocab, inferred=True):
    """Per thing def id: class index (-1 = not placed), size x, size z (0 = unknown), size source. Also the class list
    and tokens. Sizes, first found: the def facts (loaded defs), data/def_sizes.csv (mod XML, tools/def_sizes.py), an
    NxM in the name, data/def_sizes_inferred.csv (tools/infer_sizes.py; only with inferred=True), then 1x1 for classes
    that are nearly all 1x1 (assume_1x1_share)."""
    ccfg = json.load(open(os.path.join(ROOT, cfg["classes"]), encoding="utf-8"))
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "furniture", "defs.csv"), encoding="utf-8")))
    cls_of = furniture_classes.classify(rows, ccfg)
    facts = furniture_survey.load_def_facts(os.path.join(ROOT, "data", "blueprint_defs.csv"))
    xml = read_sizes(os.path.join(ROOT, "data", "def_sizes.csv"))
    inf = read_sizes(os.path.join(ROOT, "data", "def_sizes_inferred.csv")) if inferred else {}
    skip = {"ignore", "unclassed", *cfg["skip_classes"]}
    # class order: first appearance in the config's rules, then fact rules / size splits
    order = []
    for _, c in ccfg["rules"]:
        if c not in skip and c not in order:
            order.append(c)
    for _, c in ccfg["fact_rules"]:
        if c not in skip and c not in order:
            order.append(c)
    for _, c in ccfg.get("size_split", {}).values():
        if c not in skip and c not in order:
            order.append(c)
    present = {c for d, c in cls_of.items() if c not in skip}
    classes = [c for c in order if c in present]
    cidx = {c: i for i, c in enumerate(classes)}

    def known_size(name):
        f = facts.get(name)
        if f and f.get("loaded") == "1" and f["sizeX"].isdigit() and f["sizeZ"].isdigit():
            return (int(f["sizeX"]), int(f["sizeZ"])), "facts"
        if name in xml:
            return xml[name], "xml"
        m = SIZE.search(name)
        if m:
            return (int(m.group(1)), int(m.group(2))), "name"
        if name in inf:
            return inf[name], "inferred"
        return (0, 0), "unknown"

    # share of 1x1 pieces per class (known sizes, weighted by pieces in rooms)
    one, tot = collections.Counter(), collections.Counter()
    big = collections.Counter()
    for r in rows:
        c = cls_of[r["def"]]
        if c in cidx:
            (sx, sz), _ = known_size(r["def"])
            if sx:
                n = int(r["in_rooms"])
                tot[c] += n
                one[c] += n * (sx * sz == 1)
                big[c] += n * (sx * sz > 1)
    assume1 = {c for c in classes if tot[c] and one[c] / tot[c] >= cfg["assume_1x1_share"]}

    names = vocab["thing"]["names"]
    cls = np.full(len(names), -1, np.int16)
    size = np.zeros((len(names), 2), np.int8)
    source = [""] * len(names)
    for i, n in enumerate(names):
        c = cls_of.get(n)
        if c in cidx:
            cls[i] = cidx[c]
            (sx, sz), source[i] = known_size(n)
            if not sx and c in assume1:
                (sx, sz), source[i] = (1, 1), "assumed_1x1"
            size[i] = (sx, sz)

    # tokens: 0 empty; per class 4 anchors (rotation 0-3) and a covered token if it has multi-cell pieces
    pool = string.ascii_uppercase + string.ascii_lowercase + string.digits
    tokens = [{"id": 0, "name": "empty", "char": ".", "kind": "empty"}]
    anchor = np.zeros((len(classes), 4), np.int32)
    covered = np.zeros(len(classes), np.int32)
    for i, c in enumerate(classes):
        for r in range(4):
            anchor[i, r] = len(tokens)
            tokens.append({"id": len(tokens), "name": f"{c}@{'NESW'[r]}", "char": pool[i % len(pool)],
                           "kind": "anchor", "class": c, "rot": r})
        if big[c]:
            covered[i] = len(tokens)
            tokens.append({"id": len(tokens), "name": f"{c}+", "char": "+", "kind": "covered", "class": c})
    rot = np.zeros((4, len(tokens)), np.int32)
    for k in range(4):
        for t in tokens:
            if t["kind"] == "anchor":
                rot[k, t["id"]] = anchor[classes.index(t["class"]), (t["rot"] + k) % 4]
            else:
                rot[k, t["id"]] = t["id"]
    by_source = collections.Counter()
    idx = {n: i for i, n in enumerate(names)}
    for r in rows:
        i = idx.get(r["def"])
        if i is not None and cls[i] >= 0:
            by_source[source[i]] += int(r["in_rooms"])
    info = {"classes": classes, "assume_1x1": sorted(assume1),
            "class_1x1_share": {c: round(one[c] / tot[c], 4) for c in classes if tot[c]},
            "pieces_in_rooms_by_size_source": dict(by_source), "size_source": source}
    return cls, size, anchor, covered, tokens, rot, info


def _init(cfg, lcfg, vocab, tables):
    _g.update(cfg=cfg, lcfg=lcfg, cats=categories.Categories(lcfg, vocab), tables=tables)
    _g["typer"] = rooms.RoomTyper(lcfg, vocab, _g["cats"])
    _g["empty_id"] = _g["cats"].ids[lcfg["categories"][0]["name"]]
    _g["rtype"] = {c["id"]: i for i, c in enumerate(c for c in lcfg["categories"] if c["name"] not in NOT_ROOM)}


def rooms_for(path):
    cfg, cats = _g["cfg"], _g["cats"]
    cls, size, anchor, covered = _g["tables"]
    W, max_side = cfg["window"], cfg["max_side"]
    st = collections.Counter()
    e = np.load(path)
    cat = cats.grid(e)
    rock = windows.rock_mask(e, cat, _g["empty_id"])
    walls = (e["edifice_flag"] & 3) > 0
    door = (e["edifice_flag"] & 2) > 0
    L = {}
    _g["typer"].assign(e, cat, walls | rock, e["valid"], L)
    lab, rt = L["lab"], L["room_type"]
    H, Wm = lab.shape

    t = e["things"]
    tz, tx = t["z"].astype(np.int64), t["x"].astype(np.int64)
    ok = (tz >= 0) & (tz < H) & (tx >= 0) & (tx < Wm)
    t, tz, tx = t[ok], tz[ok], tx[ok]
    tc = cls[t["def"]]
    sel = tc >= 0
    t, tz, tx, tc = t[sel], tz[sel], tx[sel], tc[sel]
    tl = lab[tz, tx]
    by_room = collections.defaultdict(list)
    for j in np.nonzero(rt[tl] > 0)[0].tolist():
        by_room[int(tl[j])].append(j)

    # the whole snapshot's cond, padded by W so every crop is in bounds
    base = np.full((H, Wm), 3, np.uint8)
    base[walls | rock] = 1
    base[door] = 2
    base[~e["valid"]] = 3
    P = W
    basep = np.pad(base, P, constant_values=3)
    labp = np.pad(lab, P, constant_values=0)
    boxes = ndimage.find_objects(lab)
    out = []
    for l in np.nonzero(rt)[0].tolist():
        bz, bx = boxes[l - 1]
        h, w = bz.stop - bz.start, bx.stop - bx.start
        st["rooms"] += 1
        if max(h, w) > max_side:
            st["too_big"] += 1
            continue
        z0, x0 = bz.start - (W - h) // 2, bx.start - (W - w) // 2
        room = labp[z0 + P:z0 + P + W, x0 + P:x0 + P + W] == l
        cond = basep[z0 + P:z0 + P + W, x0 + P:x0 + P + W].copy()
        cond[room] = 0
        cells = np.zeros((W, W), np.uint16)
        pieces = by_room.get(l, [])
        sizes = [tuple(size[t["def"][j]]) for j in pieces]
        if any(s[0] == 0 for s in sizes):
            st["dropped_unknown_size"] += 1
            continue
        placed = 0
        for j in sorted(range(len(pieces)), key=lambda q: -sizes[q][0] * sizes[q][1]):
            k = pieces[j]
            sx, sz = sizes[j]
            rot = int(t["rot"][k]) & 3
            pz, px = int(tz[k]) - z0, int(tx[k]) - x0
            rz, rx, rh, rw = occupied(pz, px, rot, sx, sz)
            fp = np.zeros((W, W), bool)
            fp[max(rz, 0):max(rz + rh, 0), max(rx, 0):max(rx + rw, 0)] = True
            inroom = fp & room
            if (cells[inroom] != 0).any():
                st["pieces_conflict"] += 1
                continue
            if inroom.sum() < rh * rw:
                st["pieces_clipped"] += 1
            c = int(tc[k])
            if rh * rw > 1:
                cells[inroom] = covered[c] if covered[c] else 0
            cells[pz, px] = anchor[c, rot]
            placed += 1
        st["pieces"] += placed
        st["rooms_kept"] += 1
        out.append((cells, cond, _g["rtype"][int(rt[l])], (l, z0, x0), placed))
    return os.path.basename(path)[:-4], out, st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=os.path.join(ROOT, "configs", "f1.json"))
    ap.add_argument("--extract", default=os.path.join(ROOT, "data", "extract"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    selftest()
    if args.selftest:
        return
    cfg = json.load(open(args.config, encoding="utf-8"))
    lcfg = dict(windows.DEFAULTS)
    lcfg.update(json.load(open(os.path.join(ROOT, cfg["layout_config"]), encoding="utf-8")))
    for old, new in cfg.get("rooms_things_replace", []):
        hit = 0
        for r in lcfg["rooms"]["things"]:
            if old in r[0]:
                r[0] = r[0].replace(old, new)
                hit += 1
        if not hit:
            raise SystemExit(f"rooms_things_replace: {old!r} not found")
    out = args.out or os.path.join(ROOT, "data", "sets", cfg["name"])
    os.makedirs(out, exist_ok=True)
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    index = json.load(open(os.path.join(args.extract, "index.json"), encoding="utf-8"))
    sids = sorted(s for s, m in index.items() if "error" not in m)
    sids, dropped = windows.snapshot_filter(sids, lcfg["snapshot_filter"])
    if args.limit:
        sids = sids[:args.limit]
    print(f"{len(sids)} snapshots (filter dropped {dropped})", flush=True)
    cls, size, anchor, covered, tokens, rot, info = build_tables(cfg, vocab)
    info.pop("size_source")
    print("pieces in rooms by size source:", info["pieces_in_rooms_by_size_source"], flush=True)
    room_types = [c["name"] for c in lcfg["categories"] if c["name"] not in NOT_ROOM]
    print(f"{len(info['classes'])} classes, {len(tokens)} tokens, {len(room_types)} room types; assumed 1x1 when the "
          f"size is unknown: {info['assume_1x1']}", flush=True)

    val_frac = lcfg["split"]["val"]

    def is_val(sid):
        m = index[sid]
        key = f"{m.get('seed')}|{m.get('tile')}|{m.get('game_id')}|{lcfg['seed']}"
        return zlib.crc32(key.encode()) % 10000 < val_frac * 10000

    sidx = {s: i for i, s in enumerate(sids)}
    sets = {"train": collections.defaultdict(list), "val": collections.defaultdict(list)}
    stats = collections.Counter()
    paths = [os.path.join(args.extract, s + ".npz") for s in sids]
    with multiprocessing.Pool(args.workers, _init, (cfg, lcfg, vocab, (cls, size, anchor, covered))) as pool:
        for k, (sid, rs, st) in enumerate(pool.imap_unordered(rooms_for, paths, chunksize=8), 1):
            stats.update(st)
            s = sets["val" if is_val(sid) else "train"]
            for cells, cond, rtype, (l, z0, x0), n in rs:
                s["cells"].append(cells)
                s["cond"].append(cond)
                s["rtype"].append(rtype)
                s["source"].append((sidx[sid], l, z0, x0))
                s["pieces"].append(n)
            if k % 2000 == 0:
                print(f"  {k}/{len(paths)}  rooms {stats['rooms_kept']}", flush=True)

    W = cfg["window"]
    counts = {}
    for split, s in sets.items():
        n = len(s["cells"])
        cells = np.array(s["cells"], np.uint16).reshape(n, W, W)
        cond = np.array(s["cond"], np.uint8).reshape(n, W, W)
        rtype = np.array(s["rtype"], np.uint8)
        np.savez_compressed(os.path.join(out, split + ".npz"), cells=cells, cond=cond, loss_mask=cond == 0,
                            rtype=rtype, source=np.array(s["source"], np.int32).reshape(n, 4),
                            pieces=np.array(s["pieces"], np.uint16))
        hist = np.bincount(cells[cond == 0].ravel(), minlength=len(tokens))
        counts[split] = {"rooms": n, "rooms_by_type": {room_types[i]: int(v) for i, v in
                                                       enumerate(np.bincount(rtype, minlength=len(room_types)))},
                         "token_cells": hist.tolist()}
    manifest = {"task": "furniture", "config": dict(cfg, categories=[{k: t[k] for k in ("id", "name", "char")}
                                                                     for t in tokens]),
                "layout_config_used": {"rooms": lcfg["rooms"], "split": lcfg["split"], "seed": lcfg["seed"]},
                "tokens": tokens, "room_types": room_types, "token_rot": rot.tolist(), "augment": "rot4",
                "cond_names": ["room", "wall", "door", "other"], **info,
                "snapshots": sids, "snapshots_dropped": dropped, "stats": dict(stats), "splits": counts}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({"stats": dict(stats), "splits": {k: {kk: vv for kk, vv in v.items() if kk != "token_cells"}
                                                       for k, v in counts.items()}}, indent=1))


if __name__ == "__main__":
    main()
