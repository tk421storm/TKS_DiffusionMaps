"""Stage 2: cut training windows from the stage-1 extracts, driven by a config file.

Usage: python -I windows.py <config.json> [--extract DIR] [--out DIR] [--workers N]
  defaults: --extract ../data/extract  --out ../data/sets/<config name>

Per snapshot:
  1. Map layers to categories (categories.py).
  2. Pad the snapshot by one window of empty ground (the home-area box is not the edge of the
     map). If the snapshot was truncated, everything above the cut row is invalid.
  3. Candidate windows on a stride grid; drop any with invalid cells, with mountain cells (unless
     allow_mountain), with more than max_rock_fraction rock, or with fewer than min_structure_cells
     structure cells.
  4. A structure component (8-connected walls/doors/building interiors) is "bad" if the window cuts
     it or it contains a building whose class is not in building_classes.
       edge_policy "reject": drop windows with any bad component.
       edge_policy "mask":   keep them, clear loss_mask on bad components (grown by mask_grow)
                             and require min_structure_cells unmasked structure cells and at most
                             max_masked_fraction of the window masked.
     Every window must also hold min_complete_buildings whole enclosed buildings of an allowed class.
  5. Greedy de-duplication by most unmasked structure, skipping overlap above max_overlap.
  6. Whole base (with a "whole_base" config section, v4): the base is every structure component of at least
     min_component cells that holds a segmented building (loose walls and fences don't count; where the window
     cuts them they are masked as in step 4). If they all fit inside the window with `margin` empty cells around them, none is of a
     disallowed class, and (truncated snapshots) the base ends at least cut_margin rows below the cut, the base is
     whole. Slices from step 5 that hold the whole base with that margin get whole = 1; if none does, one more window
     is placed around the base at a random offset (seeded by the snapshot id) with whole = 1. Smaller components it
     cuts are masked as in step 4.
Train/val split is by colony (world seed + tile + gameId), never by window.

Rock: natural rock isn't stored in the snapshots. Cells of the extract's mountain mask that are roofed, hold
nothing built (category empty) and are not enclosed by walls are taken as rock. Rock bounds rooms, is category
empty, and is left out of the loss.
Rooms: with a "rooms" config section, room cells take a room-type category (rooms.py).
Snapshot filter: with a "snapshot_filter" section ({"min_rows_kept", "max_unknown_share", "min_buildings"}), only
snapshots passing those limits in data/blueprint_wealth.csv are used (snapshot_filter below).

Natural edifices (v5, "natural_edifices": regex): edifices no player built (Anomaly fleshmass, nerve bundles,
noctolith) are not walls: category empty, treated as rock (bounds rooms, cond 1, out of the loss).
Gravships (v5, "gravship" section): snapshots whose site in tools/gravship_detect.py's ships.csv is in "drop" are left
out; in the rest the ship cells (masks.npz, grown by mask_grow) are out of the loss and don't count as structure.
Killboxes (v5, "killbox" section): killbox regions of tools/killbox_detect.py (regions.csv, a disc of "radius" cells)
are out of the loss; killbox [N] = 1 if a window lost any.
Exposed sides (v5, "exposure" section): per window side N, E, S, W (N = max z): 0 base, 1 exposed, 2 unknown,
3 blocked (exposed_sides). Base = structure and room cells, ships and natural edifices left out. exposed_q [N,4,4]:
the same per quarter of each side (N and S west to east, E and W south to north; a proposal, 2026-11-24). With
"keep_cut_on_base", a piece cut by the window edge stays in the loss when every quarter of the edge where it leaves
the window is labelled base (the building continues into more base); leaving through an exposed, unknown or blocked
quarter it is masked as in step 4.
Stretched rock (v5, "stretch_rock"): beyond the captured rectangle the last captured row / column of rock is carried
outward instead of open ground (cond 1 there, and it counts toward blocked sides).

Obstacles (v8, "obstacle" section, tools/obstacle.py): the mountain mask comes from the fixed mountain rule, and cond
is the "before" obstacle layer (rock and water before the player dug or bridged: the true terrain for verified
blueprints, else the rock rebuild) instead of the rock left standing. Cells of it that hold something built (dug
rooms, tunnels, walls, bridged floors) stay in the loss, so the model learns to dig and bridge; the rest is out of it.
Room typing still uses the rock left standing. terrain_known uint8 [N] = 1 for windows of verified blueprints.

Beyond the blueprint ("max_outside_fraction", v8): windows with more than that share of their cells outside the
captured rectangle (the padding: nothing known there) are dropped (the user, 2026-11-30: 60%, too little data).

Output <out>/: train.npz and val.npz (cells uint8 [N,W,W], loss_mask bool, cond uint8 [N,W,W] (0 free,
1 rock), source int32 [N,3] = snapshot index, z, x of the window's lower-left corner in snapshot cells,
may be negative, whole uint8 [N] = 1 if the window holds the whole base; v5: exposed uint8 [N,4] (N, E, S, W),
exposed_q uint8 [N,4,4], killbox uint8 [N]), manifest.json.
Rows are south (min z) first; rotations and flips are left to training time.
"""
import argparse
import collections
import hashlib
import glob
import json
import multiprocessing
import os
import re
import sys
import zlib

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import categories  # noqa: E402
import extract  # noqa: E402
import obstacle  # noqa: E402
import rooms  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = {
    "window": 48, "stride": 8, "edge_policy": "mask", "mask_grow": 1, "min_structure_cells": 20,
    "min_complete_buildings": 1, "max_masked_fraction": 1.0,
    "max_overlap": 0.5, "building_classes": ["free_standing", "unroofed_enclosure"],
    "terrain_overrides": {}, "edifice_overrides": {}, "split": {"by": "colony", "val": 0.1}, "seed": 1,
    "allow_mountain": False, "max_rock_fraction": 1.0,
}
K8 = np.ones((3, 3), bool)

_cfg = _cats = _rooms = None   # set per worker by _init
_natural = _ships = _killbox = _obst = None
_wall_id = 0
SIDES = ("N", "E", "S", "W")


def _init(cfg, vocab):
    global _cfg, _cats, _rooms, _natural, _ships, _killbox, _wall_id, _obst
    _cfg = cfg
    _wall_id = vocab["edifice"]["names"].index("Wall") if "Wall" in vocab["edifice"]["names"] else 0
    _cats = categories.Categories(cfg, vocab)
    _rooms = rooms.RoomTyper(cfg, vocab, _cats) if cfg.get("rooms") else None
    rx = re.compile(cfg["natural_edifices"]) if cfg.get("natural_edifices") else None
    _natural = np.array([bool(rx and n and rx.search(n)) for n in vocab["edifice"]["names"]], bool)
    _ships = np.load(os.path.join(HERE, "..", cfg["gravship"]["masks"])) if cfg.get("gravship") else None
    _obst = obstacle.Obstacles(vocab, cfg["obstacle"]) if cfg.get("obstacle") else None
    _killbox = collections.defaultdict(list)
    if cfg.get("killbox"):
        import csv
        with open(os.path.join(HERE, "..", cfg["killbox"]["table"]), encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["killbox"] == "1":
                    _killbox[r["sid"]].append((int(r["cz"]), int(r["cx"])))


def natural_free(e):
    """The extract as a dict with natural edifices (cfg natural_edifices) removed from the wall flags, and their mask.
    With cfg close_gaps, one-cell gaps in walls are closed too (close_gaps)."""
    nat = _natural[e["edifice_id"]]
    e = {k: e[k] for k in e.files} if hasattr(e, "files") else dict(e)
    if nat.any():
        e["edifice_flag"] = np.where(nat, 0, e["edifice_flag"]).astype(e["edifice_flag"].dtype)
    if _cfg and _cfg.get("close_gaps"):
        close_gaps(e)
    return e, nat


def wall_gaps(e):
    """One-cell gaps in a wall line: a cell with no wall, door or categorised thing (conduits, lamps and the like don't
    count), wall-like cells (wall, door, embrasure) on both sides along one axis and open cells on both sides across
    it. 86% of such cells hold nothing at all in the blueprints (2026-11-24 survey); coolers and vents are walls
    already. Fences and their gaps (gates) are left alone."""
    cats = _cats
    ids = [cats.ids[n] for n in ("wall", "door", "embrasure") if n in cats.ids]
    ed = cats.edifice_lut[e["edifice_id"]]
    wall = np.isin(ed, ids) & ((e["edifice_flag"] & 3) > 0)
    blocked = ((e["edifice_flag"] & 3) > 0) | (ed > 0)
    t = e["things"]
    if len(t):
        tc = cats.thing_lut[t["def"]] > 0
        blocked[t["z"][tc], t["x"][tc]] = True
    p, q = np.pad(wall, 1), np.pad(blocked, 1)
    ns = p[:-2, 1:-1] & p[2:, 1:-1] & ~q[1:-1, :-2] & ~q[1:-1, 2:]
    we = p[1:-1, :-2] & p[1:-1, 2:] & ~q[:-2, 1:-1] & ~q[2:, 1:-1]
    return (ns | we) & ~blocked & e["valid"].astype(bool)


def close_gaps(e):
    """Closes wall_gaps in place with a plain wall (cfg close_gaps; the user, 2026-11-24: we are not building player
    housing, so ventilation gaps and missing wall cells are read as walls and the rooms behind them are closed)."""
    gap = wall_gaps(e)
    if gap.any():
        e["edifice_flag"] = np.where(gap, 1, e["edifice_flag"]).astype(e["edifice_flag"].dtype)
        e["edifice_id"] = np.where(gap, _wall_id, e["edifice_id"]).astype(e["edifice_id"].dtype)
    e["closed_gaps"] = gap
    return gap


SIDE_LABELS = ("base", "exposed", "unknown", "blocked")


def edge_quarters(m, side, W):
    """Quarters (0..3; N and S west to east, E and W south to north) of window side `side` (0 N, 1 E, 2 S, 3 W) where
    mask m (W x W, rows south first) touches that edge line."""
    line = (m[-1, :], m[:, -1], m[0, :], m[:, 0])[side]
    return {int(i) * 4 // W for i in np.nonzero(line)[0]}


def exposed_sides(ex, basep, insidep, rockp, edgep, z, x, W, whole, parts=1):
    """Side labels N, E, S, W of the padded window at (z, x): 0 base (more base beyond), 1 exposed (open ground
    beyond: the player-designed outside), 2 unknown, 3 blocked (mostly rock beyond).
    Looks `strip` cells beyond each edge; blocked counts rock in the window's `band` along that edge and the captured
    strip beyond. Ground outside the captured rectangle counts as open ground: RealRuins
    captures the base with a margin, so it is unknown only where the snapshot's base runs up to that capture edge
    (edgep) or the download was cut. A window with fewer than min_base base cells gets blocked where rock is, else
    unknown (too little base to have an outside); a whole-base window has nothing beyond it, so every side not blocked is exposed.
    parts > 1 splits each side into that many equal segments along the edge (N and S west to east, E and W south to
    north), each labelled the same way against the whole window's base share; returns [side][part] then."""
    strip, low, block = ex.get("strip", 32), ex.get("low", 0.25), ex.get("blocked", 0.5)
    win = basep[z:z + W, x:x + W]
    little = win.sum() < ex.get("min_base", 100)      # too little base for base / exposed; blocked still applies
    share = win.mean()
    bd = ex.get("band", 16)
    out = []
    for side in SIDES:
        labels = []
        for k in range(parts):
            a0, a1 = k * W // parts, (k + 1) * W // parts         # the segment along the edge
            if side in "NS":
                along = slice(x + a0, x + a1)
                sl = (slice(z + W, z + W + strip) if side == "N" else slice(max(z - strip, 0), z), along)
                band = (slice(z + W - bd, z + W) if side == "N" else slice(z, z + bd), along)
            else:
                along = slice(z + a0, z + a1)
                sl = (along, slice(x + W, x + W + strip) if side == "E" else slice(max(x - strip, 0), x))
                band = (along, slice(x + W - bd, x + W) if side == "E" else slice(x, x + bd))
            v, b, r = insidep[sl], basep[sl], rockp[sl]
            # rock along that side: the window's own edge band plus the strip beyond (captured, or stretched)
            rr = r if ex.get("stretch") else r[v]
            rock_share = (rockp[band].sum() + rr.sum()) / max(rockp[band].size + rr.size, 1)
            if not little and v.any() and b[v].mean() >= low * share:
                labels.append(0)
            elif rock_share >= block:
                labels.append(3)
            elif little:
                labels.append(2)
            elif whole:
                labels.append(1)
            elif (~v & edgep[sl]).any():
                labels.append(2)   # beyond the capture, and the base runs up to it there (or the download was cut)
            else:
                labels.append(1)
        out.append(labels[0] if parts == 1 else labels)
    return out


def rock_mask(e, cat, empty_id):
    """Natural rock: mountain-mask cells that are roofed, unbuilt and not enclosed by walls/doors."""
    walls = (e["edifice_flag"] & 3) > 0
    open_ = ~walls & e["valid"]
    lab, k = ndimage.label(open_)
    border = ~ndimage.binary_erosion(e["valid"], border_value=0)
    outside = np.zeros(k + 1, bool)
    outside[np.unique(lab[border & open_])] = True
    outside[0] = False
    return e["mountain"] & e["roof"] & (cat == empty_id) & outside[lab]


def window_sums(a, W, stride):
    """Sum of `a` over every WxW window at stride offsets (integral image)."""
    s = np.pad(a.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    zs = np.arange(0, a.shape[0] - W + 1, stride)
    xs = np.arange(0, a.shape[1] - W + 1, stride)
    Z, X = np.meshgrid(zs, xs, indexing="ij")
    return Z, X, s[Z + W, X + W] - s[Z, X + W] - s[Z + W, X] + s[Z, X]


def windows_for(path):
    cfg, cats = _cfg, _cats
    W, P = cfg["window"], cfg["window"]
    sid = os.path.splitext(os.path.basename(path))[0]
    e, nat = natural_free(np.load(path))
    stats = collections.Counter()
    cat = cats.grid(e)
    names = {i: nm for nm, i in cats.ids.items()}
    empty_id = cats.ids[cfg["categories"][0]["name"]]
    if nat.any():
        cat[nat] = empty_id
        stats["natural_edifice_cells"] += int(nat.sum())
    if "closed_gaps" in e:
        stats["closed_gap_cells"] += int(e["closed_gaps"].sum())
    before, known = None, 0
    if _obst is not None:
        e["mountain"], before, known = _obst.layers(sid, e)
        stats["snapshots_terrain_known"] += known
    rock = rock_mask(e, cat, empty_id) | nat
    ship = _ships[sid] if _ships is not None and sid in _ships.files else None
    if ship is not None:
        ship = ndimage.binary_dilation(ship, K8, iterations=cfg["mask_grow"]) if cfg["mask_grow"] else ship
        stats["ship_cells"] += int(ship.sum())
    kill = None
    if _killbox.get(sid):
        zz, xx = np.indices(cat.shape)
        rad = cfg["killbox"].get("radius", 14)
        kill = np.zeros(cat.shape, bool)
        for cz, cx in _killbox[sid]:
            kill |= (zz - cz) ** 2 + (xx - cx) ** 2 <= rad * rad
        stats["killbox_cells"] += int(kill.sum())
    if _rooms is not None:
        blocking = ((e["edifice_flag"] & 3) > 0) | rock
        for c, n in _rooms.assign(e, cat, blocking, e["valid"]).items():
            stats[f"rooms_{names[c]}"] += n
    if before is not None:
        stats["rock_standing_cells"] += int(rock.sum())
        rock = rock | before
        stats["obstacle_cells"] += int(rock.sum())
    struct = np.isin(cat, cats.structure_ids())
    building = e["building"]
    if ship is not None:
        struct &= ~ship
        building = np.where(ship, 0, building)
    allowed = {extract.CLASSES.index(c) for c in cfg["building_classes"]}
    bclass = e["building_class"]
    disallowed_building = np.isin(building, [i for i, c in enumerate(bclass) if i and c not in allowed])

    # Structure components and which are disallowed; bboxes for the "cut" test.
    comp, n = ndimage.label(struct | (building > 0), K8)
    comp_bad_class = np.zeros(n + 1, bool)
    comp_bad_class[np.unique(comp[disallowed_building])] = True
    comp_bad_class[0] = False
    boxes = ndimage.find_objects(comp)
    # Structure component of each building (any of its cells; a building lies within one component).
    b_comp = np.zeros(len(bclass), np.int32)
    for b in range(1, len(bclass)):
        cells = comp[building == b]
        b_comp[b] = cells[0] if len(cells) else 0

    pad = lambda a, v: np.pad(a, P, constant_values=v)
    catp, structp, compp, buildp = pad(cat, 0), pad(struct, False), pad(comp, 0), pad(building, 0)
    validp = pad(e["valid"], True)
    capturedp = pad(np.ones(e["valid"].shape, bool), False)     # inside the blueprint's captured rectangle
    H = int(e["valid"].any(1).nonzero()[0].max()) + 1 if e["valid"].any() else 0
    if H < e["valid"].shape[0]:            # truncated: nothing above the cut is known
        validp[P + H:, :] = False
    mountp = pad(e["mountain"], False)
    if cfg.get("stretch_rock") and H > 0:
        # beyond the captured rectangle nothing is known; carry the last captured row / column of rock outward
        # (a base captured against a cliff or the map's rock edge stays against it)
        rockp = np.pad(rock[:H], ((P, P + rock.shape[0] - H), (P, P)), mode="edge")
        if H < rock.shape[0]:
            rockp[P + H:, :] = False
    else:
        rockp = pad(rock, False)
    # out of the loss: obstacle cells with nothing built on them (without an obstacle section: all rock, as before)
    freep = rockp & (catp == empty_id) if before is not None else rockp
    dropp = np.zeros(validp.shape, bool)              # out of the loss: ships, killbox regions
    if ship is not None:
        dropp |= pad(ship, False)
    killp = pad(kill, False) if kill is not None else np.zeros(validp.shape, bool)
    dropp |= killp
    ex = cfg.get("exposure")
    if ex:
        ex = dict(ex, stretch=bool(cfg.get("stretch_rock")))
        room_ids = [cats.ids[c] for c in cats.ids if c not in ("empty", "floor") and cats.ids[c] not in cats.structure_ids()
                    and c not in ("cover", "trap", "turret")]
        base = (struct | np.isin(cat, room_ids)) & ~nat
        if ship is not None:
            base &= ~ship
        basep = pad(base, False)
        insidep = pad(e["valid"].astype(bool), False)
        if H < e["valid"].shape[0]:
            insidep[P + H:, :] = False
        # outside the capture: unknown where the base reaches within `edge` cells of it (spread `strip` cells out),
        # and above a cut download
        Hs, Xs = base.shape
        edge, st = ex.get("edge", 4), ex.get("strip", 32)
        edgep = np.zeros(basep.shape, bool)
        nb = base.any(1)
        for rows, cols, sl in ((slice(max(H - edge, 0), H), None, "N"), (slice(0, edge), None, "S"),
                               (None, slice(Xs - edge, Xs), "E"), (None, slice(0, edge), "W")):
            if sl in "NS":
                hit = base[rows].any(0)                       # columns where base reaches that edge
                hit = ndimage.binary_dilation(hit, iterations=st) if hit.any() else hit
                band = slice(P + H, P + H + st) if sl == "N" else slice(P - st, P)
                edgep[band, P:P + Xs] |= hit[None, :]
            else:
                hit = base[:H, cols].any(1)
                hit = ndimage.binary_dilation(hit, iterations=st) if hit.any() else hit
                band = slice(P + Xs, P + Xs + st) if sl == "E" else slice(P - st, P)
                edgep[P:P + H, band] |= hit[:, None]
        if H < Hs:
            edgep[P + H:, :] = True

    Z, X, invalid = window_sums(~validp, W, cfg["stride"])
    _, _, mountain = window_sums(mountp, W, cfg["stride"])
    _, _, structure = window_sums(structp, W, cfg["stride"])
    _, _, rock_cells = window_sums(freep, W, cfg["stride"])     # unbuilt obstacle: dug rooms don't count as rock
    stats["candidates"] += Z.size
    ok = invalid == 0
    stats["rejected_invalid"] += int((~ok).sum())
    ok2 = ok & (cfg["allow_mountain"] or (mountain == 0)) & (rock_cells <= cfg["max_rock_fraction"] * W * W)
    stats["rejected_mountain"] += int((ok & ~ok2).sum())
    ok3 = ok2 & (structure >= cfg["min_structure_cells"])
    stats["rejected_little_structure"] += int((ok2 & ~ok3).sum())
    max_out = cfg.get("max_outside_fraction")
    if max_out is not None:
        _, _, captured = window_sums(capturedp, W, cfg["stride"])
        ok4 = ok3 & (captured >= (1 - max_out) * W * W)
        stats["rejected_beyond_blueprint"] += int((ok3 & ~ok4).sum())
        ok3 = ok4

    picks = []
    keep_cut = bool(ex and ex.get("keep_cut_on_base"))
    for z, x in zip(Z[ok3], X[ok3]):
        cw = compp[z:z + W, x:x + W]
        ids = np.unique(cw)
        ids = ids[ids > 0]
        bad = []
        quarters = exposed_sides(ex, basep, insidep, rockp, edgep, z, x, W, 0, parts=4) if keep_cut else None
        for i in ids:
            bz, bx = boxes[i - 1]
            # Component box in padded coords; cut if any part lies outside the window (N, E, S, W).
            cut = (bz.stop + P > z + W, bx.stop + P > x + W, bz.start + P < z, bx.start + P < x)
            if comp_bad_class[i]:
                bad.append(i)
            elif any(cut):
                # a piece cut only by sides with more base beyond (label 0) is a building continuing into the base:
                # kept in the loss when keep_cut_on_base; cut by an exposed / unknown / blocked side it is masked
                if keep_cut and all(quarters[k][q] == 0 for k in range(4) if cut[k]
                                    for q in edge_quarters(cw == i, k, W)):
                    stats["cut_kept_on_base"] += 1
                else:
                    bad.append(i)
        if bad and cfg["edge_policy"] == "reject":
            stats["rejected_cut_or_class"] += 1
            continue
        loss = ~freep[z:z + W, x:x + W] & ~dropp[z:z + W, x:x + W]
        if bad:
            m = np.isin(cw, bad)
            if cfg["mask_grow"]:
                m = ndimage.binary_dilation(m, K8, iterations=cfg["mask_grow"])
            loss &= ~m
        usable = int((structp[z:z + W, x:x + W] & loss).sum())
        masked = 1 - (loss | freep[z:z + W, x:x + W]).mean()    # rock doesn't count as masked
        if usable < cfg["min_structure_cells"] or masked > cfg["max_masked_fraction"]:
            stats["rejected_masked_too_much"] += 1
            continue
        # Complete buildings: enclosed buildings (segment.classify) of an allowed class whose
        # structure component lies entirely inside the window.
        good_comps = set(ids.tolist()) - set(bad)
        complete = sum(1 for b in np.unique(buildp[z:z + W, x:x + W]) if b and b_comp[b] in good_comps)
        if complete < cfg["min_complete_buildings"]:
            stats["rejected_no_complete_building"] += 1
            continue
        picks.append((usable, int(z), int(x), loss))

    # Greedy de-duplication, best (most usable structure) first.
    picks.sort(key=lambda p: -p[0])
    chosen = []
    for usable, z, x, loss in picks:
        if any((W - abs(z - cz)) * (W - abs(x - cx)) > cfg["max_overlap"] * W * W
               for _, cz, cx, _ in chosen if abs(z - cz) < W and abs(x - cx) < W):
            stats["rejected_overlap"] += 1
            continue
        chosen.append((usable, z, x, loss))
    whole = [0] * len(chosen)
    wb = cfg.get("whole_base")
    if wb:
        extra = whole_window(cfg, wb, comp, boxes, comp_bad_class, set(b_comp[1:].tolist()), catp, compp, structp,
                             validp, rockp, e, H, path, stats, dropp, freep)
        if extra is not None:
            (z0, z1), (x0, x1) = extra["contains"]
            for k, (_, z, x, _) in enumerate(chosen):
                if z0 <= z <= z1 and x0 <= x <= x1:
                    whole[k] = 1
            if any(whole):
                stats["whole_from_slices"] += 1
            elif extra["window"] is not None:
                chosen.append(extra["window"])
                whole.append(1)
                stats["whole_added"] += 1
            else:
                stats["whole_rejected_window"] += 1
    stats["windows"] += len(chosen)
    stats["windows_whole"] += sum(whole)
    stats["windows_with_mask"] += sum(1 for _, z, x, loss in chosen if not (loss | freep[z:z + W, x:x + W]).all())
    stats["windows_with_rock"] += sum(1 for _, z, x, _ in chosen if rockp[z:z + W, x:x + W].any())
    out = []
    for (_, z, x, loss), w in zip(chosen, whole):
        sides = exposed_sides(ex, basep, insidep, rockp, edgep, z, x, W, w) if ex else [2] * 4
        quarters = (exposed_sides(ex, basep, insidep, rockp, edgep, z, x, W, w, parts=4) if ex
                    else [[2] * 4 for _ in SIDES])
        stats["sides_mixed_quarters"] += sum(len(set(q)) > 1 for q in quarters)
        if w and keep_cut and (~loss & ~freep[z:z + W, x:x + W]).any():
            # whole-base slices are exposed all round, so pieces kept for a "base" side are masked again
            cw = compp[z:z + W, x:x + W]
            for i in np.unique(cw[loss & structp[z:z + W, x:x + W]]):
                if i == 0:
                    continue
                bz, bx = boxes[i - 1]
                if bz.start + P < z or bz.stop + P > z + W or bx.start + P < x or bx.stop + P > x + W:
                    m = cw == i
                    if cfg["mask_grow"]:
                        m = ndimage.binary_dilation(m, K8, iterations=cfg["mask_grow"])
                    loss = loss & ~m
        kb = int(killp[z:z + W, x:x + W].any())
        stats["windows_killbox"] += kb
        stats["windows_ship"] += int(ship is not None and dropp[z:z + W, x:x + W].any() and not kb)
        for s, v in zip(SIDES, sides):
            stats[f"side_{s}_{SIDE_LABELS[v]}"] += 1
        out.append((catp[z:z + W, x:x + W].copy(), loss, rockp[z:z + W, x:x + W].astype(np.uint8), z - P, x - P, w,
                    sides, kb, quarters, known))
    stats["windows_terrain_known"] += known * len(out)
    return sid, out, stats


def whole_window(cfg, wb, comp, boxes, comp_bad_class, with_building, catp, compp, structp, validp, rockp, e, H, path,
                 stats, dropp, freep=None):
    """The whole base of a snapshot, if it fits (module docstring, step 6). Returns None, or {"contains": ((z0, z1),
    (x0, x1)) = the padded window corners that hold it with the margin, "window": (usable, z, x, loss) or None}."""
    W, P, margin = cfg["window"], cfg["window"], wb.get("margin", 2)
    sizes = np.bincount(comp.ravel())
    core = [i for i in range(1, len(sizes)) if sizes[i] >= wb.get("min_component", 12) and i in with_building]
    if not core:
        stats["whole_no_base"] += 1
        return None
    if any(comp_bad_class[i] for i in core):
        stats["whole_bad_class"] += 1
        return None
    zmin = min(boxes[i - 1][0].start for i in core)
    zmax = max(boxes[i - 1][0].stop for i in core)     # exclusive
    xmin = min(boxes[i - 1][1].start for i in core)
    xmax = max(boxes[i - 1][1].stop for i in core)
    if max(zmax - zmin, xmax - xmin) > W - 2 * margin:
        stats["whole_too_big"] += 1
        return None
    truncated = H < e["valid"].shape[0]
    if truncated and zmax > H - wb.get("cut_margin", 8):
        stats["whole_near_cut"] += 1
        return None
    # padded window corners holding [zmin, zmax) x [xmin, xmax) with the margin
    z0, z1 = zmax + margin - W + P, zmin - margin + P
    x0, x1 = xmax + margin - W + P, xmin - margin + P
    if truncated:
        z1 = min(z1, P + H - W)
    if z0 > z1 or x0 > x1:
        stats["whole_no_room"] += 1
        return None
    rng = np.random.default_rng(zlib.crc32(os.path.basename(path).encode()))
    z, x = int(rng.integers(z0, z1 + 1)), int(rng.integers(x0, x1 + 1))
    result = {"contains": ((z0, z1), (x0, x1)), "window": None}
    if not validp[z:z + W, x:x + W].all() or (rockp if freep is None else freep)[z:z + W, x:x + W].sum() > cfg["max_rock_fraction"] * W * W:
        return result
    cw = compp[z:z + W, x:x + W]
    bad = []
    for i in np.unique(cw):
        if i == 0:
            continue
        bz, bx = boxes[i - 1]
        if (bz.start + P < z or bz.stop + P > z + W or bx.start + P < x or bx.stop + P > x + W or comp_bad_class[i]):
            bad.append(i)
    loss = ~(rockp if freep is None else freep)[z:z + W, x:x + W] & ~dropp[z:z + W, x:x + W]
    if bad:
        m = np.isin(cw, bad)
        if cfg["mask_grow"]:
            m = ndimage.binary_dilation(m, K8, iterations=cfg["mask_grow"])
        loss &= ~m
    usable = int((structp[z:z + W, x:x + W] & loss).sum())
    if usable < cfg["min_structure_cells"]:
        return result
    max_out = cfg.get("max_outside_fraction")
    if max_out is not None:
        H0, W0 = e["valid"].shape
        inside = max(0, min(z + W, P + H0) - max(z, P)) * max(0, min(x + W, P + W0) - max(x, P))
        if inside < (1 - max_out) * W * W:
            stats["whole_beyond_blueprint"] += 1
            return result
    result["window"] = (usable, z, x, loss)
    return result


def code_version():
    h = hashlib.sha1()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


def snapshot_filter(sids, f):
    """Keep snapshots whose row in the wealth table (the in-game "Blueprint wealth and defs" action) passes every
    limit. unknown share = things whose def isn't loaded / all things; the action already leaves out hidden pipes
    and conduits and counts modded walls as walls. Snapshots with no row are dropped."""
    import csv
    rows = {}
    with open(os.path.join(HERE, "..", f.get("table", "data/blueprint_wealth.csv")), encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows[r["name"]] = r
    kept, dropped = [], collections.Counter()
    for s in sids:
        r = rows.get(s)
        if r is None:
            dropped["no wealth row"] += 1
            continue
        things = int(r["buildings"]) + int(r["items"]) + int(r["unknownThings"])
        if float(r["rowsKept"]) < f.get("min_rows_kept", 0):
            dropped["rows kept"] += 1
        elif int(r["unknownThings"]) > f.get("max_unknown_share", 1) * max(things, 1):
            dropped["unknown defs"] += 1
        elif int(r["buildings"]) < f.get("min_buildings", 0):
            dropped["buildings"] += 1
        else:
            kept.append(s)
    return kept, dict(dropped)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--extract", default=os.path.join(HERE, "..", "data", "extract"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0, help="first N snapshots (a quick look; not a training set)")
    ap.add_argument("--sample", type=int, default=0, help="N random snapshots (a quick look; not a training set)")
    ap.add_argument("--with-verified", action="store_true",
                    help="with --sample: also every snapshot of the obstacle section's verified list")
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(args.config, encoding="utf-8")))
    out = args.out or os.path.join(HERE, "..", "data", "sets", cfg["name"])
    os.makedirs(out, exist_ok=True)
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    index = json.load(open(os.path.join(args.extract, "index.json"), encoding="utf-8"))
    sids = sorted(s for s, m in index.items() if "error" not in m)
    dropped = {}
    if cfg.get("snapshot_filter"):
        sids, dropped = snapshot_filter(sids, cfg["snapshot_filter"])
        print(f"snapshot filter: {len(sids)} kept, dropped {dropped}")
    gs = cfg.get("gravship")
    if gs:
        import csv
        with open(os.path.join(HERE, "..", gs["table"]), encoding="utf-8", newline="") as fh:
            gone = {r["sid"] for r in csv.DictReader(fh) if r["site"] in gs.get("drop", [])}
        n0 = len(sids)
        sids = [s for s in sids if s not in gone]
        dropped["gravship " + "/".join(gs.get("drop", []))] = n0 - len(sids)
        print(f"gravship: dropped {n0 - len(sids)} ({', '.join(gs.get('drop', []))}), {len(sids)} kept")
    if args.sample:
        import random
        pick = set(random.Random(cfg["seed"]).sample(sids, min(args.sample, len(sids))))
        if args.with_verified and cfg.get("obstacle"):
            vf = os.path.join(HERE, "..", cfg["obstacle"].get("verified", "data/terrain_verified.txt"))
            pick |= set(l.strip() for l in open(vf, encoding="utf-8")) & set(sids)
        sids = sorted(pick)
    if args.limit:
        sids = sids[:args.limit]
    paths = [os.path.join(args.extract, s + ".npz") for s in sids]
    sidx = {s: i for i, s in enumerate(sids)}

    val_frac = cfg["split"]["val"]
    def is_val(sid):
        m = index[sid]
        key = f"{m.get('seed')}|{m.get('tile')}|{m.get('game_id')}|{cfg['seed']}"
        return zlib.crc32(key.encode()) % 10000 < val_frac * 10000

    sets = {"train": collections.defaultdict(list), "val": collections.defaultdict(list)}
    stats = collections.Counter()
    biomes = {"train": collections.Counter(), "val": collections.Counter()}
    with multiprocessing.Pool(args.workers, _init, (cfg, vocab)) as pool:
        for sid, wins, st in pool.imap_unordered(windows_for, paths, chunksize=8):
            stats.update(st)
            stats["snapshots_with_windows"] += bool(wins)
            split = "val" if is_val(sid) else "train"
            for cells, loss, cond, z, x, whole, sides, kb, quarters, known in wins:
                s = sets[split]
                s["cells"].append(cells)
                s["loss_mask"].append(loss)
                s["cond"].append(cond)
                s["source"].append((sidx[sid], z, x))
                s["whole"].append(whole)
                s["exposed"].append(sides)
                s["killbox"].append(kb)
                s["exposed_q"].append(quarters)
                s["terrain_known"].append(known)
            biomes[split][index[sid].get("biome")] += len(wins)

    counts = {}
    W = cfg["window"]
    for split, s in sets.items():
        n = len(s["cells"])
        cells = np.array(s["cells"], np.uint8).reshape(n, W, W)
        loss = np.array(s["loss_mask"], bool).reshape(n, W, W)
        cond = np.array(s["cond"], np.uint8).reshape(n, W, W)
        whole = np.array(s["whole"], np.uint8).reshape(n)
        extra = {}
        if cfg.get("exposure") or cfg.get("killbox"):
            extra = dict(exposed=np.array(s["exposed"], np.uint8).reshape(n, 4),
                         killbox=np.array(s["killbox"], np.uint8).reshape(n),
                         exposed_q=np.array(s["exposed_q"], np.uint8).reshape(n, 4, 4))
        if cfg.get("obstacle"):
            extra["terrain_known"] = np.array(s["terrain_known"], np.uint8).reshape(n)
        np.savez_compressed(os.path.join(out, split + ".npz"), cells=cells, loss_mask=loss, cond=cond,
                            source=np.array(s["source"], np.int32).reshape(n, 3), whole=whole, **extra)
        hist = np.bincount(cells[loss].ravel(), minlength=max(c["id"] for c in cfg["categories"]) + 1)
        counts[split] = {"windows": n, "whole_windows": int(whole.sum()), "category_cells_in_loss": hist.tolist(),
                         "masked_fraction": float(1 - (loss | (cond > 0)).mean()) if n else 0.0,
                         "rock_fraction": float((cond == 1).mean()) if n else 0.0,
                         "biomes": dict(biomes[split].most_common())}
    manifest = {"config": cfg, "code_version": code_version(), "extract_version": extract.EXTRACT_VERSION,
                "snapshots": sids, "snapshots_dropped": dropped, "filter_counts": dict(stats), "splits": counts}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({"filter_counts": dict(stats),
                      "splits": {k: {kk: vv for kk, vv in v.items() if kk != "biomes"} for k, v in counts.items()}},
                     indent=1))


if __name__ == "__main__":
    main()
