"""Room counts per type for a window: the v7 "rooms" input (the room list a settlement brief asks for).

A room is what the game's RoomPlanner can give a type to (Source/LayoutGrid.cs Rooms, Source/RoomPlanner.cs): a
4-connected region of cells that are not wall, door, wall-mounted, embrasure or rock (cond 1), not touching the window
edge, of MIN_AREA to MAX_AREA cells. Its type is its most common room-type cell (ties: the lower id, as in C#);
regions without one don't count.

Counts are capped at `cap` ("cap or more"); value cap + 1 = unknown.

Usage: python -I train/rooms.py <set dir> [--cap 7]   writes <set>/rooms.npz (train, val: uint8 [N, R]; types;
       train_source / val_source to tie it to the cut of the set)
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage

MIN_AREA, MAX_AREA = 4, 150
BARRIERS = ("wall", "door", "wall_mounted", "embrasure")
NOT_ROOMS = {"empty", "wall", "door", "floor", "bridge", "fence", "wall_mounted", "embrasure", "cover", "trap", "turret"}


def room_types(names):
    """Room-type category ids in id order, from {id: name}."""
    return [i for i in sorted(names) if names[i] not in NOT_ROOMS]


def counts(cells, cond, names, types=None):
    """(N, R) int counts of rooms per type for (N, W, W) cells and cond (cond None: no rock)."""
    ids = {v: k for k, v in names.items()}
    barrier = [ids[n] for n in BARRIERS if n in ids]
    empty = ids.get("empty", 0)
    types = room_types(names) if types is None else types
    col = {t: j for j, t in enumerate(types)}
    lut = np.full(max(names) + 2, -1, np.int64)
    for t, j in col.items():
        lut[t] = j
    out = np.zeros((len(cells), len(types)), np.int64)
    for n, c in enumerate(cells):
        open_ = ~np.isin(c, barrier)
        if cond is not None:
            open_ &= ~((cond[n] == 1) & (c == empty))      # v8: dug cells on the obstacle layer are rooms
        lab, k = ndimage.label(open_)
        if k == 0:
            continue
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        area = np.bincount(lab.ravel(), minlength=k + 1)
        t = lut[c.ravel()]
        sel = t >= 0
        # per region and type: cell count
        hist = np.zeros((k + 1, len(types)), np.int64)
        np.add.at(hist, (lab.ravel()[sel], t[sel]), 1)
        ok = (area >= MIN_AREA) & (area <= MAX_AREA) & (hist.sum(1) > 0)
        ok[0] = False
        ok[edge] = False
        for r in np.nonzero(ok)[0]:
            out[n, int(np.argmax(hist[r]))] += 1    # argmax takes the first max: the lower id
    return out


def main():
    set_dir = sys.argv[1]
    cap = int(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 7
    man = json.load(open(os.path.join(set_dir, "manifest.json"), encoding="utf-8"))
    names = {c["id"]: c["name"] for c in man["config"]["categories"]}
    types = room_types(names)
    res = {"types": np.array([names[t] for t in types]), "cap": cap}
    for split in ("train", "val"):
        d = np.load(os.path.join(set_dir, split + ".npz"))
        cells, cond = d["cells"], d["cond"]
        n = len(cells)
        out = np.zeros((n, len(types)), np.uint8)
        for a in range(0, n, 5000):
            out[a:a + 5000] = np.minimum(counts(cells[a:a + 5000], cond[a:a + 5000], names, types), cap)
            print(f"{split} {min(a + 5000, n)}/{n}", flush=True)
        res[split] = out
        res[split + "_source"] = d["source"]
        whole = d["whole"] == 1
        print(f"{split}: rooms per window {out.sum(1).mean():.2f} (whole bases {out[whole].sum(1).mean():.2f}); per type "
              + ", ".join(f"{names[t]} {out[:, j].mean():.2f}" for j, t in enumerate(types)), flush=True)
    np.savez_compressed(os.path.join(set_dir, "rooms.npz"), **res)
    print("wrote", os.path.join(set_dir, "rooms.npz"))


if __name__ == "__main__":
    main()
