"""Checks on furniture grids (v5 furniture model, set from tools/furniture_set.py), generated against real rooms.

A grid holds per cell: 0 empty, an anchor token (class + rotation, the piece's position cell) or a covered token (class,
the piece's other cells). cond: 0 room, 1 wall/rock, 2 door, 3 other. Per set of rooms:
  pieces_per_room      anchors per room
  empty_rooms          share of rooms without a piece
  occupied             share of room cells holding a piece (anchor or covered)
  orphan_covered       covered cells whose 4-connected group of the same class has no anchor (a piece without a
                       position cell: the placer can't use it)
  door_blocked         doors with a room cell in front of them (4-neighbour) that holds a piece
  by_wall              share of occupied cells next to a wall or door (4-neighbour)
  class_fit            exp(mean log P(class | room type)) of the anchors, P from the training set: how typical the
                       classes are for their rooms (real rooms score about the same as a good model)
  share_<class>        share of anchors of a few common classes
METRIC_LIST: (key, title, unit) for the progress page (train/plot_run.py takes it from the metrics files).
"""
import colorsys
import zlib

import numpy as np
from scipy import ndimage

FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
SHARE_CLASSES = ["light", "storage", "chair", "bed_single", "end_table", "workbench", "climate", "table"]
METRIC_LIST = [
    ("pieces_per_room", "Pieces per room", "anchors"),
    ("empty_rooms", "Rooms without furniture", "share of rooms"),
    ("occupied", "Room cells with furniture", "share of room cells"),
    ("orphan_covered", "Covered cells without a piece", "share of covered cells"),
    ("door_blocked", "Doors blocked", "share of doors next to the room"),
    ("by_wall", "Furniture next to a wall", "share of occupied cells"),
    ("class_fit", "Classes typical for the room", "exp mean log P(class | type)"),
] + [(f"share_{c}", f"Share of {c}", "share of pieces") for c in SHARE_CLASSES]


class Tokens:
    def __init__(self, manifest):
        toks = manifest["tokens"]
        self.classes = manifest["classes"]
        self.room_types = manifest["room_types"]
        n = len(toks)
        self.kind = np.zeros(n, np.int8)                # 0 empty, 1 anchor, 2 covered
        self.cls = np.full(n, -1, np.int32)
        for t in toks:
            self.kind[t["id"]] = {"empty": 0, "anchor": 1, "covered": 2}[t["kind"]]
            if t["kind"] != "empty":
                self.cls[t["id"]] = self.classes.index(t["class"])
        self.chars = {t["id"]: t["char"] for t in toks}
        self.names = {t["id"]: t["name"] for t in toks}

    def type_class_logp(self, cells, rtype):
        """log P(class | room type) from a set of rooms (add-one smoothing)."""
        C, T = len(self.classes), len(self.room_types)
        counts = np.ones((T, C))
        a = self.kind[cells] == 1
        idx = np.nonzero(a)
        np.add.at(counts, (rtype[idx[0]], self.cls[cells[a]]), 1)
        return np.log(counts / counts.sum(1, keepdims=True))


def compute(cells, cond, rtype, tk, logp):
    n = len(cells)
    kind, cls = tk.kind[cells], tk.cls[cells]
    room = cond == 0
    anchors = kind == 1
    occ = (kind > 0) & room
    out = {}
    per_room = anchors.sum(axis=(1, 2))
    out["pieces_per_room"] = float(per_room.mean()) if n else 0.0
    out["empty_rooms"] = float((per_room == 0).mean()) if n else 0.0
    out["occupied"] = float(occ.sum() / max(1, room.sum()))

    orphan = covered_n = 0
    door_n = door_bad = 0
    wall_n = 0
    for i in range(n):
        c, k = cls[i], kind[i]
        cov = k == 2
        covered_n += int(cov.sum())
        for ci in np.unique(c[cov]):
            lab, m = ndimage.label(c == ci, FOUR)
            has_anchor = np.zeros(m + 1, bool)
            has_anchor[np.unique(lab[(k == 1) & (c == ci)])] = True
            orphan += int((cov & (c == ci) & ~has_anchor[lab]).sum())
        wd = (cond[i] == 1) | (cond[i] == 2)
        wall_n += int((occ[i] & ndimage.binary_dilation(wd, FOUR)).sum())
        door = cond[i] == 2
        if door.any():
            dl, dm = ndimage.label(door, FOUR)
            for j in range(1, dm + 1):
                near = room[i] & ndimage.binary_dilation(dl == j, FOUR)
                if near.any():
                    door_n += 1
                    door_bad += bool((near & occ[i]).any())
    out["orphan_covered"] = orphan / max(1, covered_n)
    out["door_blocked"] = door_bad / max(1, door_n)
    out["by_wall"] = wall_n / max(1, int(occ.sum()))
    a_idx = np.nonzero(anchors)
    lp = logp[rtype[a_idx[0]], cls[anchors]]
    out["class_fit"] = float(np.exp(lp.mean())) if len(lp) else 0.0
    ac = np.bincount(cls[anchors], minlength=len(tk.classes))
    for c in SHARE_CLASSES:
        if c in tk.classes:
            out[f"share_{c}"] = float(ac[tk.classes.index(c)] / max(1, ac.sum()))
    return out


def ascii_sheet(cells, cond, rtype, tk, per_row=3, gap=3):
    blocks = []
    for i in range(len(cells)):
        rows = [tk.room_types[rtype[i]].ljust(cells.shape[2])]
        for z in range(cells.shape[1] - 1, -1, -1):
            row = ""
            for x in range(cells.shape[2]):
                t = int(cells[i, z, x])
                row += tk.chars.get(t, "?") if t else ".#D "[cond[i, z, x]]
            rows.append(row)
        blocks.append(rows)
    out = []
    for i in range(0, len(blocks), per_row):
        group = blocks[i:i + per_row]
        for r in range(len(group[0])):
            line = (" " * gap).join(b[r] for b in group).rstrip()
            if line.strip(" #D"):
                out.append(line)
        out.append("")
    return "\n".join(out)


def class_colors(n):
    cols = []
    for i in range(n):
        h = (zlib.crc32(str(i).encode()) % 1000) / 1000
        cols.append(tuple(int(255 * v) for v in colorsys.hsv_to_rgb(h, 0.65, 0.9)))
    return cols


def png_sheet(cells, cond, tk, path, cols=8, scale=6, gap=3):
    from PIL import Image
    n, H, W = cells.shape
    rows = (n + cols - 1) // cols
    img = np.full((rows * (H * scale + gap) + gap, cols * (W * scale + gap) + gap, 3), 12, np.uint8)
    base = np.array([(70, 62, 52), (200, 200, 200), (230, 160, 40), (24, 24, 24)], np.uint8)
    cc = np.array(class_colors(len(tk.classes)), np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        tile = base[cond[i]].copy()
        k, cl = tk.kind[cells[i]], tk.cls[cells[i]]
        tile[k == 2] = (cc[cl[k == 2]] * 0.6).astype(np.uint8)
        tile[k == 1] = cc[cl[k == 1]]
        tile = tile[::-1].repeat(scale, 0).repeat(scale, 1)
        # anchors: a dark dot in the middle of the cell, so pieces are told apart
        y, x = gap + r * (H * scale + gap), gap + c * (W * scale + gap)
        img[y:y + H * scale, x:x + W * scale] = tile
        for z, xx in zip(*np.nonzero(k == 1)):
            yy = y + (H - 1 - z) * scale + scale // 2 - 1
            x0 = x + xx * scale + scale // 2 - 1
            img[yy:yy + 2, x0:x0 + 2] = 0
    Image.fromarray(img).save(path)
