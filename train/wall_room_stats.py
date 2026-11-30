"""Doubled walls and room shapes: real quality-3 whole bases against samples, raw and after the game's repair.

Usage:
  sample (WSL, GPU): bash tools/run_wsl_gpu.sh runs/wallroom.log '~/venvs/dm/bin/python' -u train/wall_room_stats.py sample
  repair (Windows):  tools/csharp_check/bin/Debug/net48/LayoutCheck.exe . --model v6_mdm repairfile runs/wallroom/<s>.bin runs/wallroom/<s>_repaired.bin
  measure (Windows): python train/wall_room_stats.py measure
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "wallroom")
SET = os.path.join(ROOT, "data", "sets", "v6_64")
N = 256
# name: (steps, temperature, conf_noise)
SETTINGS = {"steps16": (16, 1.0, 4.5), "steps32": (32, 1.0, 4.5), "steps64": (64, 1.0, 4.5),
            "temp0.8": (16, 0.8, 4.5), "noise1.5": (16, 1.0, 1.5)}


def sample():
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compare_v5 as cv
    import diffusion
    dev = torch.device("cuda")
    net, st = cv.load(os.path.join(ROOT, "runs", "v6_mdm", "ckpt_best.pt"), dev)
    C, cfg = st["num_classes"], st["cfg"]
    ids = {v: int(k) for k, v in st["names"].items()}
    bias = torch.zeros(C, device=dev)
    bias[ids["door"]] = -0.25
    for n in ("cover", "trap", "turret"):
        bias[ids[n]] = -30.0
    os.makedirs(OUT, exist_ok=True)
    edge = torch.from_numpy(np.stack([cv.edge_grid(cv.uniform(1), 64, cfg["edge_input"])] * cv.BATCH)).to(dev)
    for name, (steps, temp, noise) in SETTINGS.items():
        out = []
        for b in range(0, N, cv.BATCH):
            gen = torch.Generator(device=dev).manual_seed(1000 + b)
            ones = torch.ones(cv.BATCH, dtype=torch.long, device=dev)
            with torch.no_grad():
                x = diffusion.sample(net, cv.BATCH, (64, 64), C, steps=steps, temperature=temp, conf_noise=noise,
                                     generator=gen, device=dev, whole=ones, edge=edge, quality=ones * 3,
                                     logit_bias=bias)
            out.append(x.cpu().numpy().astype(np.uint8))
        np.concatenate(out).tofile(os.path.join(OUT, name + ".bin"))
        print("sampled", name, flush=True)
    print("done", flush=True)


def stats(cells, names):
    ids = {v: k for k, v in names.items()}
    wall_ids = [ids[n] for n in ("wall", "door", "embrasure", "wall_mounted") if n in ids]
    types = {i: n for i, n in names.items() if n not in ("empty", "wall", "door", "floor", "bridge", "fence",
             "wall_mounted", "embrasure", "cover", "trap", "turret")}
    walls = thick = double = runs = 0
    rooms, big, huge, narrow, hall, halls_in = [], [], [], 0, 0, 0
    big_types, all_types = {}, {}
    for c in cells:
        w = np.isin(c, wall_ids)
        walls += int(w.sum())
        sq = ndimage.binary_opening(w, np.ones((2, 2), bool))            # cells in a 2x2 wall block
        thick += int(sq.sum())
        long2 = ndimage.binary_opening(w, np.ones((2, 5), bool)) | ndimage.binary_opening(w, np.ones((5, 2), bool))
        double += int(long2.sum())                                      # cells in a doubled run 5+ long
        runs += bool(long2.any())
        lab, k = ndimage.label(~w)
        edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
        has_hall = False
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            if i in edge:
                continue
            m = lab[sl] == i
            a = int(m.sum())
            if a < 4 or a > 2500:
                continue
            vals = [v for v in c[sl][m] if v in types]
            t = types[max(set(vals), key=vals.count)] if vals else "(open or floor)"
            rooms.append(a)
            all_types[t] = all_types.get(t, 0) + 1
            # narrow: no 4x4 open square anywhere, and long
            if not ndimage.binary_opening(np.pad(m, 1), np.ones((4, 4), bool)).any() and max(m.shape) >= 8:
                narrow += 1
            if t == "hallway":
                hall += 1
                has_hall = True
            if a >= 100:
                big.append(a)
                big_types[t] = big_types.get(t, 0) + 1
            if a >= 200:
                huge.append(a)
        halls_in += has_hall
    n = len(cells)
    top = sorted(big_types.items(), key=lambda kv: -kv[1])[:6]
    return {
        "wall cells/base": walls / n,
        "in 2x2 blocks": thick / max(walls, 1),
        "in doubled runs 5+": double / max(walls, 1),
        "bases with a doubled run": runs / n,
        "rooms/base": len(rooms) / n,
        "rooms 100+ /base": len(big) / n,
        "rooms 200+ /base": len(huge) / n,
        "narrow long rooms/base": narrow / n,
        "hallway-typed/base": hall / n,
        "bases with a hallway": halls_in / n,
        "big room types": ", ".join(f"{t} {v / max(len(big), 1):.0%}" for t, v in top),
    }


def measure():
    man = json.load(open(os.path.join(SET, "manifest.json"), encoding="utf-8"))
    names = {c["id"]: c["name"] for c in man["config"]["categories"]}
    cols = {}
    d = np.load(os.path.join(SET, "train.npz"))
    q = np.load(os.path.join(SET, "quality.npz"))["train"]
    clean = (d["whole"] == 1) & (d["cond"] == 0).all((1, 2))
    for label, sel in (("real q3", clean & (q == 3)), ("real all", clean)):
        idx = np.nonzero(sel)[0]
        idx = idx[np.random.default_rng(0).choice(len(idx), min(len(idx), 1500), replace=False)]
        cols[label] = stats(d["cells"][idx], names)
    for name in SETTINGS:
        for suffix in ("", "_repaired"):
            p = os.path.join(OUT, name + suffix + ".bin")
            if os.path.exists(p):
                cols[name + suffix] = stats(np.fromfile(p, np.uint8).reshape(-1, 64, 64), names)
    keys = list(next(iter(cols.values())))
    for k in keys:
        print(k)
        for label, v in cols.items():
            print(f"    {label:20} {v[k] if isinstance(v[k], str) else round(v[k], 3)}")
    json.dump(cols, open(os.path.join(OUT, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    sample() if sys.argv[1] == "sample" else measure()
