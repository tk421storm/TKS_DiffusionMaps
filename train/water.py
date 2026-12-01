"""Water cells per window of a v8 set, from the in-game terrain check (data/terrain/<name>.txt: W/w water, ',' soft
ground), for windows of verified blueprints (terrain_known = 1); 0 for the rest (their water is unknown).
Used by data.WindowSet.set_repeat (water_repeat): water only comes from the true terrain, so its windows are rare.

Usage: python -I train/water.py <set dir>     writes <set>/water.npz (train, val int32 [N]; train_source, val_source)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WET = set("Ww,")


def grid(sid):
    p = os.path.join(ROOT, "data", "terrain", sid + ".txt")
    lines = [l for l in open(p, encoding="utf-8").read().split("\n")[1:] if l]
    W = max((len(l) for l in lines), default=0)
    g = np.zeros((len(lines), W), bool)
    for z, l in enumerate(lines):
        g[z, :len(l)] = [c in WET for c in l]
    return g


def main():
    set_dir = sys.argv[1]
    man = json.load(open(os.path.join(set_dir, "manifest.json"), encoding="utf-8"))
    W = man["config"]["window"]
    res = {}
    cache = {}
    for split in ("train", "val"):
        d = np.load(os.path.join(set_dir, split + ".npz"))
        known = d["terrain_known"].astype(bool)
        out = np.zeros(len(known), np.int32)
        for i in np.nonzero(known)[0]:
            si, z, x = d["source"][i]
            sid = man["snapshots"][si]
            if sid not in cache:
                cache[sid] = grid(sid)
            g = cache[sid]
            z0, x0 = max(z, 0), max(x, 0)
            out[i] = int(g[z0:max(z + W, 0), x0:max(x + W, 0)].sum())
        res[split] = out
        res[split + "_source"] = d["source"]
        print(f"{split}: {known.sum()} known windows, {(out > 0).sum()} with water, {(out >= 32).sum()} with 32+ cells")
    np.savez_compressed(os.path.join(set_dir, "water.npz"), **res)


if __name__ == "__main__":
    main()
