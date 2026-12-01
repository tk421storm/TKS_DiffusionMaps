"""v7r (rooms input) against v6: does the model build the rooms it is asked for, and does guidance help?

1. Real windows: n whole-base, rock-free val windows, each sampled with its own quality and edges (in training's
   rooms_follow every window got quality 3, which alone asks for ~20 rooms, so its "too many rooms" was partly that).
   Columns: real, v6, v7r counts unknown, v7r with the window's counts at guidance 1 (plain), and stronger guidance
   (classifier-free: logits = unknown + g * (counts - unknown)). Same seeds in every column.
2. A brief: one fixed room list (the settlement brief's kind of request: bedrooms, kitchen, dining, storage, ...; every
   other type 0) at quality 3, edges all exposed.
Measures per column: rooms per type against the counts asked (error summed over types, totals, share within 1 per
type, bedrooms), the usual layout measures (compare_v5.measure), per-type means; picture sheets; an HTML report.

Usage (WSL, GPU): bash tools/run_wsl_gpu.sh runs/compare_v7r.log '~/venvs/dm/bin/python' -u train/compare_v7r.py
  [--v6 runs/v6_mdm/ckpt_best.pt] [--v7 runs/v7r_mdm/ckpt_best.pt] [--n 256] [--guidance 2 3 5]
  [--out docs/history/v7r_mdm/2026-11-30_rooms]
"""
import argparse
import html
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v5 as cmp  # noqa: E402
import data  # noqa: E402
import diffusion  # noqa: E402
import rooms as rooms_lib  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BATCH = 64
BRIEF = {"bedroom": 6, "dining": 1, "kitchen": 1, "storage": 2, "freezer": 1, "workshop": 1, "rec": 1, "hospital": 1}


@torch.no_grad()
def run(net, state, n, dev, quality, edge, rooms=None, g=1.0):
    """quality (n,), edge (n,W,W), rooms (n,R) or None; one generator per batch, seeded by the batch."""
    cfg, C = state["cfg"], state["num_classes"]
    W = cfg.get("window") or 64
    out = []
    for b in range(0, n, BATCH):
        s = slice(b, min(n, b + BATCH))
        k = s.stop - s.start
        gen = torch.Generator(device=dev).manual_seed(2000 + b)
        kw = dict(whole=torch.ones(k, dtype=torch.long, device=dev), edge=edge[s], quality=quality[s])
        if rooms is not None:
            kw.update(rooms=rooms[s], rooms_guidance=g)
        x = diffusion.sample(net, k, (W, W), C, steps=16, temperature=1.0, conf_noise=4.5, generator=gen, device=dev,
                             **kw)
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def follow(cells, asked, names, cap):
    got = rooms_lib.counts(cells, None, names).clip(max=cap)
    err = np.abs(got - asked)
    return {"error": float(err.sum(1).mean()), "rooms_asked": float(asked.sum(1).mean()),
            "rooms_got": float(got.sum(1).mean()), "within1": float((err <= 1).all(1).mean()),
            "bedroom_error": float(err[:, 0].mean()), "exact": float((err == 0).all(1).mean())}, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", default="runs/v6_mdm/ckpt_best.pt")
    ap.add_argument("--v7", default="runs/v7r_mdm/ckpt_best.pt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--guidance", type=float, nargs="*", default=[2.0, 3.0, 5.0])
    ap.add_argument("--out", default="docs/history/v7r_mdm/2026-11-30_rooms")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    v6, s6 = cmp.load(args.v6, dev)
    v7, s7 = cmp.load(args.v7, dev)
    cfg = s7["cfg"]
    names = {int(k): v for k, v in s7["names"].items()}
    cap = int(cfg["room_cap"])
    types = cfg["room_type_names"]

    val = data.WindowSet(os.path.join(ROOT, cfg["set"]), "val", dev)
    val.set_rooms(cap)
    val.set_quality(cfg["quality_buckets"])
    val.set_edge(cfg["edge_input"])
    pick = np.nonzero((val.whole_np == 1) & ~(val.cond_np > 0).any(axis=(1, 2)))[0]
    pick = np.sort(pick[np.random.default_rng(5).permutation(len(pick))[:args.n]])
    n = len(pick)
    idx = torch.from_numpy(pick).to(dev)
    quality, edge, asked_t = val.quality[idx], val.edge_grid(idx), val.rooms[idx]
    asked = asked_t.cpu().numpy()

    # 1. real windows
    cols = [("real", val.cells_np[pick]), ("v6", run(v6, s6, n, dev, quality, edge)),
            ("v7r unknown", run(v7, s7, n, dev, quality, edge))]
    for g in [1.0] + list(args.guidance):
        cols.append((f"v7r counts g{g:g}", run(v7, s7, n, dev, quality, edge, asked_t, g)))
        print("sampled", cols[-1][0], flush=True)
    res, per_type = {}, {}
    for label, cells in cols:
        f, got = follow(cells, asked, names, cap)
        res[label] = dict(f, **cmp.measure(cells, names))
        per_type[label] = got.mean(0)
        print(label, {k: round(v, 3) for k, v in f.items()}, flush=True)
    per_type["asked"] = asked.mean(0)

    # 2. a brief
    req = np.array([BRIEF.get(t, 0) for t in types], np.int64)
    breq = torch.from_numpy(np.tile(req, (BATCH, 1))).to(dev)
    q3 = torch.full((BATCH,), cfg["quality_buckets"] - 1, dtype=torch.long, device=dev)
    exposed = torch.where(val.edge_idx < 16, 2, 0)[None].expand(BATCH, -1, -1)
    bcols = [("v6", run(v6, s6, BATCH, dev, q3, exposed)), ("v7r unknown", run(v7, s7, BATCH, dev, q3, exposed))]
    for g in [1.0] + list(args.guidance):
        bcols.append((f"v7r brief g{g:g}", run(v7, s7, BATCH, dev, q3, exposed, breq, g)))
    bres, btype = {}, {}
    basked = np.tile(req, (BATCH, 1))
    for label, cells in bcols:
        f, got = follow(cells, basked, names, cap)
        bres[label] = dict(f, **cmp.measure(cells, names))
        btype[label] = got.mean(0)
        print("brief", label, {k: round(v, 3) for k, v in f.items()}, flush=True)
    btype["asked"] = req.astype(float)

    cmp.sheet(cols, names, os.path.join(args.out, "rooms.png"), rows=8)
    cmp.sheet(bcols, names, os.path.join(args.out, "brief.png"), rows=8)
    json.dump({"windows": res, "brief": bres, "brief_request": BRIEF, "types": types,
               "per_type": {k: v.tolist() for k, v in per_type.items()},
               "brief_per_type": {k: v.tolist() for k, v in btype.items()}},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=1)

    FOLLOW = ("error", "rooms_asked", "rooms_got", "within1", "exact", "bedroom_error")
    LAYOUT = ("rooms_per_window", "room_area_median", "walled_area", "structure", "door_valid", "rooms_with_door",
              "stray_wall", "floor_enclosed")

    def table(r, keys):
        h = "<tr><th></th>" + "".join(f"<th>{html.escape(k)}</th>" for k in keys) + "</tr>"
        for lab, m in r.items():
            h += f"<tr><td>{html.escape(lab)}</td>" + "".join(f"<td>{m[k]:.3f}</td>" for k in keys) + "</tr>"
        return f"<table>{h}</table>"

    def type_table(t):
        keys = list(t)
        h = "<tr><th>type</th>" + "".join(f"<th>{html.escape(k)}</th>" for k in keys) + "</tr>"
        for j, nm in enumerate(types):
            if max(t[k][j] for k in keys) < 0.05:
                continue
            h += f"<tr><td>{nm}</td>" + "".join(f"<td>{t[k][j]:.2f}</td>" for k in keys) + "</tr>"
        return f"<table>{h}</table>"

    brief_txt = ", ".join(f"{v} {k}" for k, v in BRIEF.items())
    page = f"""<!doctype html><meta charset="utf-8"><title>v7r rooms</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:20px;max-width:1500px}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;image-rendering:pixelated}}h2{{margin-top:28px}}</style>
<h1>v7r: building the rooms asked for</h1>
<p>v7r = v6 fine-tuned {cfg["epochs"]} epochs with the rooms input (rooms per type, capped at {cap}; 20% of windows
trained with no counts, otherwise each type unknown with 25% chance). gN = classifier-free guidance strength:
logits = unknown + N * (counts - unknown); g1 is the plain model. 16 steps, same seeds in every column.
Rooms: enclosed regions of 4..150 cells, typed by their most common room cell (train/rooms.py).
error = rooms off, summed over the {len(types)} types, per window; within1 = every type within 1; exact = all equal.</p>
<h2>1. Real windows ({n} whole-base val windows, no rock, each with its own quality and edges)</h2>
{table(res, FOLLOW)}<h3>Layout measures</h3>{table(res, LAYOUT)}
<h3>Rooms per type (mean per window)</h3>{type_table(per_type)}
<p>Row r of every column is the same window (the real one on the left).</p><img src="rooms.png">
<h2>2. A brief: {brief_txt}, every other type 0 (quality 3, edges exposed, {BATCH} samples)</h2>
{table(bres, FOLLOW)}<h3>Layout measures</h3>{table(bres, LAYOUT)}
<h3>Rooms per type (mean per sample)</h3>{type_table(btype)}
<img src="brief.png">"""
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"done; report in {args.out}/index.html", flush=True)


if __name__ == "__main__":
    main()
