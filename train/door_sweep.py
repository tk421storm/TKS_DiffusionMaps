"""Door speckle: sample a model at quality 3 (edges exposed, whole base) with a logit offset on the door class only, and
with full logit adjustment (-a * log(class weight) on every class), against real quality-3 whole-base windows.
Same seeds in every column. Writes doors.png, metrics.json and index.html.

Usage (WSL, GPU): bash tools/run_wsl_gpu.sh runs/door_sweep.log '~/venvs/dm/bin/python' -u train/door_sweep.py
  [--ckpt runs/v5_mdm/ckpt_best.pt] [--n 256] [--out docs/history/v5_mdm/2026-11-25_door_sweep]
"""
import argparse
import html
import json
import os
import sys

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v5 as cv  # noqa: E402
import data  # noqa: E402
import diffusion  # noqa: E402

DOOR_BIAS = (0.5, 0.0, -0.25, -0.5, -1.0, -1.5)
ADJUST = (0.5, 1.0)
SHOW = ("door_share", "doors_per_room", "door_valid", "rooms_with_door", "rooms_per_window", "room_area_median",
        "walled_area", "structure", "stray_wall")


@torch.no_grad()
def run(net, state, n, dev, bias):
    cfg, C = state["cfg"], state["num_classes"]
    W = cfg.get("window") or 64
    out = []
    for b in range(0, n, cv.BATCH):
        k = min(cv.BATCH, n - b)
        gen = torch.Generator(device=dev).manual_seed(1000 + b)
        whole = torch.ones(k, dtype=torch.long, device=dev)
        e = torch.from_numpy(np.stack([cv.edge_grid(cv.uniform(1), W, cfg["edge_input"])] * k)).to(dev)
        q = torch.full((k,), 3, dtype=torch.long, device=dev)
        x = diffusion.sample(net, k, (W, W), C, steps=16, temperature=1.0, conf_noise=4.5, generator=gen, device=dev,
                             whole=whole, edge=e, quality=q, logit_bias=bias)
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def door_measures(cells, names):
    ids = {v: k for k, v in names.items()}
    door = ids["door"]
    m = cv.measure(cells, names)
    m["door_share"] = float((cells == door).mean())
    # door groups (4-connected runs count once) per room
    groups = [ndimage.label(c == door)[1] for c in cells]
    m["doors_per_room"] = float(np.sum(groups) / max(1.0, m["rooms_per_window"] * len(cells)))
    m["door_groups"] = float(np.mean(groups))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v5_mdm/ckpt_best.pt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", default="docs/history/v5_mdm/2026-11-25_door_sweep")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    net, st = cv.load(args.ckpt, dev)
    names = {int(k): v for k, v in st["names"].items()}
    door = {v: k for k, v in names.items()}["door"]
    C = st["num_classes"]
    cfg = st["cfg"]

    train = data.WindowSet(os.path.join(cv.ROOT, cfg["set"]), "train", "cpu")
    weights, _ = train.class_weights(cfg["weight_power"], cfg["weight_cap"], cfg.get("weight_power_class"))
    weights = weights.numpy()
    print("class weights:", {names[i]: round(float(w), 3) for i, w in enumerate(weights) if w > 0}, flush=True)

    cols = []
    for d in DOOR_BIAS:
        bias = torch.zeros(C, device=dev)
        bias[door] = d
        cols.append((f"door {d:+.1f}", run(net, st, args.n, dev, bias)))
        print("sampled", cols[-1][0], flush=True)
    for a in ADJUST:
        bias = torch.from_numpy(data.logit_bias(weights, a)).to(dev)
        cols.append((f"adjust {a}", run(net, st, args.n, dev, bias)))
        print("sampled", cols[-1][0], flush=True)
    val = data.WindowSet(os.path.join(cv.ROOT, cfg["set"]), "val", "cpu")
    sel = np.nonzero((val.whole_np == 1) & (val.quality_np == 3))[0][:args.n]
    cols.append((f"real q3", val.cells_np[sel]))

    res = {}
    for label, cells in cols:
        res[label] = door_measures(cells, names)
        print(label, {k: round(res[label][k], 3) for k in SHOW}, flush=True)
    cv.sheet(cols, names, os.path.join(args.out, "doors.png"))
    res["_weights"] = {names[i]: float(w) for i, w in enumerate(weights) if w > 0}
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    h = "<tr><th></th>" + "".join(f"<th>{k}</th>" for k in SHOW) + "</tr>"
    for label, _ in cols:
        h += f"<tr><td>{html.escape(label)}</td>" + "".join(f"<td>{res[label][k]:.3f}</td>" for k in SHOW) + "</tr>"
    page = f"""<!doctype html><meta charset="utf-8"><title>Door sweep</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:20px;max-width:1500px}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;image-rendering:pixelated}}</style>
<h1>Door logit sweep, {cfg["name"]} quality 3</h1><p>{args.n} samples per column, same seeds. "door x": x added to the door
logit only. "adjust a": -a*log(class weight) on every class (door weight {weights[door]:.2f}). Raw model output, no
repair. doors_per_room: 4-connected door groups per enclosed room.</p><table>{h}</table><img src="doors.png">"""
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"done; report in {args.out}/index.html", flush=True)


if __name__ == "__main__":
    main()
