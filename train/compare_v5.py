"""A model against an older one (default v5 against v4; --v4 old, --v5 new), and what the new inputs do: picture sheets, measures, an HTML report.

Every condition is sampled with the same seeds (one torch generator per batch of 64, seeded the same), so column k of
row r differs from column j only by the inputs. All samples: whole base, density unknown, no rock.
  - quality: v4, then v5 quality 0..3 and unknown, edges all exposed;
  - edges: v5 quality 3 with edges none, all exposed, all unknown, all blocked, east blocked (the rest exposed);
  - real: whole-base val windows per quality bucket (the measures' targets).
Measures (train/metrics.py, plus walled area: cells of spaces closed by walls / doors, 4..2,500 cells, not touching
the window edge, as a rough tools/window_quality.py walled area) per condition; per side, the structure share in the
outer 8 cells (the edge band), to see whether blocked sides stay empty.

Usage (WSL, GPU): bash tools/run_wsl_gpu.sh runs/compare_v5.log '~/venvs/dm/bin/python' -u train/compare_v5.py
  [--v4 runs/v4_mdm/ckpt_best.pt] [--v5 runs/v5_mdm/ckpt_best.pt] [--n 256] [--out docs/history/v5_mdm/2026-11-25_v5_vs_v4]
"""
import argparse
import html
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import diffusion  # noqa: E402
import metrics  # noqa: E402
import model as model_lib  # noqa: E402
import render  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BATCH = 64          # ROCm: big no-grad batches at 64x64 crawl
SHOW = ("rooms_per_window", "room_area_median", "walled_area", "structure", "door_valid", "rooms_with_door",
        "stray_wall", "edge_structure", "floor_enclosed")
SIDES = "NESW"


def load(path, dev):
    state = torch.load(path, map_location=dev, weights_only=False)
    net = model_lib.build(state["cfg"], state["num_classes"]).to(dev)
    net.load_state_dict(state["ema"])
    net.eval()
    return net, state


def edge_grid(labels, W, band):
    """(W, W) edge input from 16 labels (side * 4 + quarter) or None (all 0)."""
    if labels is None:
        return np.zeros((W, W), np.int64)
    idx = data.edge_index(W, band)
    lab = np.concatenate([np.asarray(labels, np.int64) + 1, [0]])
    return lab[idx]


def uniform(label):
    return [label] * 16


def east_blocked():
    q = [1] * 16
    q[4:8] = [3] * 4
    return q


@torch.no_grad()
def run(net, state, n, dev, quality=None, edge=None):
    cfg, C = state["cfg"], state["num_classes"]
    W = cfg.get("window") or 64
    out = []
    for b in range(0, n, BATCH):
        k = min(BATCH, n - b)
        gen = torch.Generator(device=dev).manual_seed(1000 + b)
        whole = torch.ones(k, dtype=torch.long, device=dev) if cfg.get("whole_input") else None
        e = q = None
        if cfg.get("edge_input"):
            e = torch.from_numpy(np.stack([edge_grid(edge, W, cfg["edge_input"])] * k)).to(dev)
        if cfg.get("quality_buckets"):
            qv = cfg["quality_buckets"] if quality is None else quality
            q = torch.full((k,), qv, dtype=torch.long, device=dev)
        x = diffusion.sample(net, k, (W, W), C, steps=16, temperature=1.0, conf_noise=4.5, generator=gen, device=dev,
                             whole=whole, edge=e, quality=q)
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def walled(cells, struct_ids):
    """Per window: cells of 4-connected non-structure spaces of 4..2,500 cells that don't touch the window edge."""
    out = []
    for c in cells:
        lab, k = ndimage.label(~np.isin(c, struct_ids))
        size = np.bincount(lab.ravel(), minlength=k + 1)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        good = (size >= 4) & (size <= 2500)
        good[0] = False
        good[edge] = False
        out.append(int(size[good].sum()))
    return np.array(out)


def measure(cells, names):
    ids = {v: k for k, v in names.items()}
    struct = [ids[n] for n in ("wall", "door", "embrasure", "wall_mounted") if n in ids]
    m = metrics.compute(cells, names)
    built = np.isin(cells, struct)
    m["walled_area"] = float(np.median(walled(cells, struct)))
    m["structure"] = float(built.mean())
    W = cells.shape[-1]
    bands = {"N": built[:, W - 8:, :], "E": built[:, :, W - 8:], "S": built[:, :8, :], "W": built[:, :, :8]}
    for s, v in bands.items():
        m["band_" + s] = float(v.mean())
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in m.items() if not k.startswith("freq_")}


def sheet(cols, names, path, rows=6, scale=3, gap=6, head=18):
    """cols: [(label, cells)]; row r of every column is the same seed."""
    W = cols[0][1].shape[-1]
    lut = np.array([render.COLORS.get(names.get(i, ""), (255, 0, 255)) for i in range(max(names) + 1)], np.uint8)
    tw = W * scale
    img = Image.new("RGB", (len(cols) * (tw + gap) + gap, head + rows * (tw + gap) + gap), (14, 15, 18))
    d = ImageDraw.Draw(img)
    for j, (label, cells) in enumerate(cols):
        x = gap + j * (tw + gap)
        d.text((x, 3), label, fill=(225, 225, 225))
        for r in range(rows):
            tile = lut[cells[r]][::-1].repeat(scale, 0).repeat(scale, 1)
            img.paste(Image.fromarray(tile), (x, head + gap + r * (tw + gap)))
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", default="runs/v4_mdm/ckpt_best.pt")
    ap.add_argument("--v5", default="runs/v5_mdm/ckpt_best.pt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", default="docs/history/v5_mdm/2026-11-25_v5_vs_v4")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    v4, s4 = load(args.v4, dev)
    v5, s5 = load(args.v5, dev)
    names = {int(k): v for k, v in s5["names"].items()}
    K = s5["cfg"]["quality_buckets"]

    old, new = s4["cfg"]["name"].split("_")[0], s5["cfg"]["name"].split("_")[0]
    quality = [(old, run(v4, s4, args.n, dev, K - 1, uniform(1)))]      # inputs the old model lacks are ignored
    for q in list(range(K - 1, -1, -1)) + [None]:
        quality.append((f"{new} q{q}" if q is not None else f"{new} q?", run(v5, s5, args.n, dev, q, uniform(1))))
        print(f"sampled {quality[-1][0]}", flush=True)
    edges = []
    for label, e in (("none", None), ("exposed", uniform(1)), ("unknown", uniform(2)), ("blocked", uniform(3)),
                     ("east blocked", east_blocked())):
        edges.append((f"edges {label}", run(v5, s5, args.n, dev, K - 1, e)))
        print(f"sampled {edges[-1][0]}", flush=True)

    # real whole-base val windows per quality bucket
    val = data.WindowSet(os.path.join(ROOT, s5["cfg"]["set"]), "val", "cpu")
    real = []
    keep = val.whole_np == 1
    for q in range(K - 1, -1, -1):
        sel = np.nonzero(keep & (val.quality_np == q))[0][:args.n]
        real.append((f"real q{q} ({len(sel)})", val.cells_np[sel]))

    res = {}
    for label, cells in quality + edges + real:
        res[label] = measure(cells, names)
        print(label, {k: round(res[label][k], 3) for k in SHOW}, flush=True)

    sheet(quality, names, os.path.join(args.out, "quality.png"))
    sheet(edges, names, os.path.join(args.out, "edges.png"))
    sheet([(lab.split(" (")[0], c) for lab, c in real], names, os.path.join(args.out, "real_quality.png"))
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)

    def table(labels, keys):
        h = "<tr><th></th>" + "".join(f"<th>{html.escape(k)}</th>" for k in keys) + "</tr>"
        for lab in labels:
            h += f"<tr><td>{html.escape(lab)}</td>" + "".join(f"<td>{res[lab][k]:.3f}</td>" for k in keys) + "</tr>"
        return f"<table>{h}</table>"

    bands = ["band_" + s for s in SIDES]
    page = f"""<!doctype html><meta charset="utf-8"><title>{new} vs {old}</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:20px;max-width:1400px}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;image-rendering:pixelated}}h2{{margin-top:28px}}</style>
<h1>{new} against {old}</h1>
<p>{args.n} samples per column, same seeds in every column (row r is the same seed). Whole base, density unknown, no
rock, 16 steps, no logit offsets. {new}: {s5["cfg"]["epochs"]} epochs on {s5["cfg"]["set"]}.
Walled area: median cells of closed spaces (4..2,500 cells) per window. edge_structure: structure share in the outer
cells. Real: whole-base val windows per quality bucket.</p>
<h2>Quality (edges all exposed)</h2>{table([l for l, _ in quality] + [l for l, _ in real], SHOW)}
<img src="quality.png"><h3>Real whole-base windows by quality bucket</h3><img src="real_quality.png">
<h2>Edges (quality {K - 1})</h2><p>Structure share in the outer 8 cells per side: a blocked side should stay emptier,
an exposed one should get the outer walls.</p>{table([l for l, _ in edges], SHOW[:4] + tuple(bands))}
<img src="edges.png">"""
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"done; report in {args.out}/index.html", flush=True)


if __name__ == "__main__":
    main()
