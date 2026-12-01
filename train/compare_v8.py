"""v8 (obstacle layer: dig/bridge into rock and water, terrain_known flag) against v7r.

1. Obstacle windows, two groups of val windows with at least --min-obstacle obstacle cells (cond 1):
   verified (terrain_known = 1: true rock and water from the in-game terrain check) and rebuilt (rock rebuilt from the
   blueprint, terrain_known = 0). Each window is sampled with its own quality, edges, whole flag and room counts.
   Columns: real; v7r (obstacle fixed: it cannot dig); v8 with dig (only "unbuildable" fixed); v8 without dig
   (obstacle fixed as in v7r, to see what digging costs or adds to the layout).
   Measures: dug = share of obstacle cells built on; windows with any dig; dig depth = mean taxicab distance of dug
   cells to the nearest open (non-obstacle) cell; water windows: share of water cells built on (bridged); outside =
   share of open cells built on; the usual layout measures with the condition grid; rooms asked vs got.
2. Rock-free windows: the same 256 whole val windows and seeds as the v7r report (compare_v7r.py), own counts.
3. The brief (compare_v7r.BRIEF) at quality 3, edges exposed.

Usage (WSL, GPU): bash tools/run_wsl_gpu.sh runs/compare_v8.log '~/venvs/dm/bin/python' -u train/compare_v8.py
  [--v7 runs/v7r_mdm/ckpt_best.pt] [--v8 runs/v8_mdm/ckpt_best.pt] [--n 256] [--out docs/history/v8_mdm/2026-12-01]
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
import compare_v5 as cmp  # noqa: E402
import compare_v7r as c7  # noqa: E402
import data  # noqa: E402
import diffusion  # noqa: E402
import metrics  # noqa: E402
import render  # noqa: E402
import rooms as rooms_lib  # noqa: E402
import water as water_lib  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BATCH = 64
ROCK, WATER, DUG = np.array((88, 78, 72)), np.array((40, 80, 150)), np.array((255, 140, 40))


@torch.no_grad()
def run(net, state, n, dev, kw_all, dig=False, seed=3000):
    """kw_all: dict of per-window tensors (first dim n) passed to diffusion.sample; same seeds per batch."""
    cfg, C = state["cfg"], state["num_classes"]
    W = cfg.get("window") or 64
    empty = next(i for i, nm in state["names"].items() if nm == "empty")
    out = []
    for b in range(0, n, BATCH):
        s = slice(b, min(n, b + BATCH))
        k = s.stop - s.start
        gen = torch.Generator(device=dev).manual_seed(seed + b)
        kw = {key: v[s] for key, v in kw_all.items()}
        x = diffusion.sample(net, k, (W, W), C, steps=16, temperature=1.0, conf_noise=4.5, generator=gen, device=dev,
                             empty_id=int(empty), dig=dig, **kw)
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def water_masks(set_dir, split, pick, W):
    """(n, W, W) bool water cells (true terrain) for the picked windows; all False where terrain is unknown."""
    man = json.load(open(os.path.join(set_dir, "manifest.json"), encoding="utf-8"))
    d = np.load(os.path.join(set_dir, split + ".npz"))
    src, known = d["source"], d["terrain_known"]
    out = np.zeros((len(pick), W, W), bool)
    cache = {}
    for j, i in enumerate(pick):
        if not known[i]:
            continue
        si, z, x = src[i]
        sid = man["snapshots"][si]
        if sid not in cache:
            cache[sid] = water_lib.grid(sid)
        g = cache[sid]
        z0, x0 = max(z, 0), max(x, 0)
        part = g[z0:max(z + W, 0), x0:max(x + W, 0)]
        out[j, z0 - z:z0 - z + part.shape[0], x0 - x:x0 - x + part.shape[1]] = part
    return out


def obstacle_measures(cells, cond, water, empty):
    obst = cond == 1
    built = cells != empty
    dug = obst & built
    n_obst = obst.sum((1, 2))
    depth = []
    for i in range(len(cells)):
        if dug[i].any():
            dist = ndimage.distance_transform_cdt(obst[i], metric="taxicab")
            depth.append(dist[dug[i]].mean())
    wet = water & obst
    has_w = wet.sum((1, 2)) >= 32
    open_ = ~obst & (cond != 2)
    return {"dug": float(dug.sum() / max(1, obst.sum())),
            "dug_per_window_median": float(np.median(dug.sum((1, 2)) / np.maximum(1, n_obst))),
            "windows_with_dig": float((dug.sum((1, 2)) > 0).mean()),
            "dig_depth": float(np.mean(depth)) if depth else 0.0,
            "bridged": float((wet & built)[has_w].sum() / max(1, wet[has_w].sum())),
            "outside": float((open_ & built).sum() / max(1, open_.sum()))}


def layout(cells, cond, names):
    m = metrics.compute(cells, names, cond)
    keys = ("rooms_per_window", "room_area_median", "door_valid", "rooms_with_door", "stray_wall", "room_type_outside")
    return {k: float(m[k]) for k in keys}


def sheet(cols, cond, water, names, empty, path, rows=8, scale=3, gap=6, head=18):
    """cols: [(label, cells)]; obstacle drawn under empty cells (water blue, rock brown), dug cells tinted orange."""
    W = cols[0][1].shape[-1]
    lut = np.array([render.COLORS.get(names.get(i, ""), (255, 0, 255)) for i in range(max(names) + 1)], np.uint8)
    tw = W * scale
    img = Image.new("RGB", (len(cols) * (tw + gap) + gap, head + rows * (tw + gap) + gap), (14, 15, 18))
    d = ImageDraw.Draw(img)
    for j, (label, cells) in enumerate(cols):
        x = gap + j * (tw + gap)
        d.text((x, 3), label, fill=(225, 225, 225))
        for r in range(min(rows, len(cells))):
            c = cells[r]
            t = lut[c].astype(float)
            obst = cond[r] == 1
            free = c == empty
            t[obst & free & ~water[r]] = ROCK
            t[obst & free & water[r]] = WATER
            t[obst & ~free] = 0.6 * t[obst & ~free] + 0.4 * DUG
            tile = t.astype(np.uint8)[::-1].repeat(scale, 0).repeat(scale, 1)
            img.paste(Image.fromarray(tile), (x, head + gap + r * (tw + gap)))
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", default="runs/v7r_mdm/ckpt_best.pt")
    ap.add_argument("--v8", default="runs/v8_mdm/ckpt_best.pt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--min-obstacle", type=int, default=200)
    ap.add_argument("--out", default="docs/history/v8_mdm/2026-12-01")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    v7, s7 = cmp.load(args.v7, dev)
    v8, s8 = cmp.load(args.v8, dev)
    cfg = s8["cfg"]
    names = {int(k): v for k, v in s8["names"].items()}
    empty = next(i for i, nm in names.items() if nm == "empty")
    cap = int(cfg["room_cap"])
    types = cfg["room_type_names"]
    set_dir = os.path.join(ROOT, cfg["set"])
    W = cfg.get("window") or 64

    val = data.WindowSet(set_dir, "val", dev)
    val.set_rooms(cap)
    val.set_quality(cfg["quality_buckets"])
    val.set_edge(cfg["edge_input"])
    obst_n = (val.cond_np == 1).sum((1, 2))
    rng = np.random.default_rng(8)

    # 1. obstacle windows
    groups, report = {}, {}
    for gname, known_v in (("verified", 1), ("rebuilt", 0)):
        pick = np.nonzero((val.known_np == known_v) & (obst_n >= args.min_obstacle))[0]
        pick = np.sort(pick[rng.permutation(len(pick))[:args.n]])
        n = len(pick)
        idx = torch.from_numpy(pick).to(dev)
        kw = dict(cond=val.cond[idx].long(), whole=val.whole[idx].long(), edge=val.edge_grid(idx),
                  quality=val.quality[idx], rooms=val.rooms[idx])
        kw8 = dict(kw, known=val.known[idx].long())
        cond = val.cond_np[pick]
        water = water_masks(set_dir, "val", pick, W)
        asked = val.rooms[idx].cpu().numpy()
        cols = [("real", val.cells_np[pick]),
                ("v7r", run(v7, s7, n, dev, kw)),
                ("v8 dig", run(v8, s8, n, dev, kw8, dig=True)),
                ("v8 no dig", run(v8, s8, n, dev, kw8, dig=False))]
        res = {}
        for label, cells in cols:
            got = rooms_lib.counts(cells, cond, names).clip(max=cap)
            err = np.abs(got - asked)
            res[label] = dict(obstacle_measures(cells, cond, water, empty), **layout(cells, cond, names),
                              rooms_error=float(err.sum(1).mean()), rooms_got=float(got.sum(1).mean()),
                              rooms_asked=float(asked.sum(1).mean()))
            print(gname, label, {k: round(v, 3) for k, v in res[label].items()}, flush=True)
        n_water = int(((water & (cond == 1)).sum((1, 2)) >= 32).sum())
        report[gname] = {"n": n, "water_windows": n_water, "results": res}
        # picture: water windows first in the verified group
        order = np.argsort(-((water & (cond == 1)).sum((1, 2)) >= 32).astype(int), kind="stable")[:8]
        if gname == "verified":
            wet_first = order
            sheet([(lab, c[wet_first]) for lab, c in cols], cond[wet_first], water[wet_first], names, empty,
                  os.path.join(args.out, "verified_water.png"))
            rest = rng.permutation(n)[:8]
            sheet([(lab, c[rest]) for lab, c in cols], cond[rest], water[rest], names, empty,
                  os.path.join(args.out, "verified.png"))
        else:
            rest = rng.permutation(n)[:8]
            sheet([(lab, c[rest]) for lab, c in cols], cond[rest], water[rest], names, empty,
                  os.path.join(args.out, "rebuilt.png"))

    # 2. rock-free windows, same picks and seeds as the v7r report
    pick = np.nonzero((val.whole_np == 1) & ~(val.cond_np > 0).any(axis=(1, 2)))[0]
    pick = np.sort(pick[np.random.default_rng(5).permutation(len(pick))[:args.n]])
    n = len(pick)
    idx = torch.from_numpy(pick).to(dev)
    quality, edge, asked_t = val.quality[idx], val.edge_grid(idx), val.rooms[idx]
    asked = asked_t.cpu().numpy()
    fcols = [("real", val.cells_np[pick]),
             ("v7r", c7.run(v7, s7, n, dev, quality, edge, asked_t)),
             ("v8", c7.run(v8, s8, n, dev, quality, edge, asked_t))]
    free_res = {}
    for label, cells in fcols:
        f, _ = c7.follow(cells, asked, names, cap)
        free_res[label] = dict(f, **cmp.measure(cells, names))
        print("rock-free", label, {k: round(v, 3) for k, v in f.items()}, flush=True)
    cmp.sheet(fcols, names, os.path.join(args.out, "rockfree.png"), rows=8)

    # 3. the brief
    req = np.array([c7.BRIEF.get(t, 0) for t in types], np.int64)
    breq = torch.from_numpy(np.tile(req, (BATCH, 1))).to(dev)
    q3 = torch.full((BATCH,), cfg["quality_buckets"] - 1, dtype=torch.long, device=dev)
    exposed = torch.where(val.edge_idx < 16, 2, 0)[None].expand(BATCH, -1, -1)
    bcols = [("v7r", c7.run(v7, s7, BATCH, dev, q3, exposed, breq)), ("v8", c7.run(v8, s8, BATCH, dev, q3, exposed, breq))]
    bres = {}
    for label, cells in bcols:
        f, _ = c7.follow(cells, np.tile(req, (BATCH, 1)), names, cap)
        bres[label] = dict(f, **cmp.measure(cells, names))
        print("brief", label, {k: round(v, 3) for k, v in f.items()}, flush=True)
    cmp.sheet(bcols, names, os.path.join(args.out, "brief.png"), rows=6)

    json.dump({"obstacle": report, "rock_free": free_res, "brief": bres, "brief_request": c7.BRIEF},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=1)

    def table(r, keys):
        h = "<tr><th></th>" + "".join(f"<th>{html.escape(k)}</th>" for k in keys) + "</tr>"
        for lab, m in r.items():
            h += f"<tr><td>{html.escape(lab)}</td>" + "".join(f"<td>{m[k]:.3f}</td>" for k in keys) + "</tr>"
        return f"<table>{h}</table>"

    OBST = ("dug", "dug_per_window_median", "windows_with_dig", "dig_depth", "bridged", "outside")
    LAY = ("rooms_per_window", "room_area_median", "door_valid", "rooms_with_door", "stray_wall", "room_type_outside",
           "rooms_asked", "rooms_got", "rooms_error")
    FOLLOW = ("error", "rooms_asked", "rooms_got", "within1", "exact", "bedroom_error")
    LAYOUT = ("rooms_per_window", "room_area_median", "walled_area", "structure", "door_valid", "rooms_with_door",
              "stray_wall", "floor_enclosed")
    sec = ""
    for g, title, pics in (("verified", "Verified terrain (true rock and water)", ["verified_water.png", "verified.png"]),
                           ("rebuilt", "Rebuilt rock (terrain unknown, rock rebuilt from the blueprint)",
                            ["rebuilt.png"])):
        r = report[g]
        sec += (f"<h2>1{'a' if g == 'verified' else 'b'}. {title}: {r['n']} val windows, "
                f"{r['water_windows']} with 32+ water cells</h2>{table(r['results'], OBST)}"
                f"<h3>Layout and rooms (rooms counted with the obstacle as walls)</h3>{table(r['results'], LAY)}"
                + "".join(f'<img src="{p}">' for p in pics))
    page = f"""<!doctype html><meta charset="utf-8"><title>v8 obstacle</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:20px;max-width:1500px}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;image-rendering:pixelated;display:block;margin:8px 0}}
h2{{margin-top:28px}}</style>
<h1>v8: building into rock and water</h1>
<p>v8 = v7r fine-tuned {cfg["epochs"]} epochs on the v8 set: obstacle = rock or water as it was before the base (true
terrain for verified blueprints, rebuilt otherwise), with dig on (obstacle cells hidden and learned; built ones are
"dug"/"bridged") and the terrain_known flag. v7r keeps every obstacle cell fixed, so it can never dig.
"v8 no dig" samples v8 with the obstacle fixed. Same seeds in every column; each window has its own quality, edges,
whole flag and room counts.</p>
<p>dug = share of obstacle cells built on; dug_per_window_median = the median window's share; dig_depth = mean
distance (cells) of dug cells from open ground; bridged = share of water cells built on, in windows with 32+ water
cells; outside = share of open cells built on. Pictures: rock brown, water blue, built-on obstacle tinted orange;
row r of every column is the same window.</p>
{sec}
<h2>2. Rock-free windows ({n} whole val windows, the v7r report's windows and seeds, own room counts)</h2>
{table(free_res, FOLLOW)}<h3>Layout</h3>{table(free_res, LAYOUT)}<img src="rockfree.png">
<h2>3. The brief: {", ".join(f"{v} {k}" for k, v in c7.BRIEF.items())} (quality 3, edges exposed, {BATCH} samples)</h2>
{table(bres, FOLLOW)}<h3>Layout</h3>{table(bres, LAYOUT)}<img src="brief.png">"""
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"done; report in {args.out}/index.html", flush=True)


if __name__ == "__main__":
    main()
