"""v8 dig bias sweep: how much of the obstacle (rock, water) the model builds into at each dig_bias (added to the empty
logit on obstacle cells while sampling with dig). Same windows and seeds as compare_v8.py section 1 (verified and
rebuilt groups); picks the default for the in-game "dig bias" slider (the bias that matches the real dug share).

Usage (WSL, GPU): bash tools/run_wsl_gpu.sh runs/dig_sweep.log '~/venvs/dm/bin/python' -u train/dig_sweep.py
  [--ckpt runs/v8_mdm/ckpt_best.pt] [--bias -1 0 0.5 1 1.5 2 3] [--out docs/history/v8_mdm/2026-12-01_dig_bias]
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
import compare_v8 as c8  # noqa: E402
import data  # noqa: E402
import diffusion  # noqa: E402
import rooms as rooms_lib  # noqa: E402

ROOT = c8.ROOT


@torch.no_grad()
def run(net, state, n, dev, kw_all, bias, seed=3000):
    C = state["num_classes"]
    W = state["cfg"].get("window") or 64
    empty = int(next(i for i, nm in state["names"].items() if nm == "empty"))
    out = []
    for b in range(0, n, c8.BATCH):
        s = slice(b, min(n, b + c8.BATCH))
        gen = torch.Generator(device=dev).manual_seed(seed + b)
        kw = {key: v[s] for key, v in kw_all.items()}
        x = diffusion.sample(net, s.stop - s.start, (W, W), C, steps=16, temperature=1.0, conf_noise=4.5,
                             generator=gen, device=dev, empty_id=empty, dig=True, dig_bias=bias, **kw)
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v8_mdm/ckpt_best.pt")
    ap.add_argument("--bias", type=float, nargs="+", default=[-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--min-obstacle", type=int, default=200)
    ap.add_argument("--out", default="docs/history/v8_mdm/2026-12-01_dig_bias")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    net, st = cmp.load(args.ckpt, dev)
    cfg = st["cfg"]
    names = {int(k): v for k, v in st["names"].items()}
    empty = next(i for i, nm in names.items() if nm == "empty")
    cap = int(cfg["room_cap"])
    set_dir = os.path.join(ROOT, cfg["set"])
    W = cfg.get("window") or 64
    val = data.WindowSet(set_dir, "val", dev)
    val.set_rooms(cap)
    val.set_quality(cfg["quality_buckets"])
    val.set_edge(cfg["edge_input"])
    obst_n = (val.cond_np == 1).sum((1, 2))
    rng = np.random.default_rng(8)       # the same picks as compare_v8.py

    report = {}
    for gname, known_v in (("verified", 1), ("rebuilt", 0)):
        pick = np.nonzero((val.known_np == known_v) & (obst_n >= args.min_obstacle))[0]
        pick = np.sort(pick[rng.permutation(len(pick))[:args.n]])
        n = len(pick)
        idx = torch.from_numpy(pick).to(dev)
        kw = dict(cond=val.cond[idx].long(), whole=val.whole[idx].long(), edge=val.edge_grid(idx),
                  quality=val.quality[idx], rooms=val.rooms[idx], known=val.known[idx].long())
        cond = val.cond_np[pick]
        water = c8.water_masks(set_dir, "val", pick, W)
        asked = val.rooms[idx].cpu().numpy()
        cols = [("real", val.cells_np[pick])] + [(f"bias {b:g}", run(net, st, n, dev, kw, b)) for b in args.bias]
        res = {}
        for label, cells in cols:
            got = rooms_lib.counts(cells, cond, names).clip(max=cap)
            res[label] = dict(c8.obstacle_measures(cells, cond, water, empty), **c8.layout(cells, cond, names),
                              rooms_error=float(np.abs(got - asked).sum(1).mean()), rooms_got=float(got.sum(1).mean()))
            print(gname, label, {k: round(v, 3) for k, v in res[label].items()}, flush=True)
        report[gname] = {"n": n, "results": res}
        if gname == "verified":
            order = np.argsort(-((water & (cond == 1)).sum((1, 2)) >= 32).astype(int), kind="stable")
            rows = np.concatenate([order[:4], rng.permutation(n)[:4]])
        else:
            rows = rng.permutation(n)[:8]
        c8.sheet([(lab, c[rows]) for lab, c in cols], cond[rows], water[rows], names, empty,
                 os.path.join(args.out, f"{gname}.png"))
    json.dump(report, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)

    keys = ("dug", "dug_per_window_median", "windows_with_dig", "dig_depth", "bridged", "outside", "rooms_per_window",
            "door_valid", "rooms_with_door", "rooms_got", "rooms_error")

    def table(r):
        h = "<tr><th></th>" + "".join(f"<th>{k}</th>" for k in keys) + "</tr>"
        for lab, m in r.items():
            h += f"<tr><td>{html.escape(lab)}</td>" + "".join(f"<td>{m[k]:.3f}</td>" for k in keys) + "</tr>"
        return f"<table>{h}</table>"

    page = f"""<!doctype html><meta charset="utf-8"><title>v8 dig bias</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui;margin:20px;max-width:1700px}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}img{{max-width:100%;image-rendering:pixelated;display:block}}</style>
<h1>v8 dig bias sweep</h1>
<p>dig_bias is added to the "empty" logit on obstacle cells (rock and water) at every sampling step: positive keeps
more of the obstacle untouched (hug the mountain), negative digs more (carve into it). v8 best checkpoint, dig on,
16 steps, same windows and seeds as the v8 comparison; each window has its own quality, edges and room counts.
dug = share of obstacle cells built on; bridged = share of water built on (windows with 32+ water cells);
outside = share of open cells built on. Pictures: rock brown, water blue, built-on obstacle tinted orange.</p>
<h2>Verified terrain ({report['verified']['n']} windows)</h2>{table(report['verified']['results'])}
<p>Top four rows: windows with water.</p><img src="verified.png">
<h2>Rebuilt rock ({report['rebuilt']['n']} windows)</h2>{table(report['rebuilt']['results'])}<img src="rebuilt.png">"""
    open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
    print(f"done; report in {args.out}/index.html", flush=True)


if __name__ == "__main__":
    main()
