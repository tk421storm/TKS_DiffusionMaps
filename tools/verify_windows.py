"""Every input training gets, for randomly chosen windows of a set, to check by eye before a run.

Usage: python -I tools/verify_windows.py <set dir> <train config> [--n 50] [--seed 11] [--snapshot NAME]
Output: <set dir>/verify/index.html and img/; --snapshot also copies it to docs/history/sets/NAME/.
Run tools/window_quality.py on the set first (quality.npz and data/quality/windows_train.npz).
"""
import argparse
import csv
import html
import json
import os
import random
import shutil
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import window_report as wr  # noqa: E402
import windows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
LABEL = ("base", "exposed", "unknown", "blocked")
COND = ((34, 40, 34), (150, 110, 75), (60, 110, 200))   # free, rock, unbuildable


def edge_index(W, band):
    """train/data.py edge_index (that module needs torch)."""
    z, x = np.indices((W, W))
    d = np.stack([W - 1 - z, W - 1 - x, z, x])
    side = np.argmin(np.stack([d[0], d[1] + 0.5, d[2], d[3] + 0.5]), 0)
    along = np.where((side == 0) | (side == 2), x, z)
    idx = side * 4 + along * 4 // W
    return np.where(d.min(0) < band, idx, 16).astype(np.int64)


def upscale(rgb, scale=5):
    from PIL import Image
    return Image.fromarray(rgb[::-1].astype(np.uint8).repeat(scale, 0).repeat(scale, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set")
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--snapshot", default="")
    args = ap.parse_args()
    man = json.load(open(os.path.join(args.set, "manifest.json"), encoding="utf-8"))
    cfg, tc = man["config"], json.load(open(args.config, encoding="utf-8"))
    d = np.load(os.path.join(args.set, "train.npz"))
    cells, loss, cond, src, whole = d["cells"], d["loss_mask"], d["cond"], d["source"], d["whole"]
    quarters, sides, killbox = d["exposed_q"], d["exposed"], d["killbox"]
    q = np.load(os.path.join(args.set, "quality.npz"))
    if not np.array_equal(q["train_source"], src):
        raise SystemExit("quality.npz was scored on another cut of the set")
    sc = np.load(os.path.join(ROOT, "data", "quality", "windows_train.npz"))
    if not np.array_equal(sc["quality_bucket"], q["train"]):
        raise SystemExit("data/quality/windows_train.npz belongs to another set: rerun tools/window_quality.py")
    sids = man["snapshots"]
    W, N = cfg["window"], len(cells)
    names = {c["id"]: c["name"] for c in cfg["categories"]}
    struct_ids = [c["id"] for c in cfg["categories"] if c.get("structure")]
    share = np.isin(cells, struct_ids).mean(axis=(1, 2))
    K = tc["density_buckets"]
    dens_edges = np.quantile(share, np.arange(1, K) / K)
    dens = np.digitize(share, dens_edges)
    band = tc["edge_input"]
    idx_map = edge_index(W, band)

    vocab = json.load(open(os.path.join(ROOT, "data", "extract", "vocab.json"), encoding="utf-8"))
    windows._init(cfg, vocab)
    strip = cfg["exposure"]["strip"]
    pal = wr.palette(cfg)
    ships = np.load(os.path.join(ROOT, cfg["gravship"]["masks"]))
    kb = {}
    with open(os.path.join(ROOT, cfg["killbox"]["table"]), encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["killbox"] == "1":
                kb.setdefault(r["sid"], []).append((int(r["cz"]), int(r["cx"])))
    rad, grow = cfg["killbox"]["radius"], cfg.get("mask_grow", 1)

    out = os.path.join(args.set, "verify")
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    cards = []
    zz, xx = np.indices((W, W))
    for k, i in enumerate(random.Random(args.seed).sample(range(N), args.n), 1):
        si, z, x = (int(v) for v in src[i])
        sid = sids[si]
        e, nat = windows.natural_free(np.load(os.path.join(ROOT, "data", "extract", sid + ".npz")))
        hs, ws = e["valid"].shape
        ship = np.zeros((W, W), bool)
        if sid in ships.files:
            m = ships[sid]
            if grow:
                m = ndimage.binary_dilation(m, np.ones((3, 3), bool), iterations=grow)
            z0, x0, z1, x1 = max(z, 0), max(x, 0), min(z + W, m.shape[0]), min(x + W, m.shape[1])
            if z1 > z0 and x1 > x0:
                ship[z0 - z:z1 - z, x0 - x:x1 - x] = m[z0:z1, x0:x1]
            ship &= ~loss[i]
        kill = np.zeros((W, W), bool)
        for cz, cx in kb.get(sid, []):
            kill |= (zz + z - cz) ** 2 + (xx + x - cx) ** 2 <= rad * rad
        kill &= ~loss[i] & ~ship
        outside = (zz + z < 0) | (zz + z >= hs) | (xx + x < 0) | (xx + x >= ws)
        wr.picture(cells[i], loss[i], cond[i], sides[i], ship, kill, pal, outside, quarters=quarters[i]).save(
            os.path.join(out, "img", f"{k}_target.png"))

        cat = windows._cats.grid(e)
        cat[nat] = windows._cats.ids["empty"]
        rock = windows.rock_mask(e, cat, windows._cats.ids["empty"]) | nat
        wr.context(e, nat, windows._cats, rock, z, x, W, strip, bool(cfg.get("stretch_rock"))).save(
            os.path.join(out, "img", f"{k}_context.png"))

        cimg = np.array(COND, np.uint8)[cond[i]]
        upscale(cimg).save(os.path.join(out, "img", f"{k}_cond.png"))
        labels = np.concatenate([quarters[i].reshape(16), [255]])[idx_map]
        eimg = np.zeros((W, W, 3), np.uint8)
        eimg[:] = (20, 20, 24)
        for v, col in wr.SIDE_COL.items():
            eimg[labels == v] = col
        # one dark cell where a quarter ends, so equal neighbours stay countable
        cut = (idx_map < 16) & (((idx_map // 4) % 2 == 0) & (xx % (W // 4) == 0) | ((idx_map // 4) % 2 == 1) & (zz % (W // 4) == 0))
        eimg[cut] = (20, 20, 24)
        upscale(eimg).save(os.path.join(out, "img", f"{k}_edge.png"))

        snap = json_index.get(sid, {})
        qrows = "".join(f"<tr><td>{s}</td>" + "".join(
            f'<td style="background:rgb{wr.SIDE_COL[int(v)]};color:#000">{LABEL[int(v)]}</td>' for v in quarters[i][j])
            + "</tr>" for j, s in enumerate("NESW"))
        flags = [f for f, on in (("killbox region masked", killbox[i]), ("ship cells masked", ship.any())) if on]
        facts = [
            ("quality bucket", f"<b>{int(q['train'][i])}</b> of 0..3 (score {sc['quality_score'][i]:.2f})"),
            ("walled area", f"{int(sc['room'][i])} cells (percentile {sc['room_score'][i]:.2f}), weight 1.0"),
            ("installed wealth", f"{sc['wealth'][i]:,.0f} (percentile in tech level {sc['wealth_score'][i]:.2f}), weight 0.8"),
            ("density bucket", f"<b>{int(dens[i])}</b> of 0..{K - 1} (structure share {share[i]:.1%})"),
            ("whole base", "<b>yes</b>" if whole[i] else "<b>no</b> (slice)"),
            ("out of loss", f"{1 - (loss[i] | (cond[i] > 0)).mean():.0%}"),
            ("rock (cond 1)", f"{(cond[i] == 1).mean():.0%}"),
            ("source", f"<code>{sid[:8]}</code> z{z} x{x}, {snap.get('biome', '?')}, {snap.get('version', '?')}"),
        ]
        if flags:
            facts.append(("masked", ", ".join(flags)))
        table = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in facts)
        fig = lambda name, cap: f"<figure><img src='img/{k}_{name}.png'><figcaption>{cap}</figcaption></figure>"
        cards.append(f"<div class='card'><h3>{k}</h3><div class='row'>"
                     + fig("target", "target (what it learns to build); bars = edge labels")
                     + fig("context", f"snapshot around it, {strip} cells each way")
                     + fig("cond", "condition input: dark free, brown rock")
                     + fig("edge", f"edge input: {band}-cell band, 4 per side")
                     + f"</div><div class='row'><table>{table}</table>"
                     f"<table><tr><th></th><th colspan=4>quarters (N, S: west to east; E, W: south to north)</th></tr>{qrows}</table></div></div>")

    legend = "".join(f'<span><i class="sw" style="background:rgb{pal[c]}"></i>{names[c]}</span>'
                     for c in sorted(pal, key=lambda c: (names[c] not in wr.FIXED, c)))
    legend += (f'<span><i class="sw" style="background:rgb{wr.ROCK}"></i>rock</span>'
               f'<span><i class="sw" style="background:rgb{tuple(wr.SHIP)}"></i>ship (masked)</span>'
               f'<span><i class="sw" style="background:rgb{tuple(wr.KILL)}"></i>killbox (masked)</span>'
               '<span><i class="sw" style="background:repeating-linear-gradient(45deg,#999 0 2px,#333 2px 5px)"></i>'
               'other cells out of loss (cut buildings)</span>')
    edges_leg = "".join(f'<span><i class="sw" style="background:rgb{wr.SIDE_COL[v]}"></i>{LABEL[v]}</span>' for v in range(4))
    hist = lambda a, n: " / ".join(f"{v:,}" for v in np.bincount(a, minlength=n))
    page = f"""<!doctype html><meta charset="utf-8"><title>{cfg['name']} inputs</title><style>
body{{background:#121417;color:#ddd;font:14px system-ui,sans-serif;margin:16px}} h3{{margin:0 0 6px}}
.card{{background:#1c1f24;padding:10px;border-radius:6px;margin-bottom:12px;font-size:12px}}
.row{{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}} figure{{margin:0;max-width:330px}} img{{display:block;max-width:100%}}
figcaption{{color:#999}} table{{border-collapse:collapse;margin-top:8px}} td,th{{border:1px solid #333;padding:2px 8px}}
.sw{{display:inline-block;width:12px;height:12px;vertical-align:middle;margin-right:4px}} span{{margin:0 12px 4px 0;display:inline-block}}
code{{color:#9cf}}</style>
<h1>{cfg['name']}: {args.n} random training windows (seed {args.seed})</h1>
<p>{N:,} training windows from {len(sids):,} snapshots; {int(whole.sum()):,} whole bases (seen {tc.get('whole_repeat', 1)}x
per epoch). Buckets over all training windows: quality {hist(q['train'], 4)}; density {hist(dens, K)} (edges at structure
share {', '.join(f'{v:.1%}' for v in dens_edges)}). North is up. Training also turns and flips each window (edge labels
turn with it) and at random hides quality ({tc['quality_drop']:.0%}), density ({tc['density_drop']:.0%}), whole
({tc['whole_drop']:.0%}) and edges ({tc['edge_drop']:.0%}), adds synthetic unbuildable ground
({tc['unbuildable_p']:.0%} of windows) and block masks.</p>
<p>{legend}</p><p>Edge labels: {edges_leg}</p>{''.join(cards)}"""
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(page)
    print("report:", os.path.abspath(os.path.join(out, "index.html")))
    if args.snapshot:
        dest = os.path.join(ROOT, "docs", "history", "sets", args.snapshot)
        shutil.copytree(out, dest, dirs_exist_ok=True)
        print("snapshot:", os.path.abspath(dest))


json_index = json.load(open(os.path.join(ROOT, "data", "extract", "index.json"), encoding="utf-8"))

if __name__ == "__main__":
    main()
