"""Picture report of a window set: what training sees per window (cells, loss mask, cond, exposed sides, whole base,
killbox and ship masks). For checking a new set by eye before training.

Usage: python -I tools/window_report.py <set dir> [--split train] [--seed 7] [--snapshot NAME]
Output: <set dir>/report/report.html and img/; --snapshot NAME also copies it to docs/history/sets/NAME/.
"""
import argparse
import csv
import html
import json
import os
import random
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
SIDES = ("N", "E", "S", "W")
SIDE_NAME = ("base", "exposed", "unknown", "blocked")
SIDE_COL = {0: (90, 110, 150), 1: (60, 220, 90), 2: (60, 60, 60), 3: (190, 120, 60)}
FIXED = {"empty": (24, 26, 30), "floor": (58, 54, 48), "wall": (215, 215, 220), "door": (200, 120, 50),
         "fence": (150, 140, 110), "wall_mounted": (120, 180, 220), "embrasure": (190, 120, 255),
         "cover": (240, 220, 60), "trap": (255, 140, 0), "turret": (240, 40, 40)}
ROCK = (92, 74, 58)
SHIP, KILL = np.array([20, 170, 170]), np.array([255, 40, 90])


def palette(cfg):
    pal = {}
    rooms = [c for c in cfg["categories"] if c["name"] not in FIXED]
    for i, c in enumerate(rooms):
        h = i / max(len(rooms), 1)
        r, g, b = [int(70 + 60 * (0.5 + 0.5 * np.cos(2 * np.pi * (h + k / 3)))) for k in range(3)]
        pal[c["id"]] = (r, g, b)
    for c in cfg["categories"]:
        if c["name"] in FIXED:
            pal[c["id"]] = FIXED[c["name"]]
    return pal


def picture(cells, loss, cond, sides, ship, kill, pal, outside=None, scale=5, bar=6, quarters=None):
    from PIL import Image
    W = cells.shape[0]
    img = np.zeros((W, W, 3), np.float32)
    for c, col in pal.items():
        img[cells == c] = col
    img[cond == 1] = ROCK
    img[ship] = img[ship] * 0.35 + SHIP * 0.65
    img[kill] = img[kill] * 0.4 + KILL * 0.6
    out = ~loss & (cond == 0)
    zz, xx = np.indices(cells.shape)
    hatch = out & ((zz + xx) % 4 == 0)
    img[out] *= 0.55
    img[hatch] = (150, 150, 150)
    if outside is not None:          # beyond the captured rectangle: dotted
        img[outside & ((zz % 3 == 0) & (xx % 3 == 0))] = (0, 0, 0)
    img = img[::-1].clip(0, 255).astype(np.uint8)           # north up
    big = img.repeat(scale, 0).repeat(scale, 1)
    S = W * scale
    canvas = np.zeros((S + 2 * bar, S + 2 * bar, 3), np.uint8)
    canvas[bar:-bar, bar:-bar] = big
    if quarters is None:
        quarters = [[v] * 4 for v in sides]
    q = S // 4
    for k in range(4):
        a0, a1 = bar + k * q, bar + (k + 1) * q
        canvas[:bar, a0:a1] = SIDE_COL[int(quarters[0][k])]                    # N, west to east
        canvas[-bar:, a0:a1] = SIDE_COL[int(quarters[2][k])]                   # S, west to east
        r0, r1 = bar + S - (k + 1) * q, bar + S - k * q                        # E and W: south to north, image rows down
        canvas[r0:r1, -bar:] = SIDE_COL[int(quarters[1][k])]
        canvas[r0:r1, :bar] = SIDE_COL[int(quarters[3][k])]
    return Image.fromarray(canvas)


def context(e, nat, cats, rock, z, x, W, strip, stretch=False, scale=2):
    """The snapshot around the window (strip cells each way), window outlined, outside the capture black (or, with
    stretch, the stretched rock there, darker)."""
    from PIL import Image, ImageDraw
    cat = cats.grid(e)
    H, X = cat.shape
    M = W + 2 * strip
    img = np.zeros((M, M, 3), np.uint8)
    if stretch:
        Hv = int(e["valid"].any(1).nonzero()[0].max()) + 1 if e["valid"].any() else 0
        for zz in range(M):
            sz = min(max(z - strip + zz, 0), max(Hv - 1, 0))
            if z - strip + zz >= Hv and Hv < H:
                continue
            for xx in range(M):
                sx = min(max(x - strip + xx, 0), X - 1)
                if (z - strip + zz != sz or x - strip + xx != sx) and rock[sz, sx]:
                    img[zz, xx] = (60, 48, 38)
    for zz in range(M):
        sz = z - strip + zz
        if not 0 <= sz < H:
            continue
        x0, x1 = max(x - strip, 0), min(x - strip + M, X)
        if x1 <= x0:
            continue
        row = np.zeros((x1 - x0, 3), np.uint8)
        row[:] = (40, 44, 40)
        c = cat[sz, x0:x1]
        row[c == cats.ids["floor"]] = (70, 66, 58)
        row[rock[sz, x0:x1]] = ROCK
        row[np.isin(c, cats.structure_ids())] = (215, 215, 220)
        row[np.isin(c, [cats.ids[n] for n in ("cover", "trap", "turret")])] = (255, 200, 40)
        row[~e["valid"][sz, x0:x1].astype(bool)] = (0, 0, 0)
        img[zz, x0 - (x - strip):x1 - (x - strip)] = row
    im = Image.fromarray(img[::-1].repeat(scale, 0).repeat(scale, 1))
    d = ImageDraw.Draw(im)
    d.rectangle([strip * scale, strip * scale, (strip + W) * scale - 1, (strip + W) * scale - 1], outline=(80, 200, 255))
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--snapshot", default="")
    args = ap.parse_args()
    man = json.load(open(os.path.join(args.set, "manifest.json"), encoding="utf-8"))
    cfg = man["config"]
    d = np.load(os.path.join(args.set, args.split + ".npz"))
    cells, loss, cond, src, whole = d["cells"], d["loss_mask"], d["cond"], d["source"], d["whole"]
    exposed = d["exposed"] if "exposed" in d.files else np.full((len(cells), 4), 2, np.uint8)
    killbox = d["killbox"] if "killbox" in d.files else np.zeros(len(cells), np.uint8)
    exposed_q = d["exposed_q"] if "exposed_q" in d.files else None
    sids = man["snapshots"]
    W = cfg["window"]
    ships = np.load(os.path.join(HERE, "..", cfg["gravship"]["masks"])) if cfg.get("gravship") else None
    kb = {}
    if cfg.get("killbox"):
        with open(os.path.join(HERE, "..", cfg["killbox"]["table"]), encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["killbox"] == "1":
                    kb.setdefault(r["sid"], []).append((int(r["cz"]), int(r["cx"])))
    rad = cfg.get("killbox", {}).get("radius", 14)
    grow = cfg.get("mask_grow", 1)
    vocab = json.load(open(os.path.join(HERE, "..", "data", "extract", "vocab.json"), encoding="utf-8"))
    rx = re.compile(cfg["natural_edifices"]) if cfg.get("natural_edifices") else None
    natural = np.array([bool(rx and n and rx.search(n)) for n in vocab["edifice"]["names"]], bool)

    def crop(full, z, x, fill=False):
        H, X = full.shape
        o = np.full((W, W), fill, full.dtype)
        z0, x0 = max(z, 0), max(x, 0)
        z1, x1 = min(z + W, H), min(x + W, X)
        if z1 > z0 and x1 > x0:
            o[z0 - z:z1 - z, x0 - x:x1 - x] = full[z0:z1, x0:x1]
        return o

    def overlays(i):
        si, z, x = (int(v) for v in src[i])
        sid = sids[si]
        ship = np.zeros((W, W), bool)
        if ships is not None and sid in ships.files:
            from scipy import ndimage
            m = ships[sid]
            if grow:
                m = ndimage.binary_dilation(m, np.ones((3, 3), bool), iterations=grow)
            ship = crop(m, z, x) & ~loss[i]
        kill = np.zeros((W, W), bool)
        for cz, cx in kb.get(sid, []):
            zz, xx = np.indices((W, W))
            kill |= (zz + z - cz) ** 2 + (xx + x - cx) ** 2 <= rad * rad
        kill &= ~loss[i] & ~ship
        return sid, ship, kill

    import windows
    windows._init(cfg, vocab)
    strip = cfg.get("exposure", {}).get("strip", 32)

    def ctx(i):
        si, z, x = (int(v) for v in src[i])
        e, nat = windows.natural_free(np.load(os.path.join(HERE, "..", "data", "extract", sids[si] + ".npz")))
        cat = windows._cats.grid(e)
        cat[nat] = windows._cats.ids["empty"]
        rock = windows.rock_mask(e, cat, windows._cats.ids["empty"]) | nat
        return context(e, nat, windows._cats, rock, z, x, W, strip, bool(cfg.get("stretch_rock")))

    rng = random.Random(args.seed)
    n = len(cells)
    idx = list(range(n))
    has_ship = [i for i in idx if ships is not None and sids[int(src[i][0])] in ships.files]
    # windows whose snapshot holds natural edifices (fleshmass) in the window
    nat_sids = set()
    if rx:
        for s in sorted({sids[int(src[i][0])] for i in idx}):
            e = np.load(os.path.join(HERE, "..", "data", "extract", s + ".npz"))
            if natural[e["edifice_id"]].sum() >= 30:
                nat_sids.add(s)
    nat_w = [i for i in idx if sids[int(src[i][0])] in nat_sids]
    four = [i for i in idx if (exposed[i] == 1).sum() >= 3]

    index = json.load(open(os.path.join(HERE, "..", "data", "extract", "index.json"), encoding="utf-8"))
    beyond = [i for i in idx if src[i][1] < 0 or src[i][2] < 0 or
              src[i][1] + W > index[sids[int(src[i][0])]].get("height", 1 << 30) or
              src[i][2] + W > index[sids[int(src[i][0])]].get("width", 1 << 30)]
    beyond_rock = [i for i in beyond if (exposed[i] == 3).any()]
    struct_ids = [c["id"] for c in cfg["categories"] if c.get("structure")]
    st_loss = np.isin(cells, struct_ids) & loss
    edge_hit = np.stack([st_loss[:, -1, :].any(1), st_loss[:, :, -1].any(1), st_loss[:, 0, :].any(1),
                         st_loss[:, :, 0].any(1)], 1)          # N, E, S, W: structure in the loss on the edge line
    kept = [i for i in idx if (edge_hit[i] & (exposed[i] == 0)).any() and not whole[i]]

    mixed = ([i for i in idx if sum(len(set(exposed_q[i][k].tolist())) > 1 for k in range(4)) >= 2]
             if exposed_q is not None else [])

    def pick(pool, k):
        return rng.sample(pool, min(k, len(pool)))
    sections = [
        ("A", "Random windows", pick(idx, 30)),
        ("B", "Whole-base windows", pick([i for i in idx if whole[i]], 12)),
        ("C", "Windows with a killbox region masked out", pick([i for i in idx if killbox[i]], 12)),
        ("D", "Windows from snapshots with a gravship at a base or among ruins", pick(has_ship, 12)),
        ("E", "Windows with three or four exposed sides", pick(four, 12)),
        ("F", "Windows from snapshots with fleshmass (now ground, like rock)", pick(nat_w, 12)),
        ("G", "Windows reaching beyond the captured rectangle with a blocked side (stretched rock)", pick(beyond_rock, 12)),
        ("H", "Windows reaching beyond the captured rectangle, any", pick(beyond, 12)),
        ("I", "Windows with a cut piece kept in the loss (it crosses only sides labelled base)", pick(kept, 18)),
        ("J", "Windows whose sides have mixed quarters", pick(mixed, 18)),
    ]
    out = os.path.join(args.set, "report")
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    for f in os.listdir(os.path.join(out, "img")):
        os.remove(os.path.join(out, "img", f))
    pal = palette(cfg)
    names = {c["id"]: c["name"] for c in cfg["categories"]}
    side_counts = {s: np.bincount(exposed[:, k], minlength=4).tolist() for k, s in enumerate(SIDES)}
    st = man["filter_counts"]
    legend = "".join(f'<span><i class="sw" style="background:rgb{pal[c]}"></i>{names[c]}</span>'
                     for c in sorted(pal, key=lambda c: (names[c] not in FIXED, c)))
    legend += (f'<span><i class="sw" style="background:rgb{ROCK}"></i>rock / fleshmass (cond 1)</span>'
               f'<span><i class="sw" style="background:rgb{tuple(SHIP)}"></i>ship (out of loss)</span>'
               f'<span><i class="sw" style="background:rgb{tuple(KILL)}"></i>killbox region (out of loss)</span>'
               '<span><i class="sw" style="background:repeating-linear-gradient(45deg,#999 0 2px,#333 2px 5px)"></i>'
               'other cells out of loss (cut components)</span>')
    sides_leg = "".join(f'<span><i class="sw" style="background:rgb{SIDE_COL[k]}"></i>edge bar: {SIDE_NAME[k]}</span>'
                        for k in (1, 0, 3, 2))
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Window set check</title><style>
body{{background:#121417;color:#ddd;font:14px system-ui,sans-serif;margin:16px}} h1{{font-size:20px}}
h2{{font-size:16px;margin-top:28px}} .grid{{display:flex;flex-wrap:wrap;gap:12px}}
.card{{background:#1c1f24;padding:8px;border-radius:6px;font-size:12px;max-width:100%}} .card img{{display:block;max-width:100%}}
code{{color:#9cf}} table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #333;padding:2px 8px;text-align:right}}
.legend span{{display:inline-block;margin:0 14px 4px 0}} .sw{{display:inline-block;width:12px;height:12px;vertical-align:middle;margin-right:4px}}
</style></head><body><h1>Window set check: {html.escape(cfg['name'])} ({args.split})</h1>
<p>{n:,} {args.split} windows of {W}x{W} from {len(sids):,} snapshots (snapshots dropped: {html.escape(json.dumps(man['snapshots_dropped']))}).
Whole-base windows {int(whole.sum()):,}; windows with a killbox region masked {int(killbox.sum()):,}; out of the loss overall
{man['splits'][args.split]['masked_fraction']:.1%}, rock {man['splits'][args.split]['rock_fraction']:.1%}.
All splits: ship cells masked {st.get('ship_cells', 0):,}, killbox cells {st.get('killbox_cells', 0):,}, fleshmass cells turned
to ground {st.get('natural_edifice_cells', 0):,}.</p>
<table><tr><th>side</th><th>base</th><th>exposed</th><th>unknown</th><th>blocked</th></tr>""" +
             "".join(f"<tr><td>{s}</td>" + "".join(f"<td>{v:,} ({v / n:.0%})</td>" for v in side_counts[s]) + "</tr>"
                     for s in SIDES) +
             f"""</table><p>Each card: the window as training sees it, north up. The coloured bars on its edges are the
exposed-side inputs (N top, E right, S bottom, W left), drawn per quarter (proposal: one label per quarter of
each side; the card text gives the whole-side label and the quarters, N and S west to east, E and W south to north,
b base, e exposed, u unknown, k blocked). Beside it, the snapshot around the window ({strip} cells
each way, the distance the side labels look; black = outside the captured rectangle, dark brown = rock stretched
there; walls white, defense yellow). In the window itself, cells beyond the captured rectangle are dotted. Training also turns and flips windows; the four side values
must turn with them. Cond today: 0 free, 1 rock (the terrain classes of PLAN_v6 step 3 come later).</p>
<p class="legend">{legend}</p><p class="legend">{sides_leg}</p>"""]
    for key, title, rs in sections:
        parts.append(f"<h2>{key}. {html.escape(title)} ({len(rs)} shown)</h2><div class='grid'>")
        for k, i in enumerate(rs, 1):
            label = f"{key}{k}"
            sid, ship, kill = overlays(i)
            si, z0, x0 = (int(v) for v in src[i])
            hs, xs = np.load(os.path.join(HERE, "..", "data", "extract", sids[si] + ".npz"))["valid"].shape
            zz, xx = np.indices((W, W))
            outside = (zz + z0 < 0) | (zz + z0 >= hs) | (xx + x0 < 0) | (xx + x0 >= xs)
            picture(cells[i], loss[i], cond[i], exposed[i], ship, kill, pal, outside,
                    quarters=exposed_q[i] if exposed_q is not None else None).save(
                os.path.join(out, "img", label + ".png"))
            ctx(i).save(os.path.join(out, "img", label + "_ctx.png"))
            sd = " ".join(f"{s}:{SIDE_NAME[v][:3]}" for s, v in zip(SIDES, exposed[i]))
            if exposed_q is not None:
                sd += "<br>quarters " + " ".join(s + ":" + "".join("beub"[v] if v != 3 else "k" for v in exposed_q[i][k])
                                                 for k, s in enumerate(SIDES))
            flags = [f for f, on in (("whole base", whole[i]), ("killbox", killbox[i]), ("ship", ship.any())) if on]
            parts.append(f"<div class='card'><b>{label}</b> <code>{sid[:8]}</code> z{src[i][1]} x{src[i][2]}<br>{sd}"
                         f"<br>out of loss {1 - (loss[i] | (cond[i] > 0)).mean():.0%}, rock {(cond[i] == 1).mean():.0%}"
                         f"{'; ' + ', '.join(flags) if flags else ''}<div style='display:flex;gap:6px;align-items:center'>"
                         f"<img src='img/{label}.png'><img src='img/{label}_ctx.png'></div></div>")
        parts.append("</div>")
    parts.append("</body></html>")
    open(os.path.join(out, "report.html"), "w", encoding="utf-8").write("\n".join(parts))
    print("report:", os.path.abspath(os.path.join(out, "report.html")))
    if args.snapshot:
        dest = os.path.join(HERE, "..", "docs", "history", "sets", args.snapshot)
        os.makedirs(dest, exist_ok=True)
        shutil.copy(os.path.join(out, "report.html"), dest)
        shutil.copytree(os.path.join(out, "img"), os.path.join(dest, "img"), dirs_exist_ok=True)
        print("snapshot:", os.path.abspath(dest))


if __name__ == "__main__":
    main()
