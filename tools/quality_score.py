"""Quality score per snapshot from wealth, against bases of the same tech level (docs/PLAN_v6.md).

Wealth = market value of installed buildings and floors (v3; items, minified things included, are left out), from the
in-game "Blueprint wealth and defs" action (data/blueprint_wealth.csv). It grows several-fold per tech level, so a base is ranked only against bases whose highest
research has the same tech level (no research counts as neolithic). score = percentile of its wealth in that group
(0-1); bucket = quartile 0 (lowest) .. 3 (highest). Wealth also grows with base size.
Density (v2 of the report): structure cells (walls, doors, fences, embrasures, wall-mounted) as a share of the base's
outline (walls, doors and room cells, closed by CLOSE cells, holes filled), ranked over all bases (density_score).
combined = geometric mean of the two percentiles, ranked again into combined_score and quartile combined_bucket.

Usage: python -I tools/quality_score.py [set dir] [--seed N] [--snapshot NAME]
  set dir: the window set whose snapshots are scored (default data/sets/v5_64_preview)
Output: data/quality/quality.csv (sid, tech, wealth, buildings/items/floors wealth, score, bucket), report.html and img/;
--snapshot NAME also copies the report to docs/history/quality/NAME/.
"""
import argparse
import collections
import csv
import html
import json
import multiprocessing
import os
import random
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import windows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "quality")
TECH = {"Undefined": "Neolithic", "": "Neolithic"}
TECH_ORDER = ["Neolithic", "Medieval", "Industrial", "Spacer", "Ultra", "Archotech"]
BUCKETS = 4
_cfg = None


def _init(cfg, vocab):
    global _cfg
    _cfg = cfg
    windows._init(cfg, vocab)


def picture(sid, max_px=360):
    """The whole snapshot as training sees it (categories, rooms, rock), north up."""
    from PIL import Image
    import window_report as wr
    cats = windows._cats
    e, nat = windows.natural_free(np.load(os.path.join(HERE, "..", "data", "extract", sid + ".npz")))
    cat = cats.grid(e)
    cat[nat] = cats.ids["empty"]
    rock = windows.rock_mask(e, cat, cats.ids["empty"]) | nat
    if windows._rooms is not None:
        windows._rooms.assign(e, cat, ((e["edifice_flag"] & 3) > 0) | rock, e["valid"])
    pal = wr.palette(_cfg)
    img = np.zeros(cat.shape + (3,), np.uint8)
    for c, col in pal.items():
        img[cat == c] = col
    img[rock] = wr.ROCK
    img[~e["valid"].astype(bool)] = (0, 0, 0)
    H, W = cat.shape
    scale = max(1, min(4, max_px // max(H, W)))
    return Image.fromarray(img[::-1].repeat(scale, 0).repeat(scale, 1))


CLOSE = 4


def density(sid):
    """(sid, structure share of the base outline, outline cells)."""
    from scipy import ndimage
    cats = windows._cats
    e, nat = windows.natural_free(np.load(os.path.join(HERE, "..", "data", "extract", sid + ".npz")))
    cat = cats.grid(e)
    cat[nat] = cats.ids["empty"]
    rock = windows.rock_mask(e, cat, cats.ids["empty"]) | nat
    L = {}
    windows._rooms.assign(e, cat, ((e["edifice_flag"] & 3) > 0) | rock, e["valid"], L)
    struct = np.isin(cat, cats.structure_ids())
    base = struct | (L["room_type"][L["lab"]] > 0)
    if not base.any():
        return sid, 0.0, 0
    hull = ndimage.binary_fill_holes(ndimage.binary_closing(base, iterations=CLOSE, border_value=0) | base)
    return sid, float((struct & hull).sum() / hull.sum()), int(hull.sum())


def _draw(args):
    sid, path = args
    picture(sid).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", nargs="?", default=os.path.join(HERE, "..", "data", "sets", "v5_64_preview"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--snapshot", default="")
    args = ap.parse_args()
    man = json.load(open(os.path.join(args.set, "manifest.json"), encoding="utf-8"))
    cfg = man["config"]
    keep = set(man["snapshots"])
    rows = []
    with open(os.path.join(HERE, "..", "data", "blueprint_wealth.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["name"] in keep:
                t = TECH.get(r["maxResearchTech"], r["maxResearchTech"])
                # installed wealth only: buildings (walls, doors, furniture, traps, turrets; minified things are
                # items) and floors. Items are left out: stockpiles say nothing about the layout, and RealRuins
                # can fill a ruin with random high-value objects.
                rows.append(dict(sid=r["name"], tech=t, wealth=float(r["wealthBuildings"]) + float(r["wealthFloors"]),
                                 buildings=float(r["wealthBuildings"]), items=float(r["wealthItems"]),
                                 floors=float(r["wealthFloors"]), n_buildings=int(r["buildings"])))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["tech"]].append(r)
    edges = {}
    for t, rs in groups.items():
        w = np.array([r["wealth"] for r in rs])
        order = np.argsort(np.argsort(w, kind="stable"), kind="stable")
        for r, k in zip(rs, order):
            r["score"] = round((k + 0.5) / len(rs), 4)
            r["bucket"] = min(BUCKETS - 1, int(r["score"] * BUCKETS))
        edges[t] = [round(float(np.quantile(w, q / BUCKETS))) for q in range(1, BUCKETS)]
    vocab = json.load(open(os.path.join(HERE, "..", "data", "extract", "vocab.json"), encoding="utf-8"))
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2), _init, (cfg, vocab)) as pool:
        dens = {sid: (d, n) for sid, d, n in pool.imap_unordered(density, [r["sid"] for r in rows], chunksize=16)}

    def ranks(v):
        v = np.asarray(v, float)
        return (np.argsort(np.argsort(v, kind="stable"), kind="stable") + 0.5) / len(v)
    for r in rows:
        r["density"], r["outline"] = round(dens[r["sid"]][0], 4), dens[r["sid"]][1]
    for r, q in zip(rows, ranks([r["density"] for r in rows])):
        r["density_score"] = round(float(q), 4)
        r["density_bucket"] = min(BUCKETS - 1, int(q * BUCKETS))
    for r, q in zip(rows, ranks([np.sqrt(r["score"] * r["density_score"]) for r in rows])):
        r["combined_score"] = round(float(q), 4)
        r["combined_bucket"] = min(BUCKETS - 1, int(q * BUCKETS))
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    rows.sort(key=lambda r: r["sid"])
    with open(os.path.join(OUT, "quality.csv"), "w", encoding="utf-8", newline="") as f:
        wr_ = csv.DictWriter(f, ["sid", "tech", "wealth", "buildings", "items", "floors", "n_buildings", "score",
                                 "bucket", "density", "outline", "density_score", "density_bucket", "combined_score",
                                 "combined_bucket"])
        wr_.writeheader()
        wr_.writerows(rows)

    rng = random.Random(args.seed)
    techs = [t for t in TECH_ORDER if t in groups] + [t for t in groups if t not in TECH_ORDER]
    sections = []
    corner = lambda wb, db: [r for r in rows if r["bucket"] == wb and r["density_bucket"] == db]
    for key, title, wb, db in (("HH", "Top wealth quarter and top density quarter", 3, 3),
                               ("HL", "Top wealth quarter, lowest density quarter", 3, 0),
                               ("LH", "Lowest wealth quarter, top density quarter", 0, 3),
                               ("LL", "Lowest wealth quarter and lowest density quarter", 0, 0)):
        pool = corner(wb, db)
        sections.append((key, f"{title} ({len(pool):,} bases)", rng.sample(pool, min(12, len(pool)))))
    top = sorted(rows, key=lambda r: -r["combined_score"])
    sections.append(("CT", "Combined: the 12 highest", top[:12]))
    sections.append(("CB", "Combined: the 12 lowest", top[-12:][::-1]))
    flagged = [r for r in rows if r["sid"][:8] in ("B37DBD16", "12986D21")]
    if flagged:
        sections.append(("F", "The user's cards Q1-11 and Q1-12 of the wealth-only report", flagged))
    for b in reversed(range(BUCKETS)):
        pool = [r for r in rows if r["bucket"] == b]
        sections.append((f"Q{b + 1}", f"Quality bucket {b + 1} of {BUCKETS} ({['lowest', 'low', 'high', 'highest'][b]} "
                         f"quarter of its tech level), random across tech levels", rng.sample(pool, min(16, len(pool)))))
    for t in ("Medieval", "Industrial", "Spacer"):
        if t in groups:
            rs = sorted(groups[t], key=lambda r: r["score"])
            sections.append((t[:3].upper() + "T", f"{t}: the 6 highest-scored", rs[-6:][::-1]))
            sections.append((t[:3].upper() + "B", f"{t}: the 6 lowest-scored", rs[:6]))
    for f in os.listdir(os.path.join(OUT, "img")):
        os.remove(os.path.join(OUT, "img", f))
    jobs, cards = [], []
    for key, title, rs in sections:
        for i, r in enumerate(rs, 1):
            label = f"{key}-{i}"
            jobs.append((r["sid"], os.path.join(OUT, "img", label + ".png")))
            cards.append((key, label, r))
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2), _init, (cfg, vocab)) as pool:
        pool.map(_draw, jobs)

    table = "".join(
        f"<tr><td>{t}</td><td>{len(groups[t]):,}</td>"
        f"<td>{np.median([r['wealth'] for r in groups[t]]):,.0f}</td>"
        + "".join(f"<td>{e:,}</td>" for e in edges[t]) + "</tr>" for t in techs)
    parts = [f"""<!doctype html><html><head><meta charset="utf-8"><title>Quality check</title><style>
body{{background:#121417;color:#ddd;font:14px system-ui,sans-serif;margin:16px}} h1{{font-size:20px}}
h2{{font-size:16px;margin-top:28px}} .grid{{display:flex;flex-wrap:wrap;gap:12px}}
.card{{background:#1c1f24;padding:8px;border-radius:6px;font-size:12px;max-width:100%}} .card img{{display:block;max-width:100%}}
code{{color:#9cf}} table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #333;padding:2px 8px;text-align:right}}
</style></head><body><h1>Quality check: wealth within tech level, and density</h1>
<p>{len(rows):,} snapshots of the set <code>{html.escape(cfg['name'])}</code>. Score = the base's wealth percentile among
bases of the same tech level (highest research; none counts as neolithic). Buckets = quarters of the score. Wealth =
market value of installed buildings and floors only (items and minified things left out; shown on the cards for
reference). Wealth also grows with size: correlation of log wealth
with log building count {np.corrcoef(np.log1p([r['wealth'] for r in rows]), np.log1p([r['n_buildings'] for r in rows]))[0, 1]:.2f}.</p>
<table><tr><th>tech</th><th>bases</th><th>median wealth</th><th>bucket 1|2</th><th>2|3</th><th>3|4</th></tr>{table}</table>
<p>Density = structure cells (walls, doors, fences, embrasures, wall-mounted) as a share of the base's outline (walls,
doors and rooms, closed by {CLOSE} cells, holes filled). Quartile edges: {', '.join(f'{e:.3f}' for e in
np.quantile([r['density'] for r in rows], [0.25, 0.5, 0.75]))}. Correlation of the wealth score with the density score:
{np.corrcoef([r['score'] for r in rows], [r['density_score'] for r in rows])[0, 1]:.2f}. Combined = geometric mean of
the two percentiles.</p>
<table><tr><th>wealth \ density</th>{''.join(f'<th>D{d + 1}</th>' for d in range(BUCKETS))}</tr>
{''.join('<tr><th>W' + str(w + 1) + '</th>' + ''.join(f"<td>{sum(1 for r in rows if r['bucket'] == w and r['density_bucket'] == d):,}</td>" for d in range(BUCKETS)) + '</tr>' for w in reversed(range(BUCKETS)))}</table>
<p>Each card: the whole snapshot, north up, coloured by category and room type (rock brown, outside the capture black).
Tell me a card's label (like Q4-3) if its bucket looks wrong.</p>"""]
    cur = None
    for key, label, r in cards:
        if key != cur:
            if cur is not None:
                parts.append("</div>")
            title = next(t for k, t, _ in sections if k == key)
            parts.append(f"<h2>{key}. {html.escape(title)}</h2><div class='grid'>")
            cur = key
        parts.append(f"<div class='card'><b>{label}</b> <code>{r['sid'][:8]}</code> {r['tech']}, bucket {r['bucket'] + 1}"
                     f" (score {r['score']:.2f})<br>wealth {r['wealth']:,.0f}: buildings {r['buildings']:,.0f}, floors "
                     f"{r['floors']:,.0f} (items {r['items']:,.0f}, not counted); {r['n_buildings']} buildings<br>density {r['density']:.3f} "
                     f"(bucket {r['density_bucket'] + 1}, outline {r['outline']:,} cells); combined {r['combined_score']:.2f}, "
                     f"bucket {r['combined_bucket'] + 1}"
                     f"<img src='img/{label}.png'></div>")
    parts.append("</div></body></html>")
    open(os.path.join(OUT, "report.html"), "w", encoding="utf-8").write("\n".join(parts))
    print(f"{len(rows)} snapshots scored; per tech:", {t: len(groups[t]) for t in techs})
    print("report:", os.path.abspath(os.path.join(OUT, "report.html")))
    if args.snapshot:
        dest = os.path.join(HERE, "..", "docs", "history", "quality", args.snapshot)
        os.makedirs(dest, exist_ok=True)
        shutil.copy(os.path.join(OUT, "report.html"), dest)
        shutil.copy(os.path.join(OUT, "quality.csv"), dest)
        shutil.copytree(os.path.join(OUT, "img"), os.path.join(dest, "img"), dirs_exist_ok=True)
        print("snapshot:", os.path.abspath(dest))


if __name__ == "__main__":
    main()
