"""Training progress page: runs/<name>/progress.html, rewritten by train.py after every epoch (or by hand).

Usage: python train/plot_run.py runs/v4_mdm      (standard library only; open the HTML in a browser and refresh)

Charts (one measure per chart, epochs on x):
  losses             train and validation loss (validation = EMA weights, fixed masks, so epochs are comparable)
  accuracy           validation accuracy on masked cells with 50% and with 100% of the window masked
  learning rate
  sample metrics     every eval_every epochs the EMA model generates sample_n windows (flat ground, and on val rock
                     scenes); solid lines = generated, dashed = the same metric on real windows (constant: it is
                     measured once, on whole-base windows for v4). Samples use the config's sample_adjust (logit
                     adjustment, as the exported model); runs before that option sampled without it.
  distance to real   (after the sample metrics) all the metric gaps in one number: for each metric the factor between
                     generated and real (always >= 1; capped at 10), combined as a geometric mean and shown as
                     "% off". Shaded band = 10th-90th percentile over resamples of the generated windows (the noise of
                     a 64-window sample); dashed line = the same distance for random sets of real windows of the same
                     size (the floor: a perfect model lands about there, not at 0). Band and floor need
                     metrics files written after 2026-11-08; older runs show the line only.
A metrics file may carry its own "metric_list" ([key, title, unit], ...) and "label" (furniture runs: val rooms instead
of flat ground); otherwise METRICS and the flat/rock labels are used.
"""
import html
import json
import math
import os
import re
import sys

METRICS = [
    ("rooms_per_window", "Rooms per window", "enclosed regions"),
    ("room_area_median", "Median room area", "cells"),
    ("door_valid", "Doors in a wall line", "share of doors"),
    ("freq_door", "Door cells", "share of all cells"),
    ("freq_wall", "Wall cells", "share of all cells"),
    ("stray_wall", "Stray walls", "share of wall cells"),
    ("edge_structure", "Walls at the window edge", "share within 2 cells of the edge"),
    ("mounted_valid", "Wall-mounted in a wall line", "share"),
    ("floor_enclosed", "Floor inside rooms", "share of floor"),
    ("room_typed_cells", "Room cells with a type", "share"),
    ("room_type_pure", "Rooms of one type", "share of typed rooms"),
    ("typed_with_door", "Typed rooms with a door", "share"),
]
FLAT, ROCK = "Flat ground", "On rock"
CAP = 10.0      # one metric can count at most this factor in the distance


def factor(g, r):
    """How many times generated g is off real r (>= 1). The 10%-of-real offset keeps tiny shares from exploding:
    0.48% doors vs 0.24% real is 1.9x, 0 rooms vs 6 is 11x (capped at CAP)."""
    eps = 0.1 * abs(r) + 1e-3
    return min(CAP, max((abs(g) + eps) / (abs(r) + eps), (abs(r) + eps) / (abs(g) + eps)))


def distance(gen, real, ml=METRICS):
    """Geometric mean of the per-metric factors over the metric list, as % off (0 = every metric matches)."""
    logs = [math.log(factor(gen[k], real[k])) for k, _, _ in ml if k in gen and k in real]
    return (math.exp(sum(logs) / len(logs)) - 1) * 100 if logs else None


def pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    return vals[min(len(vals) - 1, max(0, round(q * (len(vals) - 1))))] if vals else None


def distance_stats(m):
    """From one metrics_*.json: (distance, band low, band high, floor) - the last three None for older files."""
    ml = m.get("metric_list", METRICS)
    d = distance(m["generated"], m["real"], ml)
    boot = [distance(b, m["real"], ml) for b in m.get("generated_boot", [])]
    floor = [distance(s, m["real"], ml) for s in m.get("real_subsets", [])]
    return d, pct(boot, 0.1), pct(boot, 0.9), pct(floor, 0.5)


def distance_line(real, gen, boot, floor, ml=METRICS):
    """One console line for train.py."""
    d, lo, hi, fl = distance_stats({"real": real, "generated": gen, "generated_boot": boot, "real_subsets": floor,
                                    "metric_list": ml})
    return f"  distance to real: {d:.1f}% off (noise band {lo:.1f}-{hi:.1f}%; real windows of this sample size: {fl:.1f}%)"

CSS = """
:root{--surface:#fcfcfb;--page:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;
--s1:#2a78d6;--s2:#eb6834;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--surface:#1a1a19;--page:#0d0d0d;--ink:#f0efec;
--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--s1:#3987e5;--s2:#d95926;color-scheme:dark}}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 8px}
.sub{color:var(--ink2);margin:0 0 4px}.note{color:var(--ink2);font-size:13px;max-width:900px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:12px 12px 6px;position:relative}
.card h3{font-size:13px;margin:0}.card .unit{color:var(--muted);font-size:12px;margin:0 0 4px}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--ink2);font-size:12px;margin:4px 0 10px}
.legend span{display:inline-flex;align-items:center;gap:6px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--muted);font-size:11px}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--grid);border-radius:6px;
padding:6px 8px;font-size:12px;color:var(--ink);box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;white-space:nowrap;z-index:2}
.tip b{font-weight:600}.sw{display:inline-block;width:10px;height:2px;margin-right:6px;vertical-align:middle}
table{border-collapse:collapse;font-size:12px;background:var(--surface)}
td,th{border-bottom:1px solid var(--grid);padding:3px 10px;text-align:right}th:first-child,td:first-child{text-align:left}
img{max-width:100%;image-rendering:pixelated;border-radius:6px;border:1px solid var(--grid)}
details{margin-top:10px}summary{cursor:pointer;color:var(--ink2)}
"""

JS = """
for (const card of document.querySelectorAll('.card[data-chart]')) {
  const d = JSON.parse(card.dataset.chart), svg = card.querySelector('svg'), tip = card.querySelector('.tip');
  const hair = svg.querySelector('.hair');
  const fmt = v => v == null ? '-' : (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(3));
  svg.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect(), sx = (e.clientX - r.left) * d.W / r.width;
    let best = 0;
    d.x.forEach((x, i) => { if (Math.abs(d.px[i] - sx) < Math.abs(d.px[best] - sx)) best = i; });
    hair.setAttribute('x1', d.px[best]); hair.setAttribute('x2', d.px[best]); hair.style.display = '';
    tip.innerHTML = '<b>epoch ' + d.x[best] + '</b>' + d.series.map(s =>
      '<br><span class=sw style="background:' + s.c + (s.dash ? ';opacity:.6' : '') + '"></span>' + s.n + ': ' + fmt(s.y[best])
      + (s.b && s.b[best] ? ' (band ' + fmt(s.b[best][0]) + '-' + fmt(s.b[best][1]) + ')' : '')).join('');
    tip.style.display = 'block';
    const cr = card.getBoundingClientRect(), left = e.clientX - cr.left + 14;
    tip.style.left = Math.min(left, cr.width - tip.offsetWidth - 4) + 'px'; tip.style.top = (e.clientY - cr.top + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => { tip.style.display = 'none'; hair.style.display = 'none'; });
}
"""


def nice_range(vals):
    vals = [v for v in vals if v is not None]
    lo, hi = min(vals), max(vals)
    if lo == hi:
        lo, hi = lo - (abs(lo) * 0.1 or 1), hi + (abs(hi) * 0.1 or 1)
    pad = (hi - lo) * 0.08
    share = 0 <= lo and hi <= 1
    lo = 0.0 if lo >= 0 and lo - pad < 0 else lo - pad
    return lo, min(hi + pad, 1.0) if share else hi + pad


def tick_label(v, span):
    if span >= 20:
        return f"{v:.0f}"
    if span >= 0.2:
        return f"{v:.2f}"
    if span >= 0.002:
        return f"{v:.3f}"
    return f"{v:.1e}"


def chart(title, unit, x, series, logy=False):
    """series: [{"n": name, "c": css color, "y": [values or None], "dash": bool, "band": [(lo, hi) or None] (optional)}]"""
    W, H, L, R, T, B = 340, 170, 44, 10, 8, 22
    allv = [v for s in series for v in s["y"] if v is not None]
    allv += [v for s in series for b in s.get("band") or [] if b for v in b]
    if not x or not allv:
        return ""
    lo, hi = nice_range(allv)
    x0, x1 = min(x), max(x) if max(x) > min(x) else min(x) + 1
    px = [L + (xi - x0) / (x1 - x0) * (W - L - R) for xi in x]
    py = lambda v: T + (1 - (v - lo) / (hi - lo)) * (H - T - B)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    for k in range(5):                                           # recessive grid + y labels
        v = lo + (hi - lo) * k / 4
        y = py(v)
        lab = tick_label(v, hi - lo)
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)" stroke-width="1"/>'
                     f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{lab}</text>')
    ticks = sorted({x[0], x[-1], *x[::max(1, len(x) // 5)]})
    for t in ticks:
        tx = L + (t - x0) / (x1 - x0) * (W - L - R)
        parts.append(f'<text x="{tx:.1f}" y="{H - 6}" text-anchor="middle">{t}</text>')
    for s in series:                                             # bands first, under every line
        band = [(i, b) for i, b in enumerate(s.get("band") or []) if b]
        if len(band) >= 2:
            ring = [f"{px[i]:.1f},{py(b[1]):.1f}" for i, b in band] + [f"{px[i]:.1f},{py(b[0]):.1f}" for i, b in band[::-1]]
            parts.append(f'<polygon points="{" ".join(ring)}" fill="{s["c"]}" opacity="0.15"/>')
    for s in series:
        pts = [f"{px[i]:.1f},{py(v):.1f}" for i, v in enumerate(s["y"]) if v is not None]
        dash = ' stroke-dasharray="5 4" opacity="0.6"' if s.get("dash") else ""
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{s["c"]}" stroke-width="2" '
                     f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        if len(pts) <= 12 and not s.get("dash"):
            parts += [f'<circle cx="{p.split(",")[0]}" cy="{p.split(",")[1]}" r="3" fill="{s["c"]}" '
                      f'stroke="var(--surface)" stroke-width="2"/>' for p in pts]
    parts.append(f'<line class="hair" x1="0" x2="0" y1="{T}" y2="{H - B}" stroke="var(--muted)" stroke-width="1" '
                 f'style="display:none"/><rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="transparent"/>'
                 "</svg>")
    data = {"W": W, "x": x, "px": [round(p, 1) for p in px],
            "series": [{"n": s["n"], "c": s["c"], "y": s["y"], "dash": bool(s.get("dash")),
                        **({"b": s["band"]} if s.get("band") else {})} for s in series]}
    return (f'<div class="card" data-chart="{html.escape(json.dumps(data))}"><h3>{html.escape(title)}</h3>'
            f'<p class="unit">{html.escape(unit)}</p>{"".join(parts)}<div class="tip"></div></div>')


def legend(items):
    out = []
    for name, color, dash in items:
        dash_attr = ' stroke-dasharray="5 4" opacity="0.6"' if dash else ""
        line = (f'<svg width="22" height="8" style="width:22px"><line x1="1" x2="21" y1="4" y2="4" stroke="{color}" '
                f'stroke-width="2"{dash_attr}/></svg>')
        out.append(f"<span>{line}{html.escape(name)}</span>")
    return '<div class="legend">' + "".join(out) + "</div>"


def distance_section(flat, rock, evals, ml=METRICS, flat_label=FLAT):
    """The distance-to-real chart and, for the last evaluation, which metrics make up the distance."""
    sets = [(flat_label, "var(--s1)", flat)] + ([(ROCK, "var(--s2)", rock)] if rock else [])
    series, has_floor = [], False
    for name, color, ms in sets:
        st = {e: distance_stats(ms[e]) if e in ms else (None,) * 4 for e in evals}
        band = [(st[e][1], st[e][2]) if st[e][1] is not None else None for e in evals]
        series.append({"n": f"{name}, generated", "c": color, "y": [st[e][0] for e in evals],
                       **({"band": band} if any(band) else {})})
        if any(st[e][3] is not None for e in evals):
            has_floor = True
            series.append({"n": f"{name}, real windows (floor)", "c": color, "dash": True, "y": [st[e][3] for e in evals]})
    leg = [(f"{n}, generated", c, False) for n, c, _ in sets]
    if has_floor:
        leg += [(f"{n}, real windows (floor)", c, True) for n, c, _ in sets]
    out = ["<h2>Distance to real</h2>"
           "<p class=note>All the sample metrics above in one number: how far, on average, the generated windows are "
           "from real ones (geometric mean of each metric's generated/real factor, each capped at 10x). Lower is better. "
           "The shaded band is the noise of one evaluation's sample (sample_n windows): two points whose bands overlap are not clearly different. "
           "The dashed line is where random sets of real windows of the same size land; a perfect model sits about there, "
           "so the gap between the solid and dashed lines is what training can still win.</p>"
           + legend(leg) + '<div class="grid">',
           chart("Distance to real", "% off real, all sample metrics", evals, series)]
    e = evals[-1]
    rows = []
    for key, title, _ in ml:
        if key not in flat[e]["generated"]:
            continue
        cells = [f"{factor(ms[e]['generated'][key], ms[e]['real'][key]):.2f}x" if e in ms else "-" for _, _, ms in sets]
        rows.append((factor(flat[e]["generated"][key], flat[e]["real"][key]), title, cells))
    rows.sort(key=lambda r: -r[0])
    body = "".join(f"<tr><td>{html.escape(t)}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
                   for _, t, cells in rows)
    out.append("</div><details><summary>What makes up the distance, epoch "
               f"{e} (factor off real per metric, largest first)</summary><table><tr><th>metric</th>"
               + "".join(f"<th>{n.lower()}</th>" for n, _, _ in sets) + f"</tr>{body}</table></details>")
    return "".join(out)


def build(run_dir):
    run_dir = os.path.abspath(run_dir)
    name = os.path.basename(run_dir)
    log = [json.loads(l) for l in open(os.path.join(run_dir, "log.jsonl"), encoding="utf-8") if l.strip()]
    cfg = {}
    if os.path.exists(os.path.join(run_dir, "config.json")):
        cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
    ep = [r["epoch"] for r in log]
    out = [f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
           f"initial-scale=1'><title>{html.escape(name)} progress</title><style>{CSS}</style></head><body><main>"]
    last = log[-1] if log else {}
    best = min(log, key=lambda r: r["val_loss"]) if log else {}
    out.append(f"<h1>{html.escape(name)}</h1><p class=sub>{len(log)} epochs logged"
               + (f" of {cfg.get('epochs')}" if cfg.get("epochs") and not cfg.get("forever") else
                  " (runs until stopped)" if cfg.get("forever") else "")
               + (f"; last val loss {last['val_loss']:.4f}; best {best['val_loss']:.4f} at epoch {best['epoch']}"
                  f"; {last.get('sec', 0) / 60:.1f} min per epoch" if log else "") + "</p>")
    cool = cfg.get("cooldown")
    if cool:
        out.append(f"<p class=sub>Cooldown of {html.escape(cool['from_run'])} from epoch {cool['from_epoch']}: "
                   f"{cool['epochs']} epochs with the learning rate decaying to 0. Epochs up to {cool['from_epoch']} "
                   "are the source run's.</p>")
    adj = cfg.get("sample_adjust", 0.0)
    out.append("<p class=note>Losses and accuracy come from every epoch. Sample metrics come from the evaluation epochs. "
               + (f"Samples use logit adjustment {adj}, as the exported model does." if adj else
                  "Samples are drawn <b>without</b> logit adjustment, so rare categories such as doors drift upward over "
                  "training; the exported model (adjust 0.5) is checked separately with train/sample.py.") + "</p>")

    out.append("<h2>Training</h2>" + legend([("Train", "var(--s1)", False), ("Validation", "var(--s2)", False)])
               + '<div class="grid">')
    out.append(chart("Loss", "weighted cross-entropy on masked cells", ep,
                     [{"n": "Train", "c": "var(--s1)", "y": [r["train_loss"] for r in log]},
                      {"n": "Validation", "c": "var(--s2)", "y": [r["val_loss"] for r in log]}]))
    for p, label in (("0.5", "half the window masked"), ("1.0", "whole window masked")):
        out.append(chart(f"Validation accuracy, {label}", "share of masked cells predicted right", ep,
                         [{"n": "Validation", "c": "var(--s2)", "y": [r["val_acc"].get(p) for r in log]}]))
    out.append(chart("Learning rate", "after the epoch", ep, [{"n": "LR", "c": "var(--s1)", "y": [r["lr"] for r in log]}]))
    out.append("</div>")

    evals = sorted(int(m.group(1)) for f in os.listdir(run_dir) if (m := re.fullmatch(r"metrics_e(\d+)\.json", f)))
    if evals:
        flat = {e: json.load(open(os.path.join(run_dir, f"metrics_e{e:03d}.json"))) for e in evals}
        rock = {e: json.load(open(os.path.join(run_dir, f"metrics_rock_e{e:03d}.json")))
                for e in evals if os.path.exists(os.path.join(run_dir, f"metrics_rock_e{e:03d}.json"))}
        ml = flat[evals[-1]].get("metric_list", METRICS)
        FL = flat[evals[-1]].get("label", FLAT)
        out.append("<h2>Sample metrics (generated vs real)</h2>"
                   + legend([(f"{FL}, generated", "var(--s1)", False), (f"{FL}, real", "var(--s1)", True)]
                            + ([(f"{ROCK}, generated", "var(--s2)", False), (f"{ROCK}, real", "var(--s2)", True)]
                               if rock else []))
                   + '<div class="grid">')
        for key, title, unit in ml:
            if key not in flat[evals[-1]]["generated"]:
                continue
            series = [{"n": f"{FL}, generated", "c": "var(--s1)", "y": [flat[e]["generated"].get(key) for e in evals]},
                      {"n": f"{FL}, real", "c": "var(--s1)", "dash": True, "y": [flat[e]["real"].get(key) for e in evals]}]
            if rock:
                series += [{"n": f"{ROCK}, generated", "c": "var(--s2)",
                            "y": [rock[e]["generated"].get(key) if e in rock else None for e in evals]},
                           {"n": f"{ROCK}, real", "c": "var(--s2)", "dash": True,
                            "y": [rock[e]["real"].get(key) if e in rock else None for e in evals]}]
            out.append(chart(title, unit, evals, series))
        out.append("</div>")
        e = evals[-1]
        rows = "".join(f"<tr><td>{title}</td><td>{flat[e]['real'].get(k, 0):.4f}</td><td>{flat[e]['generated'].get(k, 0):.4f}</td>"
                       + (f"<td>{rock[e]['real'].get(k, 0):.4f}</td><td>{rock[e]['generated'].get(k, 0):.4f}</td>" if e in rock else "")
                       + "</tr>" for k, title, _ in ml if k in flat[e]["generated"])
        out.append(f"<details><summary>Table, epoch {e}</summary><table><tr><th>metric</th><th>{FL.lower()} real</th>"
                   f"<th>{FL.lower()} generated</th>" + ("<th>rock real</th><th>rock generated</th>" if e in rock else "")
                   + f"</tr>{rows}</table></details>")
        out.append(distance_section(flat, rock, evals, ml, FL))
        img = f"samples_e{e:03d}.png"
        if os.path.exists(os.path.join(run_dir, img)):
            out.append(f"<h2>Samples, epoch {e} (logit adjustment {adj})</h2><img src='{img}' alt='generated windows'>")
        if os.path.exists(os.path.join(run_dir, "real_rooms.png")):
            out.append("<h2>The same rooms, real</h2><img src='real_rooms.png' alt='real rooms'>")
    out.append(f"</main><script>{JS}</script></body></html>")
    path = os.path.join(run_dir, "progress.html")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(out))
    os.replace(tmp, path)
    return path


if __name__ == "__main__":
    print("wrote", build(sys.argv[1] if len(sys.argv) > 1 else "runs/v4_mdm"))
