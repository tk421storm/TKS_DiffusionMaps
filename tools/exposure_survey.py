"""Exposed sides: does a window side where the base thins out hold the player-designed outside (docs/PLAN_v6.md)?

Slice windows (W x W at stride W/2, at least MIN_BASE base cells) over every snapshot that passes the set's filter.
Base = walls, doors and room cells (as in furniture_survey.py). Per side (N = max z, E = max x, S, W), a strip of
STRIP cells beyond the edge is compared with the window itself:
  unknown   less than half the strip was captured (outside the snapshot, or a cut-off download)
  exposed   base share in the strip < LOW x the window's base share (the base thins out)
  base      base share in the strip >= HIGH x the window's base share (more base that way)
  between   the rest
--hull labels sides by the base's hull instead (closed by 4 cells, holes filled: courtyards count as base).
Then, per side label, the defense in the window's band along that side (BAND cells deep): turret, trap and cover
cells per 1,000 band cells, embrasures per 1,000 band cells, and the share of the band's wall cells that face out
(a wall cell with no base beyond it toward that side within the band).

Usage: python -I tools/exposure_survey.py [config] [--limit N] [--workers N] [--hull]
Also paired: in windows with both an exposed side and a side with more base, the two compared directly.
Output: data/exposure/survey.json or survey_hull.json (data/; small enough for docs/history if needed) and a table on stdout.
Result 2026-11-24 (docs/PLAN_v6.md, carried over): exposed sides carry the outside wall design (1.75x the embrasures
per wall, twice the outward walls) but less defense, also paired (8.3 against 12.0 cells per side).
"""
import argparse
import collections
import json
import multiprocessing
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import categories  # noqa: E402
import rooms  # noqa: E402
import windows  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STRIP, BAND, MIN_BASE = 16, 16, 150
HULL = False      # --hull: label sides by the base's hull (closed by CLOSE cells, holes filled) instead of base cells
CLOSE = 4
LOW, HIGH = 0.25, 0.5
SIDES = ("N", "E", "S", "W")
_cfg = _cats = _rooms = None


def _init(cfg, vocab, hull=False):
    global _cfg, _cats, _rooms, HULL
    _cfg, HULL = cfg, hull
    _cats = categories.Categories(cfg, vocab)
    _rooms = rooms.RoomTyper(cfg, vocab, _cats)


def turned(a, side):
    """a turned so that `side` is at the top (max z = last row)."""
    k = {"N": 0, "E": -1, "S": 2, "W": 1}[side]
    return np.rot90(a, k)   # rot90(a, -1) turns clockwise in (row, col) = (z, x): the E column (max x) becomes the last row


def survey_one(path):
    cats, cfg = _cats, _cfg
    e = np.load(path)
    cat = cats.grid(e)
    empty_id = cats.ids[cfg["categories"][0]["name"]]
    rock = windows.rock_mask(e, cat, empty_id)
    walls = (e["edifice_flag"] & 3) > 0
    L = {}
    _rooms.assign(e, cat, walls | rock, e["valid"], L)
    base = walls | (L["room_type"][L["lab"]] > 0)
    # what the side labels measure: base cells, or (--hull) the base's hull, so courtyards and compounds count as inside
    side_base = ndimage.binary_fill_holes(ndimage.binary_closing(base, iterations=CLOSE, border_value=0) | base) if HULL else base
    valid = e["valid"].astype(bool)
    ids = cats.ids
    defense = np.isin(cat, [ids[n] for n in ("turret", "trap", "cover")])
    embr = cat == ids["embrasure"]
    W = cfg["window"]
    H, X = base.shape
    # label -> band cells, defense in band, embrasures, walls, outward walls, sides, captured strip cells, defense in strip
    out = collections.defaultdict(lambda: np.zeros(8, np.float64))
    per_window = collections.Counter()
    for z in range(0, max(H - W, 0) + 1, W // 2):
        for x in range(0, max(X - W, 0) + 1, W // 2):
            win = base[z:z + W, x:x + W]
            if win.shape != (W, W) or win.sum() < MIN_BASE:
                continue
            share = side_base[z:z + W, x:x + W].mean()
            labels, side_def, side_emb = [], [], []
            for side in SIDES:
                # a (W + STRIP) x W block holding the window and the strip beyond `side`, turned so the strip is on top
                pad = lambda a, fill: np.pad(a, STRIP, constant_values=fill)[z:z + W + 2 * STRIP, x:x + W + 2 * STRIP]
                bb, vv = turned(pad(side_base, False), side), turned(pad(valid, False), side)
                strip_d = turned(pad(defense, False), side)[-STRIP:, STRIP:-STRIP]
                strip_b, strip_v = bb[-STRIP:, STRIP:-STRIP], vv[-STRIP:, STRIP:-STRIP]
                if strip_v.mean() < 0.5:
                    label = "unknown"
                else:
                    s = strip_b[strip_v].mean()
                    label = "exposed" if s < LOW * share else "base" if s >= HIGH * share else "between"
                labels.append(label)
                # the window's band along that side
                wb = turned(win, side)[-BAND:]
                wd = turned(defense[z:z + W, x:x + W], side)[-BAND:]
                we = turned(embr[z:z + W, x:x + W], side)[-BAND:]
                ww = turned(walls[z:z + W, x:x + W], side)[-BAND:]
                # outward walls: wall cells with no base above them (toward the side) within the band
                above = np.flipud(np.logical_or.accumulate(np.flipud(wb), axis=0))   # base at or above the cell
                above_strict = np.vstack([above[1:], np.zeros((1, W), bool)])
                side_def.append(wd.sum() + (strip_d & strip_v).sum())
                side_emb.append(we.sum())
                o = out[label]
                o += [wb.size, wd.sum(), we.sum(), ww.sum(), (ww & ~above_strict).sum(), 1, strip_v.sum(),
                      (strip_d & strip_v).sum()]
            per_window[sum(l == "exposed" for l in labels)] += 1
            # paired: the same window's exposed sides against its sides with more base
            ex = [d for d, l in zip(side_def, labels) if l == "exposed"]
            bs = [d for d, l in zip(side_def, labels) if l == "base"]
            if ex and bs and sum(side_def) > 0:
                a, b = np.mean(ex), np.mean(bs)
                per_window["paired_n"] += 1
                per_window["paired_exposed_def"] += a
                per_window["paired_base_def"] += b
                per_window["paired_exposed_more"] += a > b
                per_window["paired_base_more"] += b > a
                ee = np.mean([d for d, l in zip(side_emb, labels) if l == "exposed"])
                eb = np.mean([d for d, l in zip(side_emb, labels) if l == "base"])
                per_window["paired_exposed_emb"] += ee
                per_window["paired_base_emb"] += eb
            per_window["unknown_" + str(sum(l == "unknown" for l in labels))] += 1
    return {k: v.tolist() for k, v in out.items()}, dict(per_window)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=os.path.join(HERE, "..", "configs", "v4.json"))
    ap.add_argument("--extract", default=os.path.join(HERE, "..", "data", "extract"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hull", action="store_true", help="label sides by the base's hull instead of its cells")
    args = ap.parse_args()
    cfg = dict(windows.DEFAULTS)
    cfg.update(json.load(open(args.config, encoding="utf-8")))
    vocab = json.load(open(os.path.join(args.extract, "vocab.json"), encoding="utf-8"))
    index = json.load(open(os.path.join(args.extract, "index.json"), encoding="utf-8"))
    sids = sorted(s for s, m in index.items() if "error" not in m)
    sids, dropped = windows.snapshot_filter(sids, cfg["snapshot_filter"])
    if args.limit:
        sids = sids[:args.limit]
    print(f"{len(sids)} snapshots (filter dropped {dropped}), window {cfg['window']}, strip {STRIP}, band {BAND}", flush=True)
    total = collections.defaultdict(lambda: np.zeros(8))
    per_window = collections.Counter()
    paths = [os.path.join(args.extract, s + ".npz") for s in sids]
    with multiprocessing.Pool(args.workers, _init, (cfg, vocab, args.hull)) as pool:
        for k, (o, pw) in enumerate(pool.imap_unordered(survey_one, paths, chunksize=8), 1):
            for lab, v in o.items():
                total[lab] += np.array(v)
            per_window.update(pw)
            if k % 2000 == 0:
                print(f"  {k} snapshots", flush=True)
    nwin = sum(v for k, v in per_window.items() if isinstance(k, int))
    per_window = collections.Counter({k: v for k, v in per_window.items()})
    print(f"\n{nwin} windows with at least {MIN_BASE} base cells")
    print("side labels:", {lab: int(v[5]) for lab, v in total.items()})
    print("windows by exposed sides:", {k: v for k, v in sorted((k, v) for k, v in per_window.items() if isinstance(k, int))})
    print("windows by unknown sides:", {k: v for k, v in sorted((k, v) for k, v in per_window.items()
                                         if not isinstance(k, int) and k.startswith("unknown"))})
    n = per_window["paired_n"]
    if n:
        print(f"\npaired (windows with defense and both an exposed side and a side with more base): {n}")
        print(f"  defense cells per side (band + strip): exposed {per_window['paired_exposed_def'] / n:.1f}, "
              f"more base {per_window['paired_base_def'] / n:.1f}; exposed side has more in "
              f"{per_window['paired_exposed_more'] / n:.0%}, the base side in {per_window['paired_base_more'] / n:.0%}")
        print(f"  embrasure cells per side (band): exposed {per_window['paired_exposed_emb'] / n:.2f}, "
              f"more base {per_window['paired_base_emb'] / n:.2f}")
    print("\nper side label: band = the window's 16 cells along that side, strip = the 16 captured cells beyond it;")
    print("defense = turret, trap and cover cells; outward walls = band wall cells with no base beyond them in the band")
    print(f"{'side label':10} {'sides':>7} {'def/1k band':>12} {'def/1k strip':>13} {'def per side':>13} "
          f"{'embr/1k walls':>14} {'walls/1k band':>14} {'outward':>8} {'def/100 outward walls':>22}")
    for lab in ("exposed", "between", "base", "unknown"):
        if lab not in total:
            continue
        cells, d, em, w, ow, n, sc, sd = total[lab]
        print(f"{lab:10} {int(n):7} {1000 * d / cells:12.2f} {1000 * sd / max(sc, 1):13.2f} {(d + sd) / n:13.1f} "
              f"{1000 * em / max(w, 1):14.1f} {1000 * w / cells:14.1f} {ow / max(w, 1):8.1%} {100 * (d + sd) / max(ow, 1):22.1f}")
    os.makedirs(os.path.join(HERE, "..", "data", "exposure"), exist_ok=True)
    json.dump({"totals": {k: v.tolist() for k, v in total.items()}, "per_window": {str(k): float(v) for k, v in per_window.items()},
               "strip": STRIP, "band": BAND, "min_base": MIN_BASE, "low": LOW, "high": HIGH, "snapshots": len(sids)},
              open(os.path.join(HERE, "..", "data", "exposure", "survey_hull.json" if args.hull else "survey.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
