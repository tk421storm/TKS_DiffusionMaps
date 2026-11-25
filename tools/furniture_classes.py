"""Apply a furniture class config (configs/furniture_v1.json) to the survey's defs.csv and write a review.

Usage: python -I furniture_classes.py [config] [--survey DIR]
  defaults: ../configs/furniture_v1.json, --survey ../data/furniture (from furniture_survey.py)

Order per def: kind item or plant -> ignore; else the first name rule that matches; else (loaded defs) the first fact
rule whose flag is set; else 'ignore' for kind "other" (structure, power...) and 'unclassed' otherwise.
Writes <survey>/def_classes.csv (def -> class) and <survey>/classes_review.md (per class: pieces in rooms, footprints,
main defs and room types; then the largest unclassed defs). Both stay in data/ (derived from the blueprints).
"""
import argparse
import collections
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = re.compile(r"(\d)x(\d)")


def classify(rows, cfg):
    rules = [(re.compile(rx), c) for rx, c in cfg["rules"]]
    out = {}
    for r in rows:
        if r["kind"] in ("item", "plant"):
            out[r["def"]] = "ignore"
            continue
        c = next((c for rx, c in rules if rx.search(r["def"])), None)
        if c is None and r["kind"] != "unknown":
            c = next((c for flag, c in cfg["fact_rules"] if r.get(flag) == "1"), None)
        if c is None:
            c = "ignore" if r["kind"] == "other" else "unclassed"
        split = cfg.get("size_split", {}).get(c)
        if split and footprint(r) >= split[0]:
            c = split[1]
        out[r["def"]] = c
    return out


def footprint(r):
    """Cells the def covers: its facts, or an NxM in its name (modded defs not loaded), else 0."""
    sx, _, sz = r["size"].partition("x")
    if r["kind"] != "unknown" and sx.isdigit() and sz.isdigit():
        return int(sx) * int(sz)
    m = SIZE.search(r["def"])
    return int(m.group(1)) * int(m.group(2)) if m else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=os.path.join(HERE, "..", "configs", "furniture_v1.json"))
    ap.add_argument("--survey", default=os.path.join(HERE, "..", "data", "furniture"))
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    rows = list(csv.DictReader(open(os.path.join(args.survey, "defs.csv"), encoding="utf-8")))
    cls = classify(rows, cfg)

    with open(os.path.join(args.survey, "def_classes.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["def", "class", "kind", "in_rooms", "size"])
        for r in rows:
            w.writerow([r["def"], cls[r["def"]], r["kind"], r["in_rooms"], r["size"]])

    per = collections.defaultdict(lambda: {"pieces": 0, "defs": [], "sizes": collections.Counter(),
                                           "rooms": collections.Counter(), "unknown": 0})
    for r in rows:
        n = int(r["in_rooms"])
        if not n:
            continue
        p = per[cls[r["def"]]]
        p["pieces"] += n
        p["defs"].append((n, r["def"], r["size"] if r["kind"] != "unknown" else "?"))
        if r["kind"] == "unknown":
            p["unknown"] += n
        else:
            sx, sz = (r["size"].split("x") + ["", ""])[:2]
            if sx and sz:
                a, b = sorted((int(sx), int(sz)))
                p["sizes"][f"{a}x{b}"] += n
        for part in r["top_rooms"].split("; "):
            if part:
                room, k = part.rsplit(" ", 1)
                p["rooms"][room] += int(k)

    placed = {c: p for c, p in per.items() if c not in ("ignore", "unclassed")}
    total_placed = sum(p["pieces"] for p in placed.values())
    fur_total = sum(int(r["in_rooms"]) for r in rows if r["kind"] == "furniture")
    fur_classed = sum(int(r["in_rooms"]) for r in rows if r["kind"] == "furniture" and cls[r["def"]] not in ("ignore", "unclassed"))
    fur_unclassed = sum(int(r["in_rooms"]) for r in rows if r["kind"] == "furniture" and cls[r["def"]] == "unclassed")
    unk_classed = sum(int(r["in_rooms"]) for r in rows if r["kind"] == "unknown" and cls[r["def"]] not in ("ignore", "unclassed"))
    L = [f"# Furniture classes review ({cfg['name']})", "",
         f"{len(placed)} classes; {total_placed:,} pieces in typed rooms get a class "
         f"({unk_classed:,} of them from defs not loaded in the def table, by name only).", "",
         f"Loaded furniture defs: {fur_classed / fur_total:.1%} of pieces classed, {fur_unclassed / fur_total:.1%} unclassed, "
         f"the rest ignored.", "",
         "| class | pieces | share | footprints (loaded defs) | main room types | main defs |", "|---|---|---|---|---|---|"]
    for c, p in sorted(placed.items(), key=lambda kv: -kv[1]["pieces"]):
        sz = sum(p["sizes"].values()) or 1
        sizes = ", ".join(f"{k} {v / sz:.0%}" for k, v in p["sizes"].most_common(3))
        rt = sum(p["rooms"].values()) or 1
        rooms = ", ".join(f"{k} {v / rt:.0%}" for k, v in p["rooms"].most_common(3))
        defs = ", ".join(f"{d} ({n:,})" for n, d, _ in sorted(p["defs"], reverse=True)[:6])
        L.append(f"| {c} | {p['pieces']:,} | {p['pieces'] / total_placed:.1%} | {sizes} | {rooms} | {defs} |")
    L += ["", "## Largest unclassed defs (pieces in typed rooms)", "", "| def | kind | pieces | size | rooms |", "|---|---|---|---|---|"]
    unc = sorted((r for r in rows if cls[r["def"]] == "unclassed"), key=lambda r: -int(r["in_rooms"]))
    for r in unc[:80]:
        L.append(f"| {r['def']} | {r['kind']} | {int(r['in_rooms']):,} | {r['size']} | {r['top_rooms']} |")
    L += ["", "## Largest ignored defs that are furniture-kind (check nothing important is dropped)", "",
          "| def | pieces | designation | rooms |", "|---|---|---|---|"]
    ign = sorted((r for r in rows if cls[r["def"]] == "ignore" and r["kind"] == "furniture"), key=lambda r: -int(r["in_rooms"]))
    for r in ign[:40]:
        L.append(f"| {r['def']} | {int(r['in_rooms']):,} | {r['designation']} | {r['top_rooms']} |")
    path = os.path.join(args.survey, "classes_review.md")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:len(placed) + 8]))
    print("wrote", path)


if __name__ == "__main__":
    main()
