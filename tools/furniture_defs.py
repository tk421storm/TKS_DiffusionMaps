"""Which defs the game may place for each furniture class: class_defs.json next to an exported furniture model.

Per class, the defs of that class (data/furniture/def_classes.csv, from tools/furniture_classes.py) by how often they
stand in rooms, up to --max per class and --cover of the class's pieces. The C# placer (Source/FurnitureModel.cs) takes
the defs loaded in the game and picks one whose footprint fits the generated piece, weighted by how often the def stands
in rooms of the room's type ("rooms": share of the def's pieces per type, from the survey's top 4 types per def; the
rest of its pieces spread evenly over the other types as "other").
Only def names and rounded shares are written, no blueprint data.

Usage: python tools/furniture_defs.py Models/f1_mdm [--max 40] [--cover 0.99]
"""
import argparse
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--cover", type=float, default=0.99)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.model_dir, "model_meta.json"), encoding="utf-8"))
    classes = meta["classes"]
    room_types = meta["room_types"]
    top = {}
    with open(os.path.join(ROOT, "data", "furniture", "defs.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["in_rooms"])
            if n and r["top_rooms"]:
                rooms = {}
                for part in r["top_rooms"].split("; "):
                    t, k = part.rsplit(" ", 1)
                    rooms[t] = int(k)
                rest = max(0, n - sum(rooms.values())) / max(1, len(room_types) - len(rooms))
                top[r["def"]] = ({t: round(k / n, 4) for t, k in rooms.items()}, round(rest / n, 4))
    by_class = {c: [] for c in classes}
    with open(os.path.join(ROOT, "data", "furniture", "def_classes.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["class"] in by_class and int(r["in_rooms"]) > 0:
                by_class[r["class"]].append((int(r["in_rooms"]), r["def"]))
    out = {}
    for c, rows in by_class.items():
        rows.sort(reverse=True)
        total = sum(n for n, _ in rows) or 1
        keep, acc = [], 0
        for n, d in rows[:args.max]:
            rooms, other = top.get(d, ({}, 1 / len(room_types)))
            keep.append({"def": d, "share": round(n / total, 4), "rooms": rooms, "other": other})
            acc += n
            if acc / total >= args.cover:
                break
        out[c] = keep
    path = os.path.join(args.model_dir, "class_defs.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print(f"{path}: {sum(len(v) for v in out.values())} defs for {len(out)} classes")


if __name__ == "__main__":
    main()
