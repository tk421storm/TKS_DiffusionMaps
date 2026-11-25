"""Building sizes from def XML: the game's Data folder, local mods and the workshop folder (loaded in game or not).

Usage: python -I def_sizes.py [--out ../data/def_sizes.csv] [--roots DIR ...]

Blueprints name many defs of mods that weren't loaded when data/blueprint_defs.csv was made; their sizes are still in
the mods' XML when the mod is installed. Every ThingDef element (tag or Class naming ThingDef) with a <defName> or a
Name attribute is read, with ParentName inheritance (Inherit="False" on <size> is ignored: sizes are never lists). A def defined in several
places keeps the last one read (versions folders are read in order, newest last). Output: def,sizeX,sizeZ,source.
"""
import argparse
import csv
import glob
import os
import re
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
WORKSHOP = os.path.normpath(os.path.join(GAME, "..", "..", "workshop", "content", "294100"))
SIZE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def xml_files(root):
    for path in glob.glob(os.path.join(root, "**", "*.xml"), recursive=True):
        p = path.replace("\\", "/")
        if "/Defs/" in p and "/Patches/" not in p and "/Languages/" not in p:
            yield path


def version_key(path):
    m = re.search(r"[\\/](\d+\.\d+)[\\/]", path)
    return (float(m.group(1)) if m else 0.0, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "def_sizes.csv"))
    ap.add_argument("--roots", nargs="*", default=[os.path.join(GAME, "Data"), os.path.join(GAME, "Mods"), WORKSHOP])
    args = ap.parse_args()
    named, defs = {}, {}            # Name -> (size, parent); defName -> (size, parent, source)
    files = []
    for root in args.roots:
        files += sorted(xml_files(root), key=version_key)
    bad = 0
    for path in files:
        try:
            tree = ET.parse(path)
        except (ET.ParseError, UnicodeDecodeError, OSError):
            bad += 1
            continue
        for el in tree.getroot():
            if not isinstance(el.tag, str) or "ThingDef" not in el.tag + el.get("Class", ""):
                continue
            s = el.find("size")
            size = None
            if s is not None and s.text:
                m = SIZE.search(s.text)
                size = (int(m.group(1)), int(m.group(2))) if m else None
            parent = el.get("ParentName")
            if el.get("Name"):
                named[el.get("Name")] = (size, parent)
            dn = el.find("defName")
            if dn is not None and dn.text:
                defs[dn.text.strip()] = (size, parent, os.path.relpath(path, GAME))

    def resolve(size, parent, depth=0):
        while size is None and parent and depth < 30:
            size, parent = named.get(parent, (None, None))
            depth += 1
        return size

    rows = []
    for d, (size, parent, src) in defs.items():
        sz = resolve(size, parent)
        if sz:
            rows.append((d, sz[0], sz[1], src))
    rows.sort()
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["def", "sizeX", "sizeZ", "source"])
        w.writerows(rows)
    print(f"{len(files)} files ({bad} unreadable), {len(defs)} defs, {len(rows)} with a size -> {args.out}")


if __name__ == "__main__":
    main()
