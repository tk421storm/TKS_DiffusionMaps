"""Choose and download RealRuins blueprints from the author's bucket (with the author's permission).

Usage: python -I rr_fetch.py select             write data/selection.csv from data/gamemap.csv
       python -I rr_fetch.py fetch [--limit N]  download everything selected that isn't on disk yet

Selection: vanilla biomes, 2,500-40,000 cells, shortest side 40 or more, not already in data/raw. Era comes from the upload date.
  1.6 popular   worlds (seed, coverage) with at least MIN_WORLD eligible colonies, at most WORLD_CAP per world: terrain
                reproduction needs one generated world per seed, so these are the cheapest to reproduce
  1.6 any       any other eligible 1.6 upload
  1.5           layouts only; older maps can't be reproduced in 1.6
Each group holds at most TEMPERATE_SHARE of temperate forest (52% of all uploads). The random seed is fixed, so a rerun gives the
same list.

Files go to data/raw/rr_fetch, a junction to T:\\Rimworld (raw files only). The selection and data/rr_fetch.sqlite stay in data/. What
counts as downloaded is the file on disk, so if T: is lost a rerun fetches everything again. Files are written to a .part name
first, so an interrupted run leaves no partial .bp. Requests are sequential and rate limited, with backoff; the run stops after
MAX_FAILURES failures in a row.
"""
import argparse
import collections
import csv
import gzip
import io
import os
import random
import sqlite3
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RAW = os.path.join(DATA, "raw")
OUT = os.path.join(RAW, "rr_fetch")
SELECTION = os.path.join(DATA, "selection.csv")
STATUS = os.path.join(DATA, "rr_fetch.sqlite")
BUCKET = "https://realruinsv2.sfo2.digitaloceanspaces.com/"

SEED = 20261102
ERA_16, ERA_15 = "2025-07-11", "2024-04-11"
GROUPS = {"1.6_popular": 12000, "1.6_any": 12000, "1.5": 6000}
MIN_WORLD, WORLD_CAP = 20, 100
TEMPERATE_SHARE = 0.35
MIN_AREA, MAX_AREA, MIN_SIDE = 2500, 40000, 40
REQUESTS_PER_SECOND = 4
MAX_FAILURES = 25
VANILLA = {"TemperateForest", "TropicalRainforest", "BorealForest", "AridShrubland", "Desert", "Tundra", "IceSheet",
           "ExtremeDesert", "SeaIce", "ColdBog", "TemperateSwamp", "TropicalSwamp", "Grasslands", "Glowforest",
           "Scarlands", "LavaField", "GlacialPlain"}
FIELDS = ["group", "nameInBucket", "seed", "coverage", "tileId", "gameId", "biome", "mapSize", "version", "updatedAt", "width", "height"]


def local_names():
    names = set()
    for root, _, files in os.walk(RAW):
        names.update(f[:-3] for f in files if f.endswith(".bp"))
    return names


def take(rows, target, chosen, world_cap=None):
    """First rows of a shuffled list up to target, with the temperate and per-world caps."""
    out, temperate, worlds = [], 0, collections.Counter()
    for r in rows:
        if len(out) == target:
            break
        if r["nameInBucket"] in chosen:
            continue
        world = (r["seed"], r["coverage"])
        if world_cap and worlds[world] >= world_cap:
            continue
        if r["biome"] == "TemperateForest":
            if temperate >= TEMPERATE_SHARE * target:
                continue
            temperate += 1
        worlds[world] += 1
        out.append(r)
        chosen.add(r["nameInBucket"])
    return out


def select():
    have = local_names()
    era16, era15 = [], []
    with open(os.path.join(DATA, "gamemap.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d = r["updatedAt"][:10]
            if d < ERA_15 or r["biome"] not in VANILLA or r["nameInBucket"] in have:
                continue
            try:
                w, h = int(r["width"]), int(r["height"])
            except ValueError:
                continue
            if MIN_AREA <= w * h <= MAX_AREA and min(w, h) >= MIN_SIDE:
                (era16 if d >= ERA_16 else era15).append(r)
    rng = random.Random(SEED)
    rng.shuffle(era16)
    rng.shuffle(era15)
    size = collections.Counter((r["seed"], r["coverage"]) for r in era16)
    popular = [r for r in era16 if size[(r["seed"], r["coverage"])] >= MIN_WORLD]
    chosen = set()
    groups = {"1.6_popular": take(popular, GROUPS["1.6_popular"], chosen, WORLD_CAP),
              "1.6_any": take(era16, GROUPS["1.6_any"], chosen),
              "1.5": take(era15, GROUPS["1.5"], chosen)}
    with open(SELECTION, "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        out.writeheader()
        for g, rows in groups.items():
            for r in rows:
                out.writerow({**r, "group": g})
            biomes = collections.Counter(r["biome"] for r in rows)
            print(f"{g}: {len(rows)} of {GROUPS[g]}, {len({(r['seed'], r['coverage']) for r in rows})} worlds, "
                  f"biomes {[(b, n) for b, n in biomes.most_common(5)]}")
    print(f"eligible: 1.6 {len(era16)}, of which popular worlds {len(popular)}; 1.5 {len(era15)}; wrote {os.path.normpath(SELECTION)}")


def looks_like_blueprint(body):
    if body[:2] == b"\x1f\x8b":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as z:
                head = z.read(200)
        except (EOFError, OSError):
            return False
    else:
        head = body[:200]
    return b"<snapshot" in head


def fetch(limit):
    if not os.path.isdir(OUT):
        sys.exit(f"{OUT} is missing: recreate the junction to T:\\Rimworld")
    with open(SELECTION, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    db = sqlite3.connect(STATUS)
    db.execute("CREATE TABLE IF NOT EXISTS fetch (name TEXT PRIMARY KEY, status TEXT, bytes INTEGER, attempts INTEGER, at TEXT)")
    missing = {n for (n,) in db.execute("SELECT name FROM fetch WHERE status IN ('missing', 'invalid')")}
    have = local_names()
    todo = [r["nameInBucket"] for r in rows if r["nameInBucket"] not in have and r["nameInBucket"] not in missing]
    print(f"{len(rows)} selected, {len(rows) - len(todo)} done or unavailable, {len(todo)} to fetch", flush=True)
    if limit:
        todo = todo[:limit]
    gap = 1 / REQUESTS_PER_SECOND
    start = time.time()
    got = size = failures = 0
    for count, name in enumerate(todo, 1):
        began = time.time()
        status, body, attempts = "error", b"", 0
        for attempts in range(1, 6):
            try:
                req = urllib.request.Request(BUCKET + name + ".bp", headers={"User-Agent": "DiffusionMaps-rr_fetch"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = resp.read()
                status = "ok" if looks_like_blueprint(body) else "invalid"
                break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    status = "missing"
                    break
                print(f"{name}: HTTP {e.code}", flush=True)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                print(f"{name}: {e}", flush=True)
            time.sleep(min(60, 2 ** attempts))
        if status == "ok":
            path = os.path.join(OUT, name + ".bp")
            with open(path + ".part", "wb") as f:
                f.write(body)
            os.replace(path + ".part", path)
            got += 1
            size += len(body)
        failures = failures + 1 if status == "error" else 0
        db.execute("INSERT OR REPLACE INTO fetch VALUES (?, ?, ?, ?, datetime('now'))", (name, status, len(body), attempts))
        if count % 100 == 0 or count == len(todo):
            db.commit()
            rate = count / max(time.time() - start, 1e-3)
            print(f"{count}/{len(todo)}: {got} saved, {size / 2**30:.2f} GB, {rate:.1f}/s, about {(len(todo) - count) / rate / 60:.0f} min left", flush=True)
        if failures >= MAX_FAILURES:
            db.commit()
            sys.exit(f"stopping: {failures} failures in a row")
        time.sleep(max(0, gap - (time.time() - began)))
    db.commit()
    counts = dict(db.execute("SELECT status, COUNT(*) FROM fetch GROUP BY status"))
    print(f"done: {counts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["select", "fetch"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.command == "select":
        select()
    else:
        fetch(args.limit)


if __name__ == "__main__":
    main()
