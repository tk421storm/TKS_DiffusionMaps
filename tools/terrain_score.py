"""Scores the in-game terrain check's output (data/terrain/, data/terrain_check/): does a blueprint's terrain reproduce?

Mountain, per blueprint: recall = share of its roof-only cells (unmined mountain) that are mountain on the regenerated
map; open = share of its open cells (no roof, nothing on them) that are mountain there; score = recall - open, a match
at 0.6 or more. Judgeable: at least 30 roof-only cells and 2% mountain.

Water: nothing but bridges goes on water in RimWorld (water has no Light/Heavy affordance, shallow water included), so
the blueprint's solid cells (buildings, floors, stored land terrain) on water here mean the map didn't reproduce.
water score = 1 - (solid share of the water cells here) / (solid share of the land cells here); a match at 0.9 or more.
Judgeable when a mismatch would show: at least 2% water here and 10 solid cells expected on it by chance.
Water alone is a weak test (2026-11-24: where both are judgeable it agrees with the mountain verdict 140 of 206 times;
a third of the water matches are mountain non-matches, and mountain matches fail it on shallow water: rivers and
coasts regenerate less exactly, and some mods fill water). So it only vetoes: verified = mountain match and not
contradicted by water (water judgeable and below 0.5).

Prints per world (seed, coverage) by era (RealRuins 2.2.x = RimWorld 1.6), the mountain match rate per RealRuins
version, how the mountain and water verdicts agree, and the water score histogram. With --list, every judgeable
blueprint's line; --verified writes the verified names to data/terrain_verified.txt.

Usage: python tools/terrain_score.py [seed ...] [--list] [--verified]
"""
import csv, glob, gzip, os, re, sys, collections
import xml.etree.ElementTree as ET

MT = set("MmrCc")
WATER = set("Ww")
# buildings that may stand on water (waterproof conduits, watermills, fishing and docks) or on bridges
WATER_OK = re.compile(r'Waterproof|Watermill|Fish|Dock|Pier|Bridge|WellInlet', re.I)
ver = {r['name']: (r['version'], r['biome'], r['mapSize']) for r in csv.DictReader(open('data/blueprint_wealth.csv', encoding='utf-8'))}
DEFS = {(r['kind'], r['def']): r for r in csv.DictReader(open('data/blueprint_defs.csv', encoding='utf-8'))}
# blueprints downloaded in game (RealRuins' own folder, read by the terrain check too) aren't in the table
GAME_DIR = os.path.join(os.environ.get('USERPROFILE', ''), 'AppData', 'LocalLow', 'Ludeon Studios', 'RimWorld by Ludeon Studios', 'RealRuins')
_paths = None

args = [a for a in sys.argv[1:] if not a.startswith('--')]
LIST = '--list' in sys.argv
VERIFIED = '--verified' in sys.argv


def bp_path(name):
    global _paths
    p = os.path.join('data/raw', name + '.bp')
    if os.path.exists(p):
        return p
    if _paths is None:
        _paths = {f: os.path.join(r, f) for r, _, fs in os.walk(GAME_DIR) for f in fs if f.endswith('.bp')}
    return _paths.get(name + '.bp')


def read_bp(name):
    p = bp_path(name)
    if not p:
        return None
    raw = open(p, 'rb').read()
    if raw[:2] == bytes([0x1f, 0x8b]):
        raw = gzip.decompress(raw)
    return raw


def version_of(name):
    if name in ver:
        return ver[name][0]
    raw = read_bp(name)
    if raw is None:
        return '?'
    m = re.search(r'version="([^"]*)"', raw[:2000].decode('utf-8', 'replace'))
    return m.group(1) if m else '?'


def terrain_kind(d):
    """bridge, water or land (floors and stored natural ground alike)."""
    if 'Bridge' in d:
        return 'bridge'
    if 'Water' in d or d == 'Marsh':
        return 'water'
    return 'land'


def water_stats(name, grid):
    """(solid cells on land here, land cells, solid cells on water here, water cells) or None."""
    raw = read_bp(name)
    if raw is None:
        return None
    # downloads are often cut off mid-file (as the in-game reader expects): keep the cells read before the cut
    parser = ET.XMLPullParser(['end'])
    cells = []
    try:
        parser.feed(raw)
        for _, el in parser.read_events():
            if el.tag == 'cell':
                cells.append(el)
    except ET.ParseError:
        pass
    solid, wet = set(), set()
    for cell in cells:
        xz = int(cell.get('x', -1)), int(cell.get('z', -1))
        for e in cell:
            if e.tag == 'terrain':
                (solid if terrain_kind(e.get('def', '')) == 'land' else wet).add(xz)
            elif e.tag == 'item':
                d = e.get('def', '')
                r = DEFS.get(('thing', d))
                if r and r['category'] == 'Building' and not WATER_OK.search(d):
                    solid.add(xz)
    solid -= wet  # things on a bridge are fine
    rows = max([z for _, z in solid | wet], default=-1) + 1  # an incomplete download stops early
    sl = land = sw = wc = 0
    for z in range(min(rows, len(grid))):
        for x, g in enumerate(grid[z]):
            on = g in WATER
            wc += on
            land += not on
            if (x, z) in solid:
                sw += on
                sl += not on
    return sl, land, sw, wc


def water_verdict(st):
    """(judgeable, score)"""
    if not st:
        return False, None
    sl, land, sw, wc = st
    if not land or not sl or not wc:
        return False, None
    rate = sl / land
    return wc >= 0.02 * (land + wc) and rate * wc >= 10, 1 - (sw / wc) / rate


worlds = collections.defaultdict(list)
for f in glob.glob('data/terrain/*.txt'):
    lines = open(f, encoding='utf-8').read().split('\n')
    m = re.search(r'seed=(\S+) coverage=(\S+)', lines[0])
    name = os.path.basename(f)[:-4]
    if args and m.group(1) not in args:
        continue
    side = os.path.join('data/terrain_check', name + '.txt')
    if not os.path.exists(side):
        continue
    ro = hit = op = opm = cells = mnt = 0
    for line in open(side, encoding='utf-8'):
        if ' | ' not in line:
            continue
        a, b = line.rstrip('\n').split(' | ', 1)
        for ca, cb in zip(a, b):
            if ca == '~':
                continue
            cells += 1
            mnt += cb in MT
            if ca == 'R':
                ro += 1
                hit += cb in MT
            elif ca == ' ':
                op += 1
                opm += cb in MT
    mj = ro >= 30 and mnt >= 0.02 * max(cells, 1)
    ms = hit / ro - (opm / op if op else 0) if ro else None
    wj, ws = water_verdict(water_stats(name, [l for l in lines[1:] if l]))
    worlds[(m.group(1), m.group(2))].append(dict(name=name, v=version_of(name), mj=mj, ms=ms, wj=wj, ws=ws))

era = lambda v: '2.2 (1.6)' if v.startswith('2.2') else 'older'
mmatch = lambda r: r['mj'] and r['ms'] >= 0.6
wmatch = lambda r: r['wj'] and r['ws'] >= 0.9
verified = lambda r: mmatch(r) and not (r['wj'] and r['ws'] < 0.5)
for w, rows in sorted(worlds.items(), key=lambda kv: -len(kv[1])):
    print(f'\n== {w[0]} coverage {w[1]}: {len(rows)} compared')
    by_era = collections.defaultdict(list)
    for r in rows:
        by_era[era(r['v'])].append(r)
        if LIST and (r['mj'] or r['wj']):
            ms = f"{r['ms']:+.2f}" if r['mj'] else '   - '
            ws = f"{r['ws']:+.2f}" if r['wj'] else '   - '
            print(f"  {r['name'][:8]} {r['v']:12} mountain {ms}  water {ws}")
    for e, rs in by_era.items():
        n = len
        print(f"  {e}: {n(rs)} compared; mountain {sum(r['mj'] for r in rs)} judgeable, {sum(map(mmatch, rs))} match; "
              f"water {sum(r['wj'] for r in rs)} judgeable, {sum(map(wmatch, rs))} match; "
              f"neither judgeable {sum(not r['mj'] and not r['wj'] for r in rs)}; "
              f"verified (mountain match, water doesn't contradict) {sum(map(verified, rs))}")

chosen = [r for rs in worlds.values() for r in rs]
print("\nmountain match by RealRuins version (judgeable only):")
by = collections.defaultdict(lambda: [0, 0])
for r in chosen:
    if r['mj']:
        by[r['v']][0] += 1
        by[r['v']][1] += mmatch(r)
for v, (n, m) in sorted(by.items(), key=lambda kv: -kv[1][0])[:8]:
    print(f'  {v:14} {m:3}/{n:3}')

print("\nmountain verdict vs water verdict (both judgeable):")
agree = collections.Counter((mmatch(r), wmatch(r)) for r in chosen if r['mj'] and r['wj'])
for (mm, wm), n in sorted(agree.items(), reverse=True):
    print(f"  mountain {'match' if mm else 'no   '}  water {'match' if wm else 'no   '}  {n}")

print("\nwater score (judgeable), mountain-matched blueprints / the rest:")
hist = collections.defaultdict(lambda: [0, 0])
for r in chosen:
    if r['wj']:
        hist[max(-1.0, min(0.9, int(r['ws'] * 10 + 100) / 10 - 10))][0 if mmatch(r) else 1] += 1
for k in sorted(hist):
    a, b = hist[k]
    print(f'  {k:+.1f}  {a:4} {b:4}  ' + '#' * (a // 3) + '|' + '.' * (b // 3))

if VERIFIED:
    names = sorted(r['name'] for r in chosen if verified(r))
    open('data/terrain_verified.txt', 'w', encoding='utf-8').write('\n'.join(names) + '\n')
    print(f'\n{len(names)} names written to data/terrain_verified.txt')
