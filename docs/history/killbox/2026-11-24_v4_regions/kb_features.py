"""Rebuild the report's B sample, compute candidate features per region, compare the user's confirmed killboxes
with the rest."""
import csv, json, os, random, sys
import numpy as np
from scipy import ndimage
ROOT = r'F:\SteamLibrary\steamapps\common\RimWorld\Mods\DiffusionMaps'
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import killbox_detect as kd  # noqa
import windows  # noqa

CONFIRMED = {4, 6, 10, 11, 2, 13, 14, 19, 20, 21, 22, 28, 29, 30, 32, 34, 35, 42, 44, 45}


def load_regions(path):
    rows = []
    for r in csv.DictReader(open(path, encoding='utf-8')):
        for k in ('region', 'base_cells', 'dense', 'cz', 'cx', 'killbox'):
            r[k] = int(r[k])
        for k in ('defense', 'peak', 'ratio', 'entrance'):
            r[k] = float(r[k])
        rows.append(r)
    return rows


def features(r, cfg, vocab):
    kd._init(cfg, vocab)
    cfg_, cats, rt = kd._c
    e = np.load(os.path.join(ROOT, 'data', 'extract', r['sid'] + '.npz'))
    cat = cats.grid(e); ids = cats.ids
    rock = windows.rock_mask(e, cat, ids[cfg['categories'][0]['name']])
    walls = (e['edifice_flag'] & 3) > 0
    doors = (e['edifice_flag'] & 2) > 0
    L = {}
    rt.assign(e, cat, walls | rock, e['valid'], L)
    base = walls | (L['room_type'][L['lab']] > 0)
    hull = ndimage.binary_fill_holes(ndimage.binary_closing(base, iterations=kd.CLOSE, border_value=0) | base)
    valid = e['valid'].astype(bool)
    zz, xx = np.ogrid[:cat.shape[0], :cat.shape[1]]
    d2 = (zz - r['cz']) ** 2 + (xx - r['cx']) ** 2
    reg = d2 <= kd.R ** 2
    traps, turrets, cover = (cat == ids['trap']), (cat == ids['turret']), (cat == ids['cover'])
    embr = cat == ids['embrasure']
    open_ = valid & ~walls & ~rock
    # corridor: open cells whose distance to a wall/rock/invalid is small
    dist_open = ndimage.distance_transform_cdt(open_, metric='taxicab')
    hard = traps | turrets
    f = {}
    f['traps'] = int((traps & reg).sum()); f['turrets'] = int((turrets & reg).sum()); f['cover'] = int((cover & reg).sum())
    f['trap_share'] = f['traps'] / max(f['traps'] + f['turrets'], 1)
    f['walls_in_region'] = float((walls & reg).sum() / reg.sum())
    f['embr_in_region'] = int((embr & reg).sum())
    f['hard_in_corridor'] = float(((dist_open <= 2) & hard & reg).sum() / max((hard & reg).sum(), 1))
    f['median_width'] = float(np.median(dist_open[hard & reg])) if (hard & reg).any() else 0
    f['inside_hull'] = float((hull & hard & reg).sum() / max((hard & reg).sum(), 1))
    # enclosure: share of the region's open cells not connected to outside within the region except via few cells
    f['hard_rows'] = 0
    # trap pack size: largest connected group of traps (8-conn) in the region
    labt, n = ndimage.label(traps & reg, structure=np.ones((3, 3)))
    f['largest_trap_group'] = int(np.bincount(labt.ravel())[1:].max()) if n else 0
    f['trap_groups'] = int(n)
    # open area of the region (cells free to walk): small in corridors / funnels
    f['open_share'] = float((open_ & reg).sum() / reg.sum())
    return f


cfg = dict(windows.DEFAULTS)
cfg.update(json.load(open(os.path.join(ROOT, 'configs', 'v4.json'), encoding='utf-8')))
vocab = json.load(open(os.path.join(ROOT, 'data', 'extract', 'vocab.json'), encoding='utf-8'))
regions = load_regions(os.path.join(ROOT, 'data', 'killbox', '2026-11-24_v4_regions', 'regions.csv'))
# same selection as kd.report
rng = random.Random(7)
kb = [r for r in regions if r['killbox']]
top = sorted(kb, key=lambda r: -r['dense'] * r['ratio'])[:12]
rest = [r for r in kb if r not in top]
sample = rng.sample(rest, min(48, len(rest)))
rows = []
for i, r in enumerate(sample, 1):
    f = features(r, cfg, vocab)
    f.update(label=f'B{i}', yes=i in CONFIRMED, dense=r['dense'], ratio=r['ratio'], entrance=r['entrance'],
             defense=r['defense'], sid=r['sid'], region=r['region'])
    rows.append(f)
json.dump(rows, open(os.path.join(ROOT, 'data', 'killbox', '2026-11-24_v4_regions', 'b_sample_labels.json'), 'w'), indent=1)
keys = [k for k in rows[0] if k not in ('label', 'yes', 'sid', 'region', 'hard_rows')]
print(f"{'feature':20} {'killbox (20)':>14} {'not (28)':>10}   per card (K = confirmed)")
for k in keys:
    y = [r[k] for r in rows if r['yes']]; n = [r[k] for r in rows if not r['yes']]
    print(f"{k:20} {np.median(y):14.2f} {np.median(n):10.2f}")
print()
for r in sorted(rows, key=lambda r: -r['largest_trap_group']):
    print(f"{r['label']:4} {'K' if r['yes'] else '.'} dense {r['dense']:3} ratio {r['ratio']:5.1f} traps {r['traps']:3} turrets {r['turrets']:3} "
          f"cover {r['cover']:3} trapgrp {r['largest_trap_group']:3} corridor {r['hard_in_corridor']:.2f} width {r['median_width']:.0f} "
          f"walls {r['walls_in_region']:.2f} open {r['open_share']:.2f} inside {r['inside_hull']:.2f} ent {r['entrance']}")
