"""Does the installed wall model already build around real terrain the way players did? (docs/PLAN_v3.md, Terrain)

For blueprints whose terrain reproduces (data/terrain_verified.txt, tools/terrain_score.py --verified), a 64x64 window
is cut where the blueprint has the most walls next to mountain. The model gets that window's regenerated terrain the
way the game builds its inputs (Source/LayoutPlacer.cs, LayoutGenerator.cs):
  rock     M m r (natural rock); its outer DIG cells (4-steps from open ground) are left free and the rest fixed (cond 1)
  blocked  not rock and natural roof (C c), soft ground (,), water (W w), or outside the blueprint's rectangle (cond 2)
and the real window's density bucket, whole = 1, the game's sampler (logit bias, temperature 1, Gumbel confidence noise).
The same measures are taken on the players' walls (walls and doors from the snapshot) and on the samples:
  walls          wall and door cells per window
  near_rock      share of the walls on free ground within 2 cells of rock (hugging the mountain face)
  in_rock        share of the walls on rock cells (dug in); in_rock_deep: rock deeper than DIG, which the model can't reach
  near_water     share of the walls on free ground within 2 cells of water; on_water: walls on water (bridges)
  near_rock_lift near_rock / the share of free cells that are near rock (1 = no preference)

Usage (CPU; WSL venv): python -u train/terrain_quick_check.py [--n 30] [--samples 4] [--model Models/v4_mdm]
Writes runs/terrain_quick_check/{summary.txt, sheet.png, windows.txt}.
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import onnxruntime as ort
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROCK, SOFT, WATER, CAVE = set("Mmr"), set(","), set("Ww"), set("Cc")
DIG = 3
W = 64


def load_grids(name):
    """terrain rows (z ascending) and the blueprint side ('#' wall/door, R roof only, o roofed things, '.' things), both
    [z][x]; the side file is north up, '~' rows not downloaded."""
    terr = [l for l in open(os.path.join(ROOT, 'data/terrain', name + '.txt'), encoding='utf-8').read().split('\n')[1:] if l]
    side = [l.split(' | ')[0] for l in open(os.path.join(ROOT, 'data/terrain_check', name + '.txt'), encoding='utf-8')
            if ' | ' in l][::-1]
    h, w = len(terr), max(map(len, terr))
    t = np.array([list(r.ljust(w, '?')) for r in terr])
    b = np.array([list(r.ljust(w, ' ')) for r in side[:h]])
    return t, b


def pick_window(t, b):
    """lower-left corner (z, x) of the W x W window (may reach past the rectangle) with the most walls near rock."""
    rock = np.isin(t, list(ROCK))
    near = ndimage.binary_dilation(rock, iterations=3)
    score = ((b == '#') & near).astype(np.float32) + 0.2 * (b == '#')
    h, w = t.shape
    best, at = -1, (0, 0)
    for z in range(min(0, h - W), max(1, h - W + 1), 4):
        for x in range(min(0, w - W), max(1, w - W + 1), 4):
            s = score[max(z, 0):z + W, max(x, 0):x + W].sum()
            if s > best:
                best, at = s, (z, x)
    return at


def crop(a, z, x, fill):
    out = np.full((W, W), fill, a.dtype)
    h, w = a.shape
    z0, x0 = max(z, 0), max(x, 0)
    z1, x1 = min(z + W, h), min(x + W, w)
    if z1 > z0 and x1 > x0:
        out[z0 - z:z1 - z, x0 - x:x1 - x] = a[z0:z1, x0:x1]
    return out


def conditions(t):
    rock = np.isin(t, list(ROCK))
    blocked = ~rock & (np.isin(t, list(SOFT | WATER | CAVE)) | (t == '?'))
    open_ = ~rock & ~blocked
    # rock within DIG 4-steps of open ground is free (game: LayoutGenerator.DigZone)
    dist = ndimage.distance_transform_cdt(~open_, metric='taxicab')
    cond = np.zeros(t.shape, np.int64)
    cond[rock & (dist > DIG)] = 1
    cond[blocked] = 2
    return cond, rock, blocked, rock & (dist > DIG)


def sample(sess, meta, cond, density, rng, n):
    """The game's sampler (Source/LayoutModel.cs Sample, not deterministic) for n windows on the same inputs."""
    C = meta['num_classes']
    mask = meta['mask_token']
    bias = np.array(meta.get('logit_bias') or [0] * C, np.float32)
    bias[[int(k) for k, v in meta['categories'].items() if v == 'bridge']] = -30  # no bridges (game default)
    temp = max(meta['sampler']['temperature'], 1e-6)
    steps, noise = meta['sampler']['steps'], meta['sampler']['conf_noise']
    condn = np.repeat(cond[None], n, 0)
    x = np.where(condn > 0, 0, mask).astype(np.int64)
    start = (x == mask).reshape(n, -1).sum(1)
    for k in range(steps):
        masked = x == mask
        ratio = masked.reshape(n, -1).mean(1).astype(np.float32)
        logits = sess.run(None, {'tokens': x, 'ratio': ratio, 'cond': condn, 'density': np.full(n, density, np.int64),
                                 'whole': np.ones(n, np.int64)})[0].transpose(0, 2, 3, 1)
        l = (logits + bias) / temp
        l = l - l.max(-1, keepdims=True)
        p = np.exp(l)
        p /= p.sum(-1, keepdims=True)
        u = rng.random(p.shape[:3])[..., None]
        pick = np.minimum((p.cumsum(-1) < u).sum(-1), C - 1)
        conf = np.log(np.take_along_axis(p, pick[..., None], -1)[..., 0] + 1e-30)
        conf = conf + noise * (1 - (k + 1) / steps) * -np.log(-np.log(np.maximum(rng.random(conf.shape), 1e-20)))
        conf = np.where(masked, conf, np.inf)
        keep = np.floor(math.cos((k + 1) / steps * math.pi / 2) * start).astype(np.int64)
        flat = conf.reshape(n, -1)
        kth = np.take_along_axis(np.sort(flat, 1), np.minimum(keep, flat.shape[1] - 1)[:, None], 1)
        stay = (flat < kth).reshape(x.shape) & (keep > 0)[:, None, None]
        x = np.where(masked & ~stay, pick, x)
    return x


def measures(walls, t, rock, blocked, deep):
    water = np.isin(t, list(WATER))
    free = ~rock & ~blocked
    near_rock = free & ndimage.binary_dilation(rock, iterations=2)
    near_water = free & ndimage.binary_dilation(water, iterations=2)
    n = walls.sum()
    share = lambda m: float((walls & m).sum() / n) if n else float('nan')
    base = near_rock.sum() / max(free.sum(), 1)
    return dict(walls=int(n), near_rock=share(near_rock), in_rock=share(rock), in_rock_deep=share(deep),
                near_water=share(near_water), on_water=share(water),
                near_rock_lift=share(near_rock) / base if base and n else float('nan'))


def main():
    global DIG
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--model', default='Models/v4_mdm')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--dig', type=int, default=3, help='dig band (game: 3); larger frees more rock')
    a = ap.parse_args()
    DIG = a.dig
    meta = json.load(open(os.path.join(ROOT, a.model, 'model_meta.json')))
    sess = ort.InferenceSession(os.path.join(ROOT, a.model, 'model.onnx'), providers=['CPUExecutionProvider'])
    wall_ids = [int(k) for k, v in meta['categories'].items() if v in ('wall', 'door')]
    struct_ids = [int(k) for k, v in meta['categories'].items() if v in ('wall', 'door', 'fence', 'wall_mounted', 'embrasure')]
    names = [l.strip() for l in open(os.path.join(ROOT, 'data/terrain_verified.txt'), encoding='utf-8') if l.strip()]
    random.Random(a.seed).shuffle(names)
    rng = np.random.default_rng(a.seed)
    out = os.path.join(ROOT, 'runs/terrain_quick_check' + ('' if a.dig == 3 else f'_dig{a.dig}'))
    os.makedirs(out, exist_ok=True)
    rows, sheet, sheet_cond, labels, text = [], [], [], [], []
    inv = {v: int(k) for k, v in meta['categories'].items()}
    for name in names:
        if len(rows) >= a.n:
            break
        t, b = load_grids(name)
        z, x = pick_window(t, b)
        tw, bw = crop(t, z, x, '?'), crop(b, z, x, ' ')
        cond, rock, blocked, deep = conditions(tw)
        real = bw == '#'
        if real.sum() < 40 or rock.sum() < 100 or (~rock & ~blocked).sum() < 400:
            continue  # too little base or mountain in the window to say anything
        share = real.sum() / (W * W)
        density = int(np.searchsorted(meta['density_edges'], share, side='right'))
        gen = sample(sess, meta, cond, density, rng, a.samples)
        r = dict(name=name, density=density, real=measures(real, tw, rock, blocked, deep),
                 gen=[measures(np.isin(g, wall_ids), tw, rock, blocked, deep) for g in gen])
        rows.append(r)
        print(f"{name[:8]} density {density}  real {r['real']['walls']:4} walls, near rock {r['real']['near_rock']:.2f}, "
              f"in rock {r['real']['in_rock']:.2f}  |  model " +
              ', '.join(f"{g['walls']}/{g['near_rock']:.2f}/{g['in_rock']:.2f}" for g in r['gen']), flush=True)
        if len(rows) <= 12:
            # real: walls as wall, roofed things as untyped room, other things as floor
            rc = np.zeros((W, W), np.int64)
            rc[bw == '.'] = inv['floor']
            rc[bw == 'o'] = inv['room_untyped']
            rc[bw == 'R'] = 0
            rc[real] = inv['wall']
            sheet += [rc, gen[0], gen[1] if len(gen) > 1 else gen[0]]
            # the real side shows terrain as the game sees it (rock incl. the dig band as rock)
            rc_cond = np.where(rock, 1, np.where(blocked, 2, 0))
            sheet_cond += [rc_cond, cond, cond]
            labels += [name[:8] + ' real', 'model', 'model']
            text.append(f"== {name}  window z={z} x={x}  density {density}\n" +
                        render.ascii_sheet(np.stack([rc, gen[0]]), {int(k): v for k, v in meta['chars'].items()},
                                           cond=[rc_cond, cond]))
    keys = ['walls', 'near_rock', 'near_rock_lift', 'in_rock', 'in_rock_deep', 'near_water', 'on_water']
    real = {k: np.nanmean([r['real'][k] for r in rows]) for k in keys}
    gen = {k: np.nanmean([g[k] for r in rows for g in r['gen']]) for k in keys}
    lines = [f"terrain quick check, {a.model}, {len(rows)} windows of {W}x{W} from data/terrain_verified.txt, "
             f"{a.samples} samples each (dig band {DIG}, whole 1, density from the real window)",
             f"{'measure':16} {'players':>8} {'model':>8}"]
    lines += [f"{k:16} {real[k]:8.3f} {gen[k]:8.3f}" for k in keys]
    water_rows = [r for r in rows if not math.isnan(r['real']['near_water']) and (r['real']['near_water'] > 0 or any(g['near_water'] > 0 for g in r['gen']))]
    lines.append(f"windows with walls near water (either side): {len(water_rows)}")
    s = '\n'.join(lines)
    print(s)
    open(os.path.join(out, 'summary.txt'), 'w', encoding='utf-8').write(s + '\n')
    open(os.path.join(out, 'windows.txt'), 'w', encoding='utf-8').write('\n'.join(text))
    json.dump(rows, open(os.path.join(out, 'rows.json'), 'w'), indent=1)
    if sheet:
        # columns: players' window, two samples; rows top to bottom in the order printed
        render.png_sheet(np.stack(sheet), {int(k): v for k, v in meta['categories'].items()}, os.path.join(out, 'sheet.png'),
                         cols=6, scale=4, cond=np.stack(sheet_cond))
        open(os.path.join(out, 'sheet.txt'), 'w', encoding='utf-8').write('\n'.join(labels) + '\n')
    print('done')


if __name__ == '__main__':
    main()
