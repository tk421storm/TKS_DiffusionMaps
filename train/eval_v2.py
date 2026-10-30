"""v2 evaluation (docs/PLAN_v2.md, step 4): v1_more, v2a and v2b on the same scenes, in one GPU process.

Tests (each model gets the same scenes; the first --n of each):
  free      unconditional windows against real flat windows. v2 models also get a per-room-type table
            (rooms per 100 windows, median size, share with a door) against real.
  mountain  synthetic mountains from step A (mountain_test.mountain), with no seeds and with 2 mixed seeds.
            v1/v2a: the rock shell (as the game does for them). v2b: the condition grid (rock = 1), and dig3: the
            outer 3 rock cells are left free; where the model builds there the rock is mined out, the rest stays rock.
            Measured on the centred 36x36 square with rock as wall; real reference: val windows with rock.
  water     synthetic lakes and rivers. v1/v2a: water fixed as empty (as the game does). v2b: condition 2, and for
            comparison fixed as empty. shore_wall / shore_floor: open cells next to water holding wall-like / floor.
  inpaint   real flat val windows with structure, a 32x32 hole in the middle regenerated (v1 gets the context in its
            own categories: room types as floor). seam_continued: walls entering the hole in the original that the
            model continues. v2b also on val windows with rock (inpaint_rock, condition given).
  density   v2b only: free generation per density bucket; structure share against the bucket's range.

Cross-model metrics use the v1 categories (room types and floor -> floor, embrasure -> wall, cover/trap/turret ->
empty), so all three models are measured alike.

Usage (WSL, GPU; one process because GPU processes can hang on exit):
  python -u train/eval_v2.py runs/v1_more_mdm/ckpt_best.pt:0.6 runs/v2a_mdm/ckpt_best.pt:0.5 \
      runs/v2b_mdm/ckpt_best.pt:0.5 [--n 64] [--out runs/eval_v2]
Writes <out>/<model>/<test>.{png,txt}, <out>/metrics.json, and prints the tables.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import diffusion  # noqa: E402
import metrics  # noqa: E402
import model as model_lib  # noqa: E402
import render  # noqa: E402
from inpaint_test import SQUARE, scatter_seeds  # noqa: E402
from mountain_test import mountain, seeds_off_rock  # noqa: E402
from train import ROOT  # noqa: E402

COMMON = ["empty", "door", "wall", "fence", "wall_mounted", "bridge", "floor"]   # v1 categories
CNAMES = dict(enumerate(COMMON))
CID = {v: k for k, v in CNAMES.items()}
WALL_LIKE = [CID["wall"], CID["door"], CID["fence"], CID["wall_mounted"]]
HOLE = 32


def to_common(names):
    """Lookup array: model category id -> COMMON id."""
    lut = np.zeros(max(names) + 1, np.int64)
    for i, nm in names.items():
        if nm in CID:
            lut[i] = CID[nm]
        elif nm == "embrasure":
            lut[i] = CID["wall"]
        elif nm in ("cover", "trap", "turret"):
            lut[i] = CID["empty"]
        else:
            lut[i] = CID["floor"]                    # room types
    return lut


def water(rng, w):
    """Boolean water mask: a lake (smooth blob) or a river (wavy band), 12-30% of the window."""
    target = rng.uniform(0.12, 0.3)
    if rng.random() < 0.5:
        noise = ndimage.gaussian_filter(rng.normal(size=(w, w)), 5.0)
        z, x = np.mgrid[:w, :w]
        cz, cx = rng.uniform(0.25, 0.75, 2) * w
        field = noise / noise.std() - 2.0 * np.hypot(z - cz, x - cx) / w
    else:
        t = np.linspace(0, 2 * np.pi, w)
        path = w * rng.uniform(0.3, 0.7) + w * 0.12 * np.sin(rng.uniform(0.6, 1.4) * t + rng.uniform(0, 6))
        field = -np.abs(np.arange(w)[:, None] - path[None, :])
        if rng.random() < 0.5:
            field = field.T
    return field > np.quantile(field, 1 - target)


class Model:
    def __init__(self, path, adjust, dev):
        state = torch.load(path, map_location=dev, weights_only=False)
        self.cfg, self.C = state["cfg"], state["num_classes"]
        self.names = {int(k): v for k, v in state["names"].items()}
        self.chars = {int(k): v for k, v in state["chars"].items()}
        self.ids = {v: k for k, v in self.names.items()}
        self.tag = self.cfg["name"]
        self.net = model_lib.build(self.cfg, self.C).to(dev)
        self.net.load_state_dict(state["ema"])
        self.net.eval()
        self.cond = self.cfg.get("cond_classes", 0) > 0
        self.density_edges = state.get("density_edges")
        train = data.WindowSet(os.path.join(ROOT, self.cfg["set"]), "train", "cpu")
        w, _ = train.class_weights(self.cfg["weight_power"], self.cfg["weight_cap"],
                                   self.cfg.get("weight_power_class"))
        self.bias = (-adjust * torch.log(w.clamp(min=1e-6))).to(dev)
        if "bridge" in self.ids:
            self.bias[self.ids["bridge"]] = -30.0       # as the game: no bridges on dry ground
        self.lut = to_common(self.names)
        self.typed = len([n for n in self.names.values() if n not in metrics.BASE]) > 0
        self.dev = dev

    def sample(self, n, tokens=None, keep=None, cond=None, density=None, seed=0):
        W = 48
        fixed = None
        if tokens is not None:
            fixed = (torch.from_numpy(tokens).to(self.dev), torch.from_numpy(keep).to(self.dev))
        c = torch.from_numpy(cond).to(self.dev) if cond is not None else None
        d = torch.full((n,), density, dtype=torch.long, device=self.dev) if density is not None else None
        g = torch.Generator(device=self.dev).manual_seed(seed)
        out = diffusion.sample(self.net, n, (W, W), self.C, fixed=fixed, generator=g, device=self.dev,
                               logit_bias=self.bias, cond=c, density=d, empty_id=self.ids["empty"])
        return out.cpu().numpy()

    def native(self, common_grids):
        """COMMON grids -> this model's ids (floor stays floor), for giving real context to v1."""
        back = np.array([self.ids.get(nm, self.ids["empty"]) for nm in COMMON])
        return back[common_grids]


def type_table(grids, names):
    """Per dominant room type: rooms per 100 windows, median size, share with a door."""
    ids = {v: k for k, v in names.items()}
    room_ids = [i for i, nm in names.items() if nm not in metrics.BASE]
    wl_ids = [ids[n] for n in ("wall", "door", "fence", "wall_mounted", "embrasure") if n in ids]
    rows = {}
    for c in grids:
        wl = np.isin(c, wl_ids)
        lab, k = ndimage.label(np.pad(~wl, 1, constant_values=True), metrics.FOUR)
        outside = lab[0, 0]
        lab = lab[1:-1, 1:-1]
        door_touch = ndimage.binary_dilation(c == ids["door"], metrics.FOUR)
        for r in range(1, k + 1):
            region = lab == r
            if r == outside or not region.any():
                continue
            t = c[region & np.isin(c, room_ids)]
            if not len(t):
                continue
            nm = names[int(np.bincount(t).argmax())]
            rows.setdefault(nm, []).append((int(region.sum()), bool((region & door_touch).any())))
    n = len(grids)
    return {nm: {"per100": 100 * len(v) / n, "median_size": float(np.median([a for a, _ in v])),
                 "with_door": float(np.mean([d for _, d in v]))} for nm, v in rows.items()}


def crop_metrics(grids, rock, water_mask=None):
    """Centred 36x36 square of COMMON grids; rock bounds rooms like wall but doesn't count as built."""
    lo = (grids.shape[1] - SQUARE) // 2
    sl = (slice(None), slice(lo, lo + SQUARE), slice(lo, lo + SQUARE))
    g, r = np.where(rock, CID["empty"], grids)[sl], rock[sl]
    m = metrics.compute(g, CNAMES, r.astype(np.uint8))
    built = np.isin(g, WALL_LIKE)
    m["wall_like_cells"] = float(built.sum(axis=(1, 2)).mean())
    m["floor_cells"] = float((g == CID["floor"]).sum(axis=(1, 2)).mean())
    if r.any():
        face = np.stack([ndimage.binary_dilation(x, metrics.FOUR) & ~x for x in r])
        structure = built | (g == CID["floor"])
        m["rock_edge_built"] = float((face & structure).sum() / max(1, face.sum()))
        on_rock = 0
        for c, x in zip(g, r):
            lab, _ = ndimage.label(np.pad(~(np.isin(c, WALL_LIKE) | x), 1, constant_values=True), metrics.FOUR)
            outside = lab[0, 0]
            lab = lab[1:-1, 1:-1]
            touching = np.unique(lab[ndimage.binary_dilation(x, metrics.FOUR) & ~x])
            on_rock += sum(1 for t in touching if t not in (0, outside))
        m["rooms_on_rock"] = on_rock / len(g)
    if water_mask is not None:
        wm = water_mask[sl]
        shore = np.stack([ndimage.binary_dilation(x, metrics.FOUR) & ~x for x in wm])
        m["shore_wall"] = float((shore & built).sum() / max(1, shore.sum()))
        m["shore_floor"] = float((shore & (g == CID["floor"])).sum() / max(1, shore.sum()))
    return m


def seam(orig, gen, lo, hi):
    """Of the context wall-like cells just outside the hole whose inward neighbour was wall-like in the original,
    the share whose inward neighbour is wall-like in the generated window."""
    hit = tot = 0
    wo, wg = np.isin(orig, WALL_LIKE), np.isin(gen, WALL_LIKE)
    for i in range(lo, hi):
        for (z, x, iz, ix) in ((lo - 1, i, lo, i), (hi, i, hi - 1, i), (i, lo - 1, i, lo), (i, hi, i, hi - 1)):
            m = wo[:, z, x] & wo[:, iz, ix]
            tot += int(m.sum())
            hit += int((m & wg[:, iz, ix]).sum())
    return hit / max(1, tot)


def save(out_dir, tag, test, grids, names, chars, cond=None):
    d = os.path.join(out_dir, tag)
    os.makedirs(d, exist_ok=True)
    render.png_sheet(grids, names, os.path.join(d, f"{test}.png"), cols=8, cond=cond)
    with open(os.path.join(d, f"{test}.txt"), "w", encoding="utf-8") as f:
        f.write(render.ascii_sheet(grids[:12], chars, per_row=3, cond=None if cond is None else cond[:12]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="ckpt:adjust")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "eval_v2"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n, W = args.n, 48
    lo = (W - SQUARE) // 2
    rng = np.random.default_rng(args.seed)
    res = {}

    # real references (v2_48 val; v2 names)
    val = data.WindowSet(os.path.join(ROOT, "data", "sets", "v2_48"), "val", "cpu")
    vnames, vlut = val.names, to_common(val.names)
    clean = (val.loss_mask_np | (val.cond_np > 0)).all(axis=(1, 2))      # as train.reference_metrics
    has_rock = (val.cond_np > 0).any(axis=(1, 2))
    flat, rocky = val.cells_np[clean & ~has_rock], np.nonzero(clean & has_rock)[0]
    res["real"] = {"free": metrics.compute(vlut[flat], CNAMES),
                   "mountain": crop_metrics(vlut[val.cells_np[rocky]], val.cond_np[rocky] == 1)}
    real_types = type_table(flat, vnames)

    # shared scenes
    rocks = np.stack([mountain(rng, W) for _ in range(n)])
    rock_seeds = [seeds_off_rock(rng, ["corner", "diag"], r, lo + 6, lo + SQUARE - 6) for r in rocks]
    waters = np.stack([water(rng, W) for _ in range(n)])
    water_seeds = [seeds_off_rock(rng, ["corner", "diag"], r, lo + 6, lo + SQUARE - 6) for r in waters]
    hl, hh = (W - HOLE) // 2, (W + HOLE) // 2
    hole_struct = np.isin(vlut[flat][:, hl:hh, hl:hh], WALL_LIKE).mean(axis=(1, 2))
    inp_idx = np.nonzero(hole_struct > 0.04)[0]
    inp_idx = inp_idx[rng.permutation(len(inp_idx))[:n]]
    inp_orig = flat[inp_idx]
    rock_inp = rocky[np.isin(vlut[val.cells_np[rocky]][:, hl:hh, hl:hh], WALL_LIKE).mean(axis=(1, 2)) > 0.04]
    rock_inp = rock_inp[rng.permutation(len(rock_inp))[:n]]
    res["real"]["inpaint"] = metrics.compute(vlut[inp_orig], CNAMES)

    for spec in args.models:
        path, adj = spec.rsplit(":", 1)
        m = Model(os.path.join(ROOT, path) if not os.path.isabs(path) else path, float(adj), dev)
        tag, E = m.tag, m.ids["empty"]
        r = res[tag] = {}
        print(f"== {tag} (adjust {adj})", flush=True)

        out = m.sample(n, seed=1)
        r["free"] = metrics.compute(m.lut[out], CNAMES)
        if m.typed:
            r["free_native"] = metrics.compute(out, m.names)
            r["types"] = type_table(out, m.names)
        save(args.out, tag, "free", out, m.names, m.chars)

        # mountains
        for use_seeds in (False, True):
            sfx = "mix2" if use_seeds else "noseed"
            variants = ["cond", "dig3"] if m.cond else ["shell"]
            for v in variants:
                tokens = np.full((n, W, W), m.C, np.int64)
                keep = np.zeros((n, W, W), bool)
                fixed_rock = rocks.copy()
                cond = None
                if v == "shell":
                    face = np.stack([x & ~ndimage.binary_erosion(x, border_value=1) for x in rocks])
                    tokens[rocks], tokens[face] = E, m.ids["wall"]
                    keep |= rocks
                else:
                    if v == "dig3":
                        fixed_rock = np.stack([ndimage.binary_erosion(x, iterations=3, border_value=1)
                                               for x in rocks])
                    cond = fixed_rock.astype(np.uint8)
                if use_seeds:
                    for i, s in enumerate(rock_seeds):
                        for cells in s:
                            for z, x in cells:
                                tokens[i, z, x], keep[i, z, x] = m.ids["wall"], True
                out = m.sample(n, tokens, keep, cond, seed=2)
                final_rock = fixed_rock | (rocks & (out == E))
                cm = crop_metrics(m.lut[out], final_rock)
                cm["dug_cells"] = float((rocks & ~final_rock).sum(axis=(1, 2)).mean())
                r[f"mountain_{v}_{sfx}"] = cm
                save(args.out, tag, f"mountain_{v}_{sfx}", np.where(final_rock, E, out), m.names, m.chars,
                     final_rock.astype(np.uint8))

            # water
            for v in (["cond", "empty"] if m.cond else ["empty"]):
                tokens = np.full((n, W, W), m.C, np.int64)
                keep = np.zeros((n, W, W), bool)
                cond = None
                if v == "cond":
                    cond = (waters * 2).astype(np.uint8)
                else:
                    tokens[waters], keep[waters] = E, True
                if use_seeds:
                    for i, s in enumerate(water_seeds):
                        for cells in s:
                            for z, x in cells:
                                tokens[i, z, x], keep[i, z, x] = m.ids["wall"], True
                out = m.sample(n, tokens, keep, cond, seed=3)
                r[f"water_{v}_{sfx}"] = crop_metrics(m.lut[out], np.zeros_like(waters), waters)
                save(args.out, tag, f"water_{v}_{sfx}", out, m.names, m.chars, (waters * 2).astype(np.uint8))

        # inpainting
        ctx = m.native(vlut[inp_orig]) if not m.typed else inp_orig
        keep = np.ones((n, W, W), bool)
        keep[:, hl:hh, hl:hh] = False
        out = m.sample(len(ctx), ctx, keep, seed=4)
        im = metrics.compute(m.lut[out], CNAMES)
        im["seam_continued"] = seam(vlut[inp_orig], m.lut[out], hl, hh)
        r["inpaint"] = im
        save(args.out, tag, "inpaint", out, m.names, m.chars)
        if m.cond:
            orig = val.cells_np[rock_inp]
            cond = val.cond_np[rock_inp]
            out = m.sample(len(orig), orig, keep[:len(orig)] | (cond > 0), cond, seed=4)
            im = metrics.compute(m.lut[out], CNAMES, cond)
            im["seam_continued"] = seam(vlut[orig], m.lut[out], hl, hh)
            r["inpaint_rock"] = im
            res["real"]["inpaint_rock"] = metrics.compute(vlut[orig], CNAMES, cond)
            save(args.out, tag, "inpaint_rock", out, m.names, m.chars, cond)

        # density
        if m.density_edges is not None:
            edges = [0.0] + list(m.density_edges) + [1.0]
            struct_ids = [m.ids[x] for x in ("door", "wall", "fence", "wall_mounted", "embrasure")]
            for b in range(len(edges) - 1):
                out = m.sample(n, density=b, seed=6)
                share = np.isin(out, struct_ids).mean(axis=(1, 2))
                r[f"density_{b}"] = {"range": [edges[b], edges[b + 1]], "share_mean": float(share.mean()),
                                     "in_range": float(((share >= edges[b]) & (share < edges[b + 1])).mean()),
                                     "rooms_per_window": metrics.compute(out, m.names)["rooms_per_window"]}
                if b in (0, len(edges) - 2):
                    save(args.out, tag, f"density_{b}", out, m.names, m.chars)
        del m
        torch.cuda.empty_cache()

    res["real_types"] = real_types
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)

    models = [k for k in res if k not in ("real", "real_types")]
    keys = ["freq_empty", "freq_wall", "freq_floor", "rooms_per_window", "room_area_median", "rooms_with_door",
            "door_valid", "stray_wall", "floor_enclosed", "wall_like_cells", "floor_cells", "rock_edge_built",
            "rooms_on_rock", "dug_cells", "shore_wall", "shore_floor", "seam_continued"]
    tests = sorted({t for mk in models for t in res[mk] if t not in ("types", "free_native")
                    and not t.startswith("density")}, key=lambda t: ["free", "mountain", "water", "inpaint"].index(
                        t.split("_")[0]))
    for t in tests:
        base = t.split("_")[0] if t != "inpaint_rock" else t
        cols = [("real", res["real"].get(base, {}))] + [(mk, res[mk][t]) for mk in models if t in res[mk]]
        print(f"\n## {t}")
        print("| metric | " + " | ".join(c for c, _ in cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for k in keys:
            if any(k in d for _, d in cols):
                print(f"| {k} | " + " | ".join(f"{d[k]:.3f}" if k in d else "" for _, d in cols) + " |")
    print("\n## room types (rooms per 100 windows / median size / with door)")
    typed = [mk for mk in models if "types" in res[mk]]
    print("| type | real | " + " | ".join(typed) + " |")
    print("|---" * (len(typed) + 2) + "|")
    for nm in sorted(real_types, key=lambda x: -real_types[x]["per100"]):
        def cell(d):
            return f"{d['per100']:.0f} / {d['median_size']:.0f} / {d['with_door']:.2f}" if d else ""
        print(f"| {nm} | {cell(real_types[nm])} | " + " | ".join(cell(res[mk]['types'].get(nm)) for mk in typed)
              + " |")
    for mk in models:
        dens = [res[mk][k] for k in sorted(res[mk]) if k.startswith("density")]
        if dens:
            print(f"\n## density ({mk})")
            print("| bucket | range | structure share | in range | rooms |")
            print("|---|---|---|---|---|")
            for b, d in enumerate(dens):
                print(f"| {b} | {d['range'][0]:.3f}-{d['range'][1]:.3f} | {d['share_mean']:.3f} | "
                      f"{d['in_range']:.2f} | {d['rooms_per_window']:.2f} |")
    print("\ndone; wrote", args.out)


if __name__ == "__main__":
    main()
