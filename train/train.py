"""Train the masked discrete diffusion model on a window set.

Run inside WSL (see tools/README.md for the ROCm setup):
  HSA_ENABLE_DXG_DETECTION=1 ~/venvs/dm/bin/python -u train/train.py configs/train_v1.json [--epochs N] [--resume]

--resume continues runs/<name>/ckpt_last.pt after its epoch: weights, EMA, optimizer, LR schedule and random state
(a stopped run loses only the epoch in progress). The config comes from the checkpoint; --epochs may raise the total
(the cosine schedule then stretches to the new total). --stop-after N ends cleanly after epoch N, schedule unchanged, to
be continued with --resume.

"forever": true in the config: no end. The learning rate warms up, then stays at lr (no cosine decay; the EMA weights
smooth it). Every epoch overwrites ckpt_last.pt, which is the model: stop any time (--stop-after N, or wsl --shutdown
losing only the epoch in progress) and install it with tools/install_model.sh; --resume carries on.

--cooldown N (with the same config): branch the run's ckpt_last.pt into runs/<name>_cool_eNNN/ (NNN = the epoch it
starts from) and train N more epochs with the learning rate decaying from lr to 0 (cosine), the usual last step
of a constant-rate run. The source run is untouched and can go on with --resume. The branch copies the source's
log and metrics up to that epoch, so its progress page shows the whole history; install it with
tools/install_model.sh <name>_cool_eNNN. A stopped cooldown continues with
train.py runs/<name>_cool_eNNN/config.json --resume.

Writes runs/<name>/: config.json, log.jsonl, ckpt_last.pt, ckpt_best.pt (best validation loss, EMA
weights), and every eval_every epochs samples_eNNN.txt / .png plus metrics_eNNN.json comparing
generated windows with clean real ones (no masked cells).

v2b options (all off by default):
  cond_classes      3 = condition input (0 free, 1 rock, 2 unbuildable); also samples on val windows with rock
                    (samples_rock_eNNN.*, metrics_rock_eNNN.json)
  unbuildable_p     share of windows that get synthetic unbuildable ground (masks.unbuildable)
  block_p           share of windows trained with a block mask (masks.block)
  density_buckets   K > 0 = density input, K equal-count buckets of the structure share; density_drop = share of
                    windows trained with the bucket unknown
  weight_power_class  {category name: power} overriding weight_power
v4 options:
  whole_input       true = "whole base" flag input (sets with `whole`); samples and reference metrics then use whole
                    windows / the flag on, as the game does
  whole_repeat      each whole window appears this many times per epoch
  whole_drop        share of windows trained with the flag unknown
  edge_input        band > 0 = edge labels input (v5 sets with exposed_q): cells within `band` of an edge carry their
                    quarter's label (base, exposed, unknown, blocked); samples get every quarter exposed when they
                    are whole bases, the real labels for the rock samples
  edge_drop         share of windows trained without edge labels
  quality_buckets   K > 0 = quality input from <set>/quality.npz (tools/window_quality.py: walled area 1.0 and wealth
                    0.8, quartiles, so K = 4); quality_drop = share of windows trained with it unknown; sample_quality =
                    the bucket evaluation samples ask for (None: unknown, comparable with earlier runs)
v7 options:
  room_cap          C > 0 = rooms input from <set>/rooms.npz (train/rooms.py): rooms per type, capped at C; room_drop =
                    share of windows trained with all counts unknown, room_cat_drop = share of the other windows' types
                    each unknown on its own (a brief may name only some). Evaluation also samples sample_n whole val
                    windows with their own counts and measures how closely the samples' rooms follow
                    (rooms_follow_eNNN.json), against the same windows sampled without counts.
v8 options:
  dig               true = cond 1 is the "before" obstacle layer (v8 sets): its cells are hidden and predicted like
                    free ones, untouched obstacle counts in the loss as empty (diffusion.py); samples may dig
  known_input       true = terrain-known flag input (sets with terrain_known); known_drop = share trained unknown.
                    Evaluation samples rock windows with their own flag.
  water_repeat      windows with at least water_min water cells (<set>/water.npz, train/water.py) appear this many
                    times per epoch
  init_from         a checkpoint to start from (fine-tune): its EMA weights, matched by name and shape; new inputs
                    (edge, quality) start fresh. Optimizer and schedule start new.
  sample_adjust     logit adjustment for the evaluation samples (0.5 = as the exported model); 0 = raw model
  forever           train until stopped (see above)
  cooldown          set by --cooldown: {"from_run", "from_epoch", "from_step", "epochs"}
Furniture sets (manifest "task": "furniture", v5): cond_classes 4 (room, wall, door, other) and density_buckets = the
number of room types (the room type is the density input); evaluation fills sample_n val rooms (their walls, doors and
room type given) and compares them with real rooms using train/furniture_metrics.py.
After every epoch runs/<name>/progress.html is rewritten (train/plot_run.py): loss, accuracy and sample metrics charts.
Each metrics_*.json also holds "generated_boot" (the metrics on BOOT resamples of the generated windows: the sampling
noise of the generated side) and "real_subsets" (the metrics on BOOT random sets of real windows of the sample size:
how far a perfect model would still land from the reference), for the progress page's distance-to-real chart.
"""
import argparse
import itertools
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import diffusion  # noqa: E402
import furniture_metrics  # noqa: E402
import masks  # noqa: E402
import metrics  # noqa: E402
import model as model_lib  # noqa: E402
import plot_run  # noqa: E402
import render  # noqa: E402
import rooms as rooms_lib  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULTS = {
    "base": 64, "mults": [1, 2, 4], "nres": 2, "attn_levels": [2], "heads": 4, "dropout": 0.1,
    "batch": 64, "epochs": 150, "lr": 3e-4, "wd": 0.01, "warmup_steps": 500, "ema": 0.999,
    "weight_power": 0.5, "weight_cap": 20.0, "grad_clip": 1.0,
    "eval_every": 10, "eval_ratios": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    "sample_n": 64, "sample_steps": 16, "temperature": 1.0, "conf_noise": 4.5, "seed": 1,
    "cond_classes": 0, "unbuildable_p": 0.0, "block_p": 0.0, "density_buckets": 0, "density_drop": 0.2,
    "weight_power_class": {},
    "whole_input": False, "whole_repeat": 1, "whole_drop": 0.1,
    "edge_input": 0, "edge_drop": 0.1,
    "quality_buckets": 0, "quality_drop": 0.2, "sample_quality": None, "init_from": None,
    "sample_adjust": 0.0, "forever": False, "cooldown": None,
    "room_cap": 0, "room_drop": 0.2, "room_cat_drop": 0.25,
    "dig": False, "known_input": False, "known_drop": 0.1, "water_repeat": 1, "water_min": 32,
}
BOOT = 20      # resamples for the noise band and the real-subset floor of the distance-to-real chart


def bootstrap_metrics(cells, names, cond=None, n=BOOT, seed=0):
    """Metrics on n resamples (with replacement) of the generated windows."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(cells), len(cells))
        out.append(metrics.compute(cells[i], names, None if cond is None else cond[i]))
    return out


def subset_metrics(cells, conds, names, k, rock=False, n=BOOT, seed=1):
    """Metrics on n random sets of k real windows (k = the sample size): the distance a perfect model would show."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.choice(len(cells), min(k, len(cells)), replace=False)
        out.append(metrics.compute(cells[i], names, conds[i] if rock else None))
    return out


def reference_metrics(sets, names, limit=1024, seed=0, rock=False, whole=None, return_cells=False):
    """Metrics on real windows without masked cells (complete layouts only). rock=False: windows without rock;
    rock=True: windows with rock, measured with their condition grid. whole: None = any window, 1 = whole-base
    windows only (their few masked cells allowed), 0 = slices only."""
    clean, conds = [], []
    for s in sets:
        has_rock = (s.cond_np > 0).any(axis=(1, 2))
        if whole == 1:
            keep = (s.whole_np == 1) & (has_rock == rock)
        else:
            keep = (s.loss_mask_np | (s.cond_np > 0)).all(axis=(1, 2)) & (has_rock == rock)
            if whole == 0:
                keep &= s.whole_np == 0
        clean.append(s.cells_np[keep])
        conds.append(s.cond_np[keep])
    clean, conds = np.concatenate(clean), np.concatenate(conds)
    rng = np.random.default_rng(seed)
    if len(clean) > limit:
        pick = rng.choice(len(clean), limit, replace=False)
        clean, conds = clean[pick], conds[pick]
    m = metrics.compute(clean, names, conds if rock else None)
    return (m, len(clean), clean, conds) if return_cells else (m, len(clean))


def furniture_bootstrap(s, idx, k, tk, logp, cells=None, replace=True, seed=0, n=BOOT):
    """Furniture metrics on n draws of k of the rooms idx of set s (with replacement: the noise of the generated side;
    without: real-room subsets, the floor). cells: generated grids for idx (default: the real ones)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        j = rng.choice(len(idx), min(k, len(idx)), replace=replace)
        c = s.cells_np[idx[j]] if cells is None else cells[j]
        out.append(furniture_metrics.compute(c, s.cond_np[idx[j]], s.rtype_np[idx[j]], tk, logp))
    return out


@torch.no_grad()
def furniture_eval(ema, val_set, idx, cfg, C, dev, bias, tk, logp, ref, floor, out, epoch):
    """Fill the val rooms idx (walls, doors and room type given), write samples and metrics_eNNN.json."""
    g = torch.Generator(device=dev).manual_seed(42)
    t = torch.from_numpy(idx).to(dev)
    cond = val_set.cond[t]
    samples = []
    for a in range(0, len(idx), cfg["batch"]):
        samples.append(diffusion.sample(ema, len(idx[a:a + cfg["batch"]]), tuple(val_set.cells.shape[1:]), C,
                                        steps=cfg["sample_steps"], temperature=cfg["temperature"],
                                        conf_noise=cfg["conf_noise"], generator=g, device=dev,
                                        cond=cond[a:a + cfg["batch"]], density=val_set.density[t[a:a + cfg["batch"]]],
                                        empty_id=0, logit_bias=bias).cpu().numpy())
    samples = np.concatenate(samples)
    cnp, rnp = val_set.cond_np[idx], val_set.rtype_np[idx]
    gen_m = furniture_metrics.compute(samples, cnp, rnp, tk, logp)
    tag = f"e{epoch:03d}"
    with open(os.path.join(out, f"samples_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write("generated:\n" + furniture_metrics.ascii_sheet(samples[:9], cnp[:9], rnp[:9], tk)
                + "\nreal (the same rooms):\n"
                + furniture_metrics.ascii_sheet(val_set.cells_np[idx[:9]], cnp[:9], rnp[:9], tk))
    furniture_metrics.png_sheet(samples[:64], cnp[:64], tk, os.path.join(out, f"samples_{tag}.png"))
    furniture_metrics.png_sheet(val_set.cells_np[idx[:64]], cnp[:64], tk, os.path.join(out, "real_rooms.png"))
    boot = furniture_bootstrap(val_set, idx, len(idx), tk, logp, cells=samples)
    json.dump({"real": ref, "generated": gen_m, "generated_boot": boot, "real_subsets": floor,
               "metric_list": furniture_metrics.METRIC_LIST, "label": "Val rooms"},
              open(os.path.join(out, f"metrics_{tag}.json"), "w"), indent=1)
    print(metrics.table(ref, gen_m), flush=True)
    print(plot_run.distance_line(ref, gen_m, boot, floor, furniture_metrics.METRIC_LIST), flush=True)
    return gen_m


def start_cooldown(cfg, epochs):
    """Load runs/<name>/ckpt_last.pt and set up the branch runs/<name>_cool_eNNN: config, and the source's log and
    metrics files up to that epoch. Returns (resume state, cfg of the branch, output folder)."""
    src = os.path.join(ROOT, "runs", cfg["name"])
    resume = torch.load(os.path.join(src, "ckpt_last.pt"), map_location="cpu", weights_only=False)
    if "opt" not in resume:
        raise SystemExit("ckpt_last.pt has no optimizer state (saved before --resume existed)")
    base = resume["epoch"]
    cfg = dict(DEFAULTS)
    cfg.update(resume["cfg"])
    if cfg.get("cooldown"):
        raise SystemExit(f"{cfg['name']} is already a cooldown; continue it with --resume")
    if not cfg["forever"]:
        print("note: the source run was not 'forever'; its learning rate at this epoch is already decayed")
    src_name = cfg["name"]
    cfg.update(name=f"{src_name}_cool_e{base:03d}", forever=False, epochs=base + epochs,
               cooldown={"from_run": src_name, "from_epoch": base, "from_step": resume["sched"]["last_epoch"],
                         "epochs": epochs})
    out = os.path.join(ROOT, "runs", cfg["name"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(src, "log.jsonl"), encoding="utf-8") as f, \
            open(os.path.join(out, "log.jsonl"), "w", encoding="utf-8") as g:
        for line in f:
            if line.strip() and json.loads(line)["epoch"] <= base:
                g.write(line)
    for fn in os.listdir(src):
        m = re.fullmatch(r"(?:metrics|metrics_rock)_e(\d+)\.json", fn)
        if m and int(m.group(1)) <= base:
            shutil.copy(os.path.join(src, fn), os.path.join(out, fn))
    print(f"cooldown of {src_name} from epoch {base}: {epochs} epochs, learning rate {cfg['lr']} -> 0, into {out}")
    return resume, cfg, out


def rooms_follow(ema, val_set, cfg, C, dev, bias, names, out, tag, all_exposed, qflag):
    """Samples sample_n whole val windows (no rock) twice, with their own room counts and without, and measures the
    samples' rooms against the counts asked: mean absolute error per window (summed over types), the totals, and the
    share of windows within 1 room per type."""
    cap = int(cfg["room_cap"])
    pick = np.nonzero((val_set.whole_np == 1) & ~(val_set.cond_np > 0).any(axis=(1, 2)))[0]
    pick = pick[np.random.default_rng(3).permutation(len(pick))[:cfg["sample_n"]]]
    asked = val_set.rooms_np[pick].clip(max=cap)
    n = len(pick)
    win = tuple(val_set.cells.shape[1:])
    res = {}
    for label, rooms in (("with", torch.from_numpy(asked).to(dev)), ("without", None)):
        g = torch.Generator(device=dev).manual_seed(7)
        s = diffusion.sample(ema, n, win, C, steps=cfg["sample_steps"], temperature=cfg["temperature"],
                             conf_noise=cfg["conf_noise"], generator=g, device=dev,
                             whole=torch.ones(n, dtype=torch.long, device=dev), logit_bias=bias, edge=all_exposed(n),
                             quality=qflag(n), rooms=rooms).cpu().numpy()
        got = rooms_lib.counts(s, None, names).clip(max=cap)
        err = np.abs(got - asked)
        res[label] = {"mae": round(float(err.sum(1).mean()), 2), "total_got": round(float(got.sum(1).mean()), 2),
                      "within1": round(float((err <= 1).all(1).mean()), 3),
                      "bedroom_mae": round(float(err[:, 0].mean()), 2)}
        if label == "with":
            render.png_sheet(s, names, os.path.join(out, f"samples_rooms_{tag}.png"))
    res["total_asked"] = round(float(asked.sum(1).mean()), 2)
    json.dump(res, open(os.path.join(out, f"rooms_follow_{tag}.json"), "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after", type=int, default=0, help="stop cleanly after this epoch (schedule unchanged)")
    ap.add_argument("--cooldown", type=int, default=0,
                    help="branch ckpt_last.pt into runs/<name>_cool_eNNN and decay the learning rate to 0 over N epochs")
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(args.config, encoding="utf-8")))
    out = os.path.join(ROOT, "runs", cfg["name"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resume = None
    if args.cooldown:
        if args.resume or args.epochs:
            raise SystemExit("--cooldown starts from ckpt_last.pt itself; leave out --resume and --epochs")
        resume, cfg, out = start_cooldown(cfg, args.cooldown)
    elif args.resume:
        resume = torch.load(os.path.join(out, "ckpt_last.pt"), map_location=dev, weights_only=False)
        if "opt" not in resume:
            raise SystemExit("ckpt_last.pt has no optimizer state (saved before --resume existed)")
        cfg = dict(DEFAULTS)
        cfg.update(resume["cfg"])
        print(f"resuming {cfg['name']} after epoch {resume['epoch']}")
    if args.epochs:
        cfg["epochs"] = args.epochs
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)

    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    set_dir = os.path.join(ROOT, cfg["set"])
    train_set = data.WindowSet(set_dir, "train", dev)
    val_set = data.WindowSet(set_dir, "val", dev)
    C, mask_token = train_set.num_classes, train_set.mask_token
    weights, freq = train_set.class_weights(cfg["weight_power"], cfg["weight_cap"], cfg["weight_power_class"])
    density_edges = None
    furn = train_set.task == "furniture"
    if furn:
        n_types = len(train_set.manifest["room_types"])
        if cfg["density_buckets"] != n_types or cfg["cond_classes"] != 4:
            raise SystemExit(f"furniture set: density_buckets must be {n_types} (room types), cond_classes 4")
    elif cfg["density_buckets"]:
        density_edges = train_set.density_edges(cfg["density_buckets"])
        train_set.set_density(density_edges)
        val_set.set_density(density_edges)
        print("density bucket edges (structure share):", [round(e, 4) for e in density_edges])
    use_cond = cfg["cond_classes"] > 0
    use_whole = bool(cfg["whole_input"])
    use_edge = int(cfg["edge_input"])
    use_quality = int(cfg["quality_buckets"])
    if use_quality:
        train_set.set_quality(use_quality)
        val_set.set_quality(use_quality)
        print("quality buckets (train):", np.bincount(train_set.quality_np, minlength=use_quality).tolist())
    use_rooms = int(cfg["room_cap"])
    if use_rooms:
        train_set.set_rooms(use_rooms)
        val_set.set_rooms(use_rooms)
        cfg["room_types"] = len(train_set.room_types)
        cfg["room_type_names"] = train_set.room_types
        print(f"rooms input: {cfg['room_types']} types, cap {use_rooms}; mean rooms per window (train) "
              f"{float(train_set.rooms.sum(1).float().mean()):.2f}")
    if use_edge:
        train_set.set_edge(use_edge)
        val_set.set_edge(use_edge)
    use_known = bool(cfg["known_input"])
    if use_known and train_set.known is None:
        raise SystemExit("known_input needs a set with terrain_known (v8 sets: tools/windows.py obstacle section)")
    if use_known:
        print(f"terrain known: train {int(train_set.known_np.sum())}, val {int(val_set.known_np.sum())} windows")
    dig_empty = None
    if use_whole or cfg["water_repeat"] > 1:
        train_set.set_repeat(cfg["whole_repeat"] if use_whole else 1, cfg["water_repeat"], cfg["water_min"])
        print(f"whole-base windows: train {int(train_set.whole_np.sum())}, val {int(val_set.whole_np.sum())}; "
              f"each {cfg['whole_repeat']}x per epoch")
        if cfg["water_repeat"] > 1:
            print(f"water windows (>= {cfg['water_min']} water cells): train "
                  f"{int((train_set.water_np >= cfg['water_min']).sum())}, each {cfg['water_repeat']}x per epoch; "
                  f"epoch of {len(train_set)} windows")
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    empty_id = next(i for i, nm in train_set.names.items() if nm == "empty")
    dig_empty = empty_id if cfg["dig"] else None
    print(f"device {dev}; train {len(train_set)} / val {len(val_set)} windows; {C} categories")
    print("class weights:", {train_set.names[i]: round(float(w), 2) for i, w in enumerate(weights.tolist())})

    net = model_lib.build(cfg, C).to(dev)
    ema = model_lib.build(cfg, C).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f"model: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters")
    if cfg["init_from"] and resume is None and not cfg["cooldown"]:
        src = torch.load(os.path.join(ROOT, cfg["init_from"]), map_location="cpu", weights_only=False)
        src = src.get("ema", src.get("net"))
        own = net.state_dict()
        take = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        net.load_state_dict(take, strict=False)
        ema.load_state_dict(net.state_dict())
        fresh = sorted(k for k in own if k not in take)
        print(f"init from {cfg['init_from']}: {len(take)} tensors loaded, {len(fresh)} fresh: {fresh}")

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_per_epoch = len(train_set) // cfg["batch"]
    total = steps_per_epoch * cfg["epochs"]
    if cfg["cooldown"]:
        # cosine from lr (the constant rate of the source run) to 0 over the cooldown's steps
        s0, n_cool = cfg["cooldown"]["from_step"], cfg["cooldown"]["epochs"] * steps_per_epoch
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, (s - s0) / n_cool)))))
    elif cfg["forever"]:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    # evaluation samples with the logit adjustment the exported model uses (export_onnx --adjust)
    sample_bias = (torch.from_numpy(data.logit_bias(weights.cpu().numpy(), cfg["sample_adjust"])).to(dev)
                   if cfg["sample_adjust"] else None)

    want = 1 if use_whole else None
    rock_idx = None
    if furn:
        tk = furniture_metrics.Tokens(train_set.manifest)
        logp = tk.type_class_logp(train_set.cells_np, train_set.rtype_np)
        ref_idx = np.random.default_rng(0).permutation(len(val_set))[:1024]
        sample_idx = ref_idx[:cfg["sample_n"]]
        ref = furniture_metrics.compute(val_set.cells_np[ref_idx], val_set.cond_np[ref_idx],
                                        val_set.rtype_np[ref_idx], tk, logp)
        floor = furniture_bootstrap(val_set, ref_idx, cfg["sample_n"], tk, logp, replace=False, seed=1)
        print(f"reference metrics from {len(ref_idx)} val rooms; samples fill {len(sample_idx)} of them")
    else:
        ref, n_ref, ref_cells, ref_conds = reference_metrics([train_set, val_set], train_set.names, whole=want,
                                                             return_cells=True)
        print(f"reference metrics from {n_ref} {'whole-base' if use_whole else 'clean'} real windows")
        floor = subset_metrics(ref_cells, ref_conds, train_set.names, cfg["sample_n"])
    if use_cond and not furn:
        ref_rock, n_rock, rock_cells, rock_conds = reference_metrics([train_set, val_set], train_set.names, rock=True,
                                                                     whole=want, return_cells=True)
        print(f"rock reference metrics from {n_rock} {'whole-base' if use_whole else 'clean'} real windows with rock")
        rock_idx = np.nonzero((val_set.cond_np > 0).any(axis=(1, 2)) & ((val_set.whole_np == 1) | (not use_whole)))[0]
        rock_idx = rock_idx[np.random.default_rng(0).permutation(len(rock_idx))[:cfg["sample_n"]]]
        floor_rock = subset_metrics(rock_cells, rock_conds, train_set.names, len(rock_idx), rock=True)
    log = open(os.path.join(out, "log.jsonl"), "a")
    best = float("inf")
    start = 1
    if resume is not None:
        net.load_state_dict(resume["net"])
        ema.load_state_dict(resume["ema"])
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        gen.set_state(resume["gen"].to(gen.get_state().device))
        data._cpu_gen(gen).set_state(resume["cpu_gen"])
        torch.set_rng_state(resume["torch_rng"])
        best, start = resume["best"], resume["epoch"] + 1
        resume = None
    ema_params, net_params = list(ema.parameters()), list(net.parameters())

    epochs = itertools.count(start) if cfg["forever"] else range(start, cfg["epochs"] + 1)
    for epoch in epochs:
        net.train()
        t0 = time.perf_counter()
        loss_sum = torch.zeros((), device=dev)
        for step, (x0, lm, cond, dens, whole, edge, qual, rms, kn) in enumerate(train_set.batches(cfg["batch"], gen), 1):
            if step % 500 == 0:     # progress line (one sync per 500 steps), so a stall shows within minutes
                print(f"  epoch {epoch} step {step}/{steps_per_epoch}  {time.perf_counter() - t0:.0f}s", flush=True)
            if use_cond and cfg["unbuildable_p"]:
                cond = masks.unbuildable(x0, cond, empty_id, cfg["unbuildable_p"], gen)
            region = None
            if cfg["block_p"]:
                region = masks.block(x0.shape[0], x0.shape[1], x0.shape[2], cfg["block_p"], gen, dev)
            if dens is not None:
                drop = torch.rand(dens.shape, device=dev, generator=gen) < cfg["density_drop"]
                dens = torch.where(drop, torch.full_like(dens, cfg["density_buckets"]), dens)
            if use_whole:
                drop = torch.rand(whole.shape, device=dev, generator=gen) < cfg["whole_drop"]
                whole = torch.where(drop, torch.full_like(whole, 2), whole)
            if edge is not None:
                drop = torch.rand(edge.shape[0], device=dev, generator=gen) < cfg["edge_drop"]
                edge = torch.where(drop[:, None, None], torch.zeros_like(edge), edge)
            if qual is not None:
                drop = torch.rand(qual.shape[0], device=dev, generator=gen) < cfg["quality_drop"]
                qual = torch.where(drop, torch.full_like(qual, use_quality), qual)
            if rms is not None:
                unknown = torch.full_like(rms, use_rooms + 1)
                drop = torch.rand(rms.shape[0], device=dev, generator=gen) < cfg["room_drop"]
                drop = drop[:, None] | (torch.rand(rms.shape, device=dev, generator=gen) < cfg["room_cat_drop"])
                rms = torch.where(drop, unknown, rms)
            if use_known:
                drop = torch.rand(kn.shape, device=dev, generator=gen) < cfg["known_drop"]
                kn = torch.where(drop, torch.full_like(kn, 2), kn)
            loss = diffusion.masked_loss(net, x0, lm, weights, mask_token, gen,
                                         cond=cond if use_cond else None, density=dens, region=region,
                                         whole=whole if use_whole else None, edge=edge, quality=qual, rooms=rms,
                                         known=kn if use_known else None, dig_empty=dig_empty)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            torch._foreach_lerp_(ema_params, net_params, 1.0 - cfg["ema"])
            loss_sum += loss.detach()
        train_loss = float(loss_sum) / steps_per_epoch     # one device->host sync per epoch
        t_train = time.perf_counter() - t0

        res = diffusion.eval_loss(ema, val_set.cells, val_set.loss_mask, weights, mask_token,
                                  cfg["eval_ratios"], seed=1234, cond=val_set.cond if use_cond else None,
                                  density=val_set.density, whole=val_set.whole if use_whole else None,
                                  chunk=cfg["batch"],
                                  edge=(lambda s: val_set.edge_grid(torch.arange(len(val_set.cells), device=dev)[s]))
                                  if use_edge else None, quality=val_set.quality, rooms=val_set.rooms,
                                  known=val_set.known if use_known else None, dig_empty=dig_empty)
        val_loss = float(sum(v[0] for v in res.values()) / len(res))
        val_acc = {p: round(float(v[1]), 4) for p, v in res.items()}
        dt = time.perf_counter() - t0
        rec = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
               "val_acc": val_acc, "lr": sched.get_last_lr()[0], "sec": round(dt, 1),
               "sec_train": round(t_train, 1)}
        print(f"epoch {epoch:4d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"acc@0.5 {val_acc.get(0.5, 0):.3f} acc@1.0 {val_acc.get(1.0, 0):.3f}  {dt:.1f}s", flush=True)

        if val_loss < best:
            best = val_loss
            rec["best"] = True
        state = {"cfg": cfg, "num_classes": C, "names": train_set.names, "chars": train_set.chars,
                 "density_edges": density_edges, "window": int(train_set.cells.shape[-1]),
                 "ema": ema.state_dict(), "net": net.state_dict(), "epoch": epoch, "val_loss": val_loss}
        if rec.get("best"):
            torch.save(state, os.path.join(out, "ckpt_best.pt"))
        # resume state only in ckpt_last; written to a temporary file first so a stop mid-write keeps the old one
        state.update(opt=opt.state_dict(), sched=sched.state_dict(), gen=gen.get_state(),
                     cpu_gen=data._cpu_gen(gen).get_state(), torch_rng=torch.get_rng_state(), best=best)
        torch.save(state, os.path.join(out, "ckpt_last.pt.tmp"))
        os.replace(os.path.join(out, "ckpt_last.pt.tmp"), os.path.join(out, "ckpt_last.pt"))

        if furn and (epoch % cfg["eval_every"] == 0 or (epoch == cfg["epochs"] and not cfg["forever"])):
            rec["metrics"] = furniture_eval(ema, val_set, sample_idx, cfg, C, dev, sample_bias, tk, logp, ref, floor,
                                            out, epoch)
        elif epoch % cfg["eval_every"] == 0 or (epoch == cfg["epochs"] and not cfg["forever"]):
            g = torch.Generator(device=dev).manual_seed(42)
            win = val_set.cells.shape[1:]
            flag = (lambda k: torch.ones(k, dtype=torch.long, device=dev)) if use_whole else (lambda k: None)
            sq = cfg["sample_quality"]
            qflag = ((lambda k: torch.full((k,), int(sq), dtype=torch.long, device=dev))
                     if use_quality and sq is not None else (lambda k: None))
            # whole-base samples: every edge quarter exposed (label 1 -> grid value 2) within the band
            all_exposed = (lambda k: torch.where(val_set.edge_idx < 16, 2, 0)[None].expand(k, -1, -1)) \
                if use_edge and use_whole else (lambda k: None)
            samples = diffusion.sample(ema, cfg["sample_n"], tuple(win), C, steps=cfg["sample_steps"],
                                       temperature=cfg["temperature"], conf_noise=cfg["conf_noise"],
                                       generator=g, device=dev, whole=flag(cfg["sample_n"]),
                                       logit_bias=sample_bias, edge=all_exposed(cfg["sample_n"]),
                                       quality=qflag(cfg["sample_n"])).cpu().numpy()
            gen_m = metrics.compute(samples, train_set.names)
            tag = f"e{epoch:03d}"
            with open(os.path.join(out, f"samples_{tag}.txt"), "w", encoding="utf-8") as f:
                f.write(render.ascii_sheet(samples[:8], train_set.chars))
            render.png_sheet(samples, train_set.names, os.path.join(out, f"samples_{tag}.png"))
            boot = bootstrap_metrics(samples, train_set.names)
            json.dump({"real": ref, "generated": gen_m, "generated_boot": boot, "real_subsets": floor},
                      open(os.path.join(out, f"metrics_{tag}.json"), "w"), indent=1)
            print(metrics.table(ref, gen_m), flush=True)
            print(plot_run.distance_line(ref, gen_m, boot, floor), flush=True)
            rec["metrics"] = gen_m
            if use_rooms:
                rec["rooms_follow"] = rooms_follow(ema, val_set, cfg, C, dev, sample_bias, train_set.names, out, tag,
                                                   all_exposed, qflag)
                print("rooms follow: " + json.dumps(rec["rooms_follow"]), flush=True)
            if rock_idx is not None and len(rock_idx):
                ridx = torch.from_numpy(rock_idx).to(dev)
                cond = val_set.cond[ridx]
                samples = diffusion.sample(ema, len(rock_idx), tuple(win), C, steps=cfg["sample_steps"],
                                           temperature=cfg["temperature"], conf_noise=cfg["conf_noise"],
                                           generator=g, device=dev, cond=cond, empty_id=empty_id,
                                           whole=flag(len(rock_idx)), logit_bias=sample_bias,
                                           edge=val_set.edge_grid(ridx) if use_edge else None,
                                           quality=qflag(len(rock_idx)),
                                           known=val_set.known[ridx] if use_known else None,
                                           dig=bool(cfg["dig"])).cpu().numpy()
                cnp = cond.cpu().numpy()
                rock_m = metrics.compute(samples, train_set.names, cnp)
                with open(os.path.join(out, f"samples_rock_{tag}.txt"), "w", encoding="utf-8") as f:
                    f.write(render.ascii_sheet(samples[:8], train_set.chars, cond=cnp[:8]))
                render.png_sheet(samples, train_set.names, os.path.join(out, f"samples_rock_{tag}.png"), cond=cnp)
                boot = bootstrap_metrics(samples, train_set.names, cnp)
                json.dump({"real": ref_rock, "generated": rock_m, "generated_boot": boot, "real_subsets": floor_rock},
                          open(os.path.join(out, f"metrics_rock_{tag}.json"), "w"), indent=1)
                print("with rock:\n" + metrics.table(ref_rock, rock_m), flush=True)
                print(plot_run.distance_line(ref_rock, rock_m, boot, floor_rock), flush=True)
                rec["metrics_rock"] = rock_m
        log.write(json.dumps(rec) + "\n")
        log.flush()
        try:
            plot_run.build(out)
        except Exception as e:      # the page must never stop training
            print(f"progress page not written: {e!r}", flush=True)
        if args.stop_after and epoch >= args.stop_after and (cfg["forever"] or epoch < cfg["epochs"]):
            print(f"done (stopped after epoch {epoch}; continue with --resume); best val loss {best:.4f}")
            break
    else:
        print(f"done; best val loss {best:.4f}; outputs in {out}")
    log.close()


def hard_exit(code=0):
    """Exit without Python/HIP teardown. Under WSL + ROCDXG (Windows 10) the normal teardown of a
    training process could hang in the kernel (vmbus_teardown_gpadl, unkillable D state)."""
    sys.stdout.flush()
    sys.stderr.flush()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    os._exit(code)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        hard_exit(1)
    hard_exit(0)
