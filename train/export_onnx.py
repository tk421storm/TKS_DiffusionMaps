"""Export a checkpoint's EMA model to ONNX and check it the way the game would run it (CPU, ONNX Runtime).

Checks:
  1. logits: PyTorch vs ONNX Runtime on random partly-masked inputs (max abs difference)
  2. sampling: deterministic (argmax) sampling in PyTorch vs a numpy + ONNX Runtime sampler that
     mirrors what the C# side will do; reports the share of identical cells
  3. timing on CPU, batch 1: one forward pass and a full sampling run, with 1 thread (a background
     thread in game) and with all threads

v2b models also take `cond` (int64 [batch, H, W]: 0 free, 1 rock, 2 unbuildable) and `density` (int64 [batch]:
bucket 0..K-1, K = unknown). The checks then run on the reference scene (reference_scene), the one the C# check uses.
v4 models also take `whole` (int64 [batch]: 0 slice, 1 whole base, 2 unknown); the checks and the game use 1.
v7 models also take `rooms` (int64 [batch, R]: rooms per type 0..cap, cap + 1 = unknown); the checks use REFERENCE_ROOMS.
v8 models also take `known` (int64 [batch]: 0 rebuilt terrain, 1 true terrain, 2 unknown; the game uses 1) and sample
with dig: obstacle cells (cond 1: rock, water) start hidden and the model may build there, only cond 2 is fixed;
dig_bias is added to the empty logit on obstacle cells (the checks use REFERENCE_DIG_BIAS).

Usage (inside WSL, needs `pip install onnx onnxruntime` in the venv):
  ~/venvs/dm/bin/python -u train/export_onnx.py runs/v1_mdm/ckpt_best.pt [--steps 16] [--opset 17]
Writes model.onnx next to the checkpoint and onnx_check.json with the results.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diffusion  # noqa: E402
import model as model_lib  # noqa: E402


def load(ckpt_path):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = model_lib.build(state["cfg"], state["num_classes"])
    net.load_state_dict(state["ema"])
    net.eval()
    return net, state


# Reference scene for models with a condition input; tools/csharp_check builds the same one.
REFERENCE_DENSITY = 2
# v7+: a settlement brief's kind of room list (every other type 0); v8: true terrain and a dig bias that isn't 0
REFERENCE_ROOMS = {"bedroom": 3, "dining": 1, "kitchen": 1, "storage": 1, "workshop": 1}
REFERENCE_KNOWN = 1
REFERENCE_DIG_BIAS = 1.0


def reference_rooms(names, cap):
    return np.array([min(REFERENCE_ROOMS.get(t, 0), cap) for t in names], np.int64)


def reference_edge(w, band):
    """(w, w) edge grid for the checks: the east side blocked (by the reference scene's rock), the rest exposed."""
    import data
    q = np.full(16, 1, np.int64)
    q[4:8] = 3
    idx = data.edge_index(w, band)
    return np.where(idx < 16, np.concatenate([q, [-1]])[idx] + 1, 0).astype(np.int64)


def reference_scene(w):
    """(w, w) condition grid, row 0 = south: rock in the 10 easternmost columns, water in the south-west corner."""
    cond = np.zeros((w, w), np.int64)
    cond[:, w - 10:] = 1
    cond[:5, :20] = 2
    return cond


def ort_sample(session, n, size, num_classes, steps, logit_bias=None, cond=None, density=None, empty_id=0, whole=None,
               edge=None, quality=None, rooms=None, known=None, dig=False, dig_bias=0.0):
    """Deterministic MaskGIT sampler in numpy + ONNX Runtime; the reference for the C# port.
    cond: optional (n, H, W) int64, non-zero cells fixed as empty_id (with dig only cond 2); density, whole, known:
    optional (n,) int64; rooms: optional (n, R) int64."""
    H, W = size
    mask_token = num_classes
    x = np.full((n, H, W), mask_token, np.int64)
    if cond is not None:
        x = np.where((cond == 2) if dig else (cond > 0), empty_id, x)
    start = (x == mask_token).reshape(n, -1).sum(1)
    extra = {}
    if cond is not None:
        extra["cond"] = cond.astype(np.int64)
    if density is not None:
        extra["density"] = density.astype(np.int64)
    if whole is not None:
        extra["whole"] = whole.astype(np.int64)
    if edge is not None:
        extra["edge"] = edge.astype(np.int64)
    if quality is not None:
        extra["quality"] = quality.astype(np.int64)
    if rooms is not None:
        extra["rooms"] = rooms.astype(np.int64)
    if known is not None:
        extra["known"] = known.astype(np.int64)
    for k in range(steps):
        masked = x == mask_token
        ratio = masked.reshape(n, -1).mean(1).astype(np.float32)
        logits = session.run(None, {"tokens": x, "ratio": ratio, **extra})[0].transpose(0, 2, 3, 1)
        if logit_bias is not None:
            logits = logits + logit_bias
        if dig and dig_bias and cond is not None:
            logits[..., empty_id] += np.float32(dig_bias) * (cond == 1).astype(np.float32)
        logits = logits - logits.max(-1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        pick, conf = logp.argmax(-1), logp.max(-1)
        conf = np.where(masked, conf, np.inf)
        keep_hidden = np.floor(math.cos((k + 1) / steps * math.pi / 2) * start).astype(np.int64)
        flat = conf.reshape(n, -1)
        kth = np.take_along_axis(np.sort(flat, 1), np.minimum(keep_hidden, flat.shape[1] - 1)[:, None], 1)
        stay = (flat < kth).reshape(n, H, W) & (keep_hidden > 0)[:, None, None]
        x = np.where(masked & ~stay, pick, x)
    return x


class Inputs(torch.nn.Module):
    """The network with exactly the inputs the model uses, so the ONNX graph has no unused ones."""

    def __init__(self, net, cond, density, whole=False, edge=False, quality=False, rooms=False, known=False):
        super().__init__()
        self.net, self.cond, self.density, self.whole, self.edge = net, cond, density, whole, edge
        self.quality, self.rooms, self.known = quality, rooms, known

    def forward(self, tokens, ratio, *rest):
        rest = list(rest)
        cond = rest.pop(0) if self.cond else None
        density = rest.pop(0) if self.density else None
        whole = rest.pop(0) if self.whole else None
        edge = rest.pop(0) if self.edge else None
        quality = rest.pop(0) if self.quality else None
        rooms = rest.pop(0) if self.rooms else None
        known = rest.pop(0) if self.known else None
        return self.net(tokens, ratio, cond, density, whole, edge, quality, rooms, known)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--adjust", type=float, default=0.0,
                    help="logit adjustment strength stored in model_meta.json and used by both samplers")
    args = ap.parse_args()
    import onnxruntime as ort
    import data
    from train import ROOT

    net, state = load(args.ckpt)
    C = state["num_classes"]
    # The window is a set property: training configs don't carry it (v4 exported as 48 before this was read from the set).
    win = state.get("window") or json.load(open(os.path.join(ROOT, state["cfg"]["set"], "manifest.json"),
                                                encoding="utf-8"))["config"]["window"]
    print(f"window {win}")
    out_dir = os.path.dirname(os.path.abspath(args.ckpt))
    onnx_path = os.path.join(out_dir, "model.onnx")
    cfg = state["cfg"]
    bias = np.zeros(C, np.float32)
    if args.adjust:
        weights, _ = data.WindowSet(os.path.join(ROOT, cfg["set"]), "train", "cpu").class_weights(
            cfg["weight_power"], cfg["weight_cap"], cfg.get("weight_power_class"))
        bias = data.logit_bias(weights.numpy(), args.adjust)
    use_cond, buckets = cfg.get("cond_classes", 0) > 0, cfg.get("density_buckets", 0)
    use_whole = bool(cfg.get("whole_input"))
    use_edge = int(cfg.get("edge_input", 0))
    use_quality = int(cfg.get("quality_buckets", 0))
    room_names = list(cfg.get("room_type_names") or []) if cfg.get("room_cap") and cfg.get("room_types") else []
    room_cap = int(cfg.get("room_cap", 0)) if room_names else 0
    use_known = bool(cfg.get("known_input"))
    dig = bool(cfg.get("dig"))
    names = {int(k): v for k, v in state["names"].items()}
    empty_id = next(k for k, v in names.items() if v == "empty")
    inputs = {"tokens": "int64 [batch, H, W] (row 0 = south)", "ratio": "float32 [batch] masked fraction"}
    if use_cond:
        inputs["cond"] = "int64 [batch, H, W] 0 free, 1 rock, 2 unbuildable; non-zero cells are fixed as empty"
    if buckets:
        inputs["density"] = f"int64 [batch] structure-share bucket 0..{buckets - 1}, {buckets} = unknown"
    if use_whole:
        inputs["whole"] = "int64 [batch] 0 slice of a base, 1 whole base, 2 unknown"
    if use_edge:
        inputs["edge"] = (f"int64 [batch, H, W] cells within {use_edge} of an edge: 1 + the label of their edge quarter "
                          "(0 base, 1 exposed, 2 unknown, 3 blocked; train/data.py edge_index), 0 elsewhere")
    if use_quality:
        inputs["quality"] = (f"int64 [batch] quality bucket 0..{use_quality - 1} (walled area and wealth, "
                             f"tools/window_quality.py; {use_quality - 1} = best), {use_quality} = unknown")
    if room_names:
        inputs["rooms"] = (f"int64 [batch, {len(room_names)}] rooms per type (rooms_input order) 0..{room_cap}, "
                           f"{room_cap + 1} = unknown")
    if use_known:
        inputs["known"] = "int64 [batch] terrain: 0 rebuilt from the blueprint, 1 true terrain (the game), 2 unknown"
    # Everything the in-game sampler needs besides the network itself.
    meta = {"window": win, "num_classes": C, "mask_token": C,
            "categories": names, "chars": {int(k): v for k, v in state["chars"].items()},
            "cond_classes": cfg.get("cond_classes", 0), "density_buckets": buckets,
            "density_edges": state.get("density_edges") or [],
            "whole_input": use_whole, "edge_band": use_edge, "quality_buckets": use_quality,
            "rooms_input": room_names, "room_cap": room_cap, "known_input": use_known, "dig": dig,
            "inputs": inputs,
            "output": "logits float32 [batch, C, H, W]",
            "logit_bias": bias.tolist(), "adjust": args.adjust,
            "sampler": {"steps": args.steps, "schedule": "keep cos(pi/2*(k+1)/steps) of the free cells masked",
                        "temperature": cfg.get("temperature", 1.0), "conf_noise": cfg.get("conf_noise", 4.5)},
            "checkpoint": os.path.basename(args.ckpt), "epoch": state["epoch"], "val_loss": state["val_loss"]}
    manifest = json.load(open(os.path.join(ROOT, cfg["set"], "manifest.json"), encoding="utf-8"))
    if manifest.get("task") == "furniture":
        # v5 furniture model: one room per window, centred on its bounding box; tokens = empty, class anchors with a
        # rotation (the piece's position cell, RimWorld Rot4 0..3 = N E S W) and covered cells of multi-cell classes
        meta.update(task="furniture", classes=manifest["classes"], room_types=manifest["room_types"],
                    cond_names=manifest["cond_names"],
                    tokens=[{k: t[k] for k in ("id", "kind", "class", "rot") if k in t} for t in manifest["tokens"]])
        inputs["cond"] = "int64 [batch, H, W] 0 a cell of the room, 1 wall or rock, 2 door, 3 anything else"
        inputs["density"] = f"int64 [batch] room type 0..{buckets - 1} (room_types), {buckets} = unknown"
    json.dump(meta, open(os.path.join(out_dir, "model_meta.json"), "w"), indent=1)

    tokens = torch.randint(0, C, (2, win, win))
    tokens[torch.rand(tokens.shape) < 0.5] = C
    ratio = (tokens == C).float().mean(dim=(1, 2))
    in_names, ex_args = ["tokens", "ratio"], [tokens, ratio]
    axes = {"tokens": {0: "batch"}, "ratio": {0: "batch"}, "logits": {0: "batch"}}
    if use_cond:
        in_names.append("cond")
        ex_args.append(torch.randint(0, cfg["cond_classes"], (2, win, win)))
        axes["cond"] = {0: "batch"}
    if buckets:
        in_names.append("density")
        ex_args.append(torch.tensor([0, buckets]))
        axes["density"] = {0: "batch"}
    if use_whole:
        in_names.append("whole")
        ex_args.append(torch.tensor([0, 1]))
        axes["whole"] = {0: "batch"}
    if use_edge:
        in_names.append("edge")
        ex_args.append(torch.randint(0, 5, (2, win, win)))
        axes["edge"] = {0: "batch"}
    if use_quality:
        in_names.append("quality")
        ex_args.append(torch.tensor([0, use_quality]))
        axes["quality"] = {0: "batch"}
    if room_names:
        in_names.append("rooms")
        ex_args.append(torch.tensor([[1] * len(room_names), [room_cap + 1] * len(room_names)]))
        axes["rooms"] = {0: "batch"}
    if use_known:
        in_names.append("known")
        ex_args.append(torch.tensor([1, 2]))
        axes["known"] = {0: "batch"}
    # eval(): export restores the module's training flag afterwards, and that would switch dropout on in net
    torch.onnx.export(Inputs(net, use_cond, buckets > 0, use_whole, use_edge > 0, use_quality > 0, bool(room_names),
                             use_known).eval(), tuple(ex_args), onnx_path, input_names=in_names,
                      output_names=["logits"], dynamic_axes=axes, opset_version=args.opset, dynamo=False)
    size_mb = os.path.getsize(onnx_path) / 2 ** 20
    print(f"exported {onnx_path} ({size_mb:.1f} MB, opset {args.opset})")
    report = {"onnx": onnx_path, "size_mb": round(size_mb, 2), "opset": args.opset, "ort": ort.__version__}

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    # 1. logits
    g = torch.Generator().manual_seed(0)
    t = torch.randint(0, C, (args.n, win, win), generator=g)
    for i, p in enumerate(np.linspace(0.1, 1.0, args.n)):
        t[i][torch.rand((win, win), generator=g) < p] = C
    r = (t == C).float().mean(dim=(1, 2))
    feeds = {"tokens": t.numpy(), "ratio": r.numpy()}
    cond_t = dens_t = whole_t = None
    if use_cond:
        cond_t = torch.from_numpy(np.stack([reference_scene(win)] * args.n))
        feeds["cond"] = cond_t.numpy()
    if buckets:
        dens_t = torch.arange(args.n) % (buckets + 1)
        feeds["density"] = dens_t.numpy()
    if use_whole:
        whole_t = torch.arange(args.n) % 3
        feeds["whole"] = whole_t.numpy()
    edge_t = None
    if use_edge:
        edge_t = torch.from_numpy(np.stack([reference_edge(win, use_edge)] * args.n))
        feeds["edge"] = edge_t.numpy()
    qual_t = None
    if use_quality:
        qual_t = torch.arange(args.n) % (use_quality + 1)
        feeds["quality"] = qual_t.numpy()
    rooms_t = known_t = None
    if room_names:
        rooms_t = torch.from_numpy(np.stack([reference_rooms(room_names, room_cap)] * args.n))
        rooms_t[::2] = room_cap + 1            # every other one unknown
        feeds["rooms"] = rooms_t.numpy()
    if use_known:
        known_t = torch.arange(args.n) % 3
        feeds["known"] = known_t.numpy()
    with torch.no_grad():
        ref = net(t, r, cond_t, dens_t, whole_t, edge_t, qual_t, rooms_t, known_t).numpy()
    got = sess.run(None, feeds)[0]
    diff = float(np.abs(ref - got).max())
    agree = float((ref.argmax(1) == got.argmax(1)).mean())
    print(f"1. logits: max abs diff {diff:.2e}, argmax agreement {agree:.4%}")
    report["logits_max_abs_diff"], report["logits_argmax_agreement"] = diff, agree

    # 2. deterministic sampling, PyTorch vs numpy + ORT
    scene = np.stack([reference_scene(win)] * args.n) if use_cond else None
    dens = np.full(args.n, REFERENCE_DENSITY) if buckets else None
    wh = np.ones(args.n, np.int64) if use_whole else None
    ed = np.stack([reference_edge(win, use_edge)] * args.n) if use_edge else None
    qu = np.full(args.n, use_quality - 1, np.int64) if use_quality else None     # best bucket
    ro = np.stack([reference_rooms(room_names, room_cap)] * args.n) if room_names else None
    kn = np.full(args.n, REFERENCE_KNOWN, np.int64) if use_known else None
    db = REFERENCE_DIG_BIAS if dig else 0.0
    with torch.no_grad():
        ts = diffusion.sample(net, args.n, (win, win), C, steps=args.steps, device="cpu", deterministic=True,
                              logit_bias=torch.from_numpy(bias),
                              cond=None if scene is None else torch.from_numpy(scene),
                              density=None if dens is None else torch.from_numpy(dens), empty_id=empty_id,
                              whole=None if wh is None else torch.from_numpy(wh),
                              edge=None if ed is None else torch.from_numpy(ed),
                              quality=None if qu is None else torch.from_numpy(qu),
                              rooms=None if ro is None else torch.from_numpy(ro),
                              known=None if kn is None else torch.from_numpy(kn), dig=dig, dig_bias=db).numpy()
    os_ = ort_sample(sess, args.n, (win, win), C, args.steps, bias, scene, dens, empty_id, wh, ed, qu, ro, kn, dig, db)
    same = float((ts == os_).mean())
    print(f"2. deterministic sampling ({args.steps} steps, {args.n} windows): {same:.4%} identical cells")
    report["sampling_identical_cells"] = same

    # 3. CPU timing, batch 1
    timing = {}
    for threads in (1, 0):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        s = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        one = {k: v[:1] for k, v in feeds.items()}
        for _ in range(3):
            s.run(None, one)
        t0 = time.perf_counter()
        for _ in range(20):
            s.run(None, one)
        fwd = (time.perf_counter() - t0) / 20
        t0 = time.perf_counter()
        ort_sample(s, 1, (win, win), C, args.steps, bias, None if scene is None else scene[:1],
                   None if dens is None else dens[:1], empty_id, None if wh is None else wh[:1],
                   None if ed is None else ed[:1], None if qu is None else qu[:1], None if ro is None else ro[:1],
                   None if kn is None else kn[:1], dig, db)
        full = time.perf_counter() - t0
        label = "1 thread" if threads == 1 else "all threads"
        print(f"3. CPU {label}: {fwd * 1000:.1f} ms per forward, {full:.2f} s per {args.steps}-step sample")
        timing[label] = {"forward_ms": round(fwd * 1000, 2), "sample_s": round(full, 3)}
    report["cpu_timing_batch1"] = timing
    json.dump(report, open(os.path.join(out_dir, "onnx_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
