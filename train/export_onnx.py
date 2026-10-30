"""Export a checkpoint's EMA model to ONNX and check it the way the game would run it (CPU, ONNX Runtime).

Checks:
  1. logits: PyTorch vs ONNX Runtime on random partly-masked inputs (max abs difference)
  2. sampling: deterministic (argmax) sampling in PyTorch vs a numpy + ONNX Runtime sampler that
     mirrors what the C# side will do; reports the share of identical cells
  3. timing on CPU, batch 1: one forward pass and a full sampling run, with 1 thread (a background
     thread in game) and with all threads

v2b models also take `cond` (int64 [batch, H, W]: 0 free, 1 rock, 2 unbuildable) and `density` (int64 [batch]:
bucket 0..K-1, K = unknown). The checks then run on the reference scene (reference_scene), the one the C# check uses.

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


def reference_scene(w):
    """(w, w) condition grid, row 0 = south: rock in the 10 easternmost columns, water in the south-west corner."""
    cond = np.zeros((w, w), np.int64)
    cond[:, w - 10:] = 1
    cond[:5, :20] = 2
    return cond


def ort_sample(session, n, size, num_classes, steps, logit_bias=None, cond=None, density=None, empty_id=0):
    """Deterministic MaskGIT sampler in numpy + ONNX Runtime; the reference for the C# port.
    cond: optional (n, H, W) int64, non-zero cells fixed as empty_id; density: optional (n,) int64."""
    H, W = size
    mask_token = num_classes
    x = np.full((n, H, W), mask_token, np.int64)
    if cond is not None:
        x = np.where(cond > 0, empty_id, x)
    start = (x == mask_token).reshape(n, -1).sum(1)
    extra = {}
    if cond is not None:
        extra["cond"] = cond.astype(np.int64)
    if density is not None:
        extra["density"] = density.astype(np.int64)
    for k in range(steps):
        masked = x == mask_token
        ratio = masked.reshape(n, -1).mean(1).astype(np.float32)
        logits = session.run(None, {"tokens": x, "ratio": ratio, **extra})[0].transpose(0, 2, 3, 1)
        if logit_bias is not None:
            logits = logits + logit_bias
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

    def __init__(self, net, cond, density):
        super().__init__()
        self.net, self.cond, self.density = net, cond, density

    def forward(self, tokens, ratio, *rest):
        rest = list(rest)
        cond = rest.pop(0) if self.cond else None
        density = rest.pop(0) if self.density else None
        return self.net(tokens, ratio, cond, density)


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
    win = state["cfg"].get("window", 48)
    out_dir = os.path.dirname(os.path.abspath(args.ckpt))
    onnx_path = os.path.join(out_dir, "model.onnx")
    cfg = state["cfg"]
    bias = np.zeros(C, np.float32)
    if args.adjust:
        weights, _ = data.WindowSet(os.path.join(ROOT, cfg["set"]), "train", "cpu").class_weights(
            cfg["weight_power"], cfg["weight_cap"], cfg.get("weight_power_class"))
        bias = (-args.adjust * np.log(np.maximum(weights.numpy(), 1e-6))).astype(np.float32)
    use_cond, buckets = cfg.get("cond_classes", 0) > 0, cfg.get("density_buckets", 0)
    names = {int(k): v for k, v in state["names"].items()}
    empty_id = next(k for k, v in names.items() if v == "empty")
    inputs = {"tokens": "int64 [batch, H, W] (row 0 = south)", "ratio": "float32 [batch] masked fraction"}
    if use_cond:
        inputs["cond"] = "int64 [batch, H, W] 0 free, 1 rock, 2 unbuildable; non-zero cells are fixed as empty"
    if buckets:
        inputs["density"] = f"int64 [batch] structure-share bucket 0..{buckets - 1}, {buckets} = unknown"
    # Everything the in-game sampler needs besides the network itself.
    meta = {"window": win, "num_classes": C, "mask_token": C,
            "categories": names, "chars": {int(k): v for k, v in state["chars"].items()},
            "cond_classes": cfg.get("cond_classes", 0), "density_buckets": buckets,
            "density_edges": state.get("density_edges") or [],
            "inputs": inputs,
            "output": "logits float32 [batch, C, H, W]",
            "logit_bias": bias.tolist(), "adjust": args.adjust,
            "sampler": {"steps": args.steps, "schedule": "keep cos(pi/2*(k+1)/steps) of the free cells masked",
                        "temperature": cfg.get("temperature", 1.0), "conf_noise": cfg.get("conf_noise", 4.5)},
            "checkpoint": os.path.basename(args.ckpt), "epoch": state["epoch"], "val_loss": state["val_loss"]}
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
    # eval(): export restores the module's training flag afterwards, and that would switch dropout on in net
    torch.onnx.export(Inputs(net, use_cond, buckets > 0).eval(), tuple(ex_args), onnx_path, input_names=in_names,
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
    cond_t = dens_t = None
    if use_cond:
        cond_t = torch.from_numpy(np.stack([reference_scene(win)] * args.n))
        feeds["cond"] = cond_t.numpy()
    if buckets:
        dens_t = torch.arange(args.n) % (buckets + 1)
        feeds["density"] = dens_t.numpy()
    with torch.no_grad():
        ref = net(t, r, cond_t, dens_t).numpy()
    got = sess.run(None, feeds)[0]
    diff = float(np.abs(ref - got).max())
    agree = float((ref.argmax(1) == got.argmax(1)).mean())
    print(f"1. logits: max abs diff {diff:.2e}, argmax agreement {agree:.4%}")
    report["logits_max_abs_diff"], report["logits_argmax_agreement"] = diff, agree

    # 2. deterministic sampling, PyTorch vs numpy + ORT
    scene = np.stack([reference_scene(win)] * args.n) if use_cond else None
    dens = np.full(args.n, REFERENCE_DENSITY) if buckets else None
    with torch.no_grad():
        ts = diffusion.sample(net, args.n, (win, win), C, steps=args.steps, device="cpu", deterministic=True,
                              logit_bias=torch.from_numpy(bias),
                              cond=None if scene is None else torch.from_numpy(scene),
                              density=None if dens is None else torch.from_numpy(dens), empty_id=empty_id).numpy()
    os_ = ort_sample(sess, args.n, (win, win), C, args.steps, bias, scene, dens, empty_id)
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
                   None if dens is None else dens[:1], empty_id)
        full = time.perf_counter() - t0
        label = "1 thread" if threads == 1 else "all threads"
        print(f"3. CPU {label}: {fwd * 1000:.1f} ms per forward, {full:.2f} s per {args.steps}-step sample")
        timing[label] = {"forward_ms": round(fwd * 1000, 2), "sample_s": round(full, 3)}
    report["cpu_timing_batch1"] = timing
    json.dump(report, open(os.path.join(out_dir, "onnx_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
