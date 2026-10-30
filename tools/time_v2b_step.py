"""Time the parts of one v2b training step (masks, loss forward/backward) on the GPU.

Run inside WSL: HSA_ENABLE_DXG_DETECTION=1 ~/venvs/dm/bin/python -u tools/time_v2b_step.py [config] [--steps 20]
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
import data, diffusion, masks, model as model_lib  # noqa: E402
from train import DEFAULTS  # noqa: E402


def timed(fn, n, dev):
    fn()
    torch.cuda.synchronize(dev)
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(dev)
    return (time.perf_counter() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=os.path.join(ROOT, "configs", "train_v2b.json"))
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(a.config, encoding="utf-8")))
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1)
    ts = data.WindowSet(os.path.join(ROOT, cfg["set"]), "train", dev)
    ts.set_density(ts.density_edges(cfg["density_buckets"]))
    C = ts.num_classes
    empty_id = next(i for i, nm in ts.names.items() if nm == "empty")
    weights, _ = ts.class_weights(cfg["weight_power"], cfg["weight_cap"], cfg["weight_power_class"])
    net = model_lib.build(cfg, C).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    x0, lm, cond, dens = next(ts.batches(cfg["batch"], gen))
    print(f"batch {tuple(x0.shape)}", flush=True)

    t_unb = timed(lambda: masks.unbuildable(x0, cond, empty_id, cfg["unbuildable_p"], gen), a.steps, dev)
    print(f"unbuildable mask  {t_unb:8.1f} ms", flush=True)
    t_blk = timed(lambda: masks.block(*x0.shape, cfg["block_p"], gen, dev), a.steps, dev)
    print(f"block mask        {t_blk:8.1f} ms", flush=True)
    c2 = masks.unbuildable(x0, cond, empty_id, cfg["unbuildable_p"], gen)
    reg = masks.block(*x0.shape, cfg["block_p"], gen, dev)

    def step(cond_=None, dens_=None, reg_=None):
        loss = diffusion.masked_loss(net, x0, lm, weights, ts.mask_token, gen, cond=cond_, density=dens_, region=reg_)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    print(f"step, no extras   {timed(lambda: step(), a.steps, dev):8.1f} ms", flush=True)
    print(f"step, all inputs  {timed(lambda: step(c2, dens, reg), a.steps, dev):8.1f} ms", flush=True)
    print("done")


if __name__ == "__main__":
    main()
