"""Train the masked discrete diffusion model on a window set.

Run inside WSL (see tools/README.md for the ROCm setup):
  HSA_ENABLE_DXG_DETECTION=1 ~/venvs/dm/bin/python -u train/train.py configs/train_v1.json [--epochs N]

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
import data  # noqa: E402
import diffusion  # noqa: E402
import masks  # noqa: E402
import metrics  # noqa: E402
import model as model_lib  # noqa: E402
import render  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULTS = {
    "base": 64, "mults": [1, 2, 4], "nres": 2, "attn_levels": [2], "heads": 4, "dropout": 0.1,
    "batch": 64, "epochs": 150, "lr": 3e-4, "wd": 0.01, "warmup_steps": 500, "ema": 0.999,
    "weight_power": 0.5, "weight_cap": 20.0, "grad_clip": 1.0,
    "eval_every": 10, "eval_ratios": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    "sample_n": 64, "sample_steps": 16, "temperature": 1.0, "conf_noise": 4.5, "seed": 1,
    "cond_classes": 0, "unbuildable_p": 0.0, "block_p": 0.0, "density_buckets": 0, "density_drop": 0.2,
    "weight_power_class": {},
}


def reference_metrics(sets, names, limit=1024, seed=0, rock=False):
    """Metrics on real windows without masked cells (complete layouts only). rock=False: windows without rock;
    rock=True: windows with rock, measured with their condition grid."""
    clean, conds = [], []
    for s in sets:
        has_rock = (s.cond_np > 0).any(axis=(1, 2))
        keep = (s.loss_mask_np | (s.cond_np > 0)).all(axis=(1, 2)) & (has_rock == rock)
        clean.append(s.cells_np[keep])
        conds.append(s.cond_np[keep])
    clean, conds = np.concatenate(clean), np.concatenate(conds)
    rng = np.random.default_rng(seed)
    if len(clean) > limit:
        pick = rng.choice(len(clean), limit, replace=False)
        clean, conds = clean[pick], conds[pick]
    return metrics.compute(clean, names, conds if rock else None), len(clean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(args.config, encoding="utf-8")))
    if args.epochs:
        cfg["epochs"] = args.epochs
    out = os.path.join(ROOT, "runs", cfg["name"])
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    set_dir = os.path.join(ROOT, cfg["set"])
    train_set = data.WindowSet(set_dir, "train", dev)
    val_set = data.WindowSet(set_dir, "val", dev)
    C, mask_token = train_set.num_classes, train_set.mask_token
    weights, freq = train_set.class_weights(cfg["weight_power"], cfg["weight_cap"], cfg["weight_power_class"])
    density_edges = None
    if cfg["density_buckets"]:
        density_edges = train_set.density_edges(cfg["density_buckets"])
        train_set.set_density(density_edges)
        val_set.set_density(density_edges)
        print("density bucket edges (structure share):", [round(e, 4) for e in density_edges])
    use_cond = cfg["cond_classes"] > 0
    empty_id = next(i for i, nm in train_set.names.items() if nm == "empty")
    print(f"device {dev}; train {len(train_set)} / val {len(val_set)} windows; {C} categories")
    print("class weights:", {train_set.names[i]: round(float(w), 2) for i, w in enumerate(weights.tolist())})

    net = model_lib.build(cfg, C).to(dev)
    ema = model_lib.build(cfg, C).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f"model: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters")

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_per_epoch = len(train_set) // cfg["batch"]
    total = steps_per_epoch * cfg["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    ref, n_ref = reference_metrics([train_set, val_set], train_set.names)
    print(f"reference metrics from {n_ref} clean real windows")
    rock_idx = None
    if use_cond:
        ref_rock, n_rock = reference_metrics([train_set, val_set], train_set.names, rock=True)
        print(f"rock reference metrics from {n_rock} clean real windows with rock")
        rock_idx = np.nonzero((val_set.cond_np > 0).any(axis=(1, 2)))[0]
        rock_idx = rock_idx[np.random.default_rng(0).permutation(len(rock_idx))[:cfg["sample_n"]]]
    log = open(os.path.join(out, "log.jsonl"), "a")
    best = float("inf")
    ema_params, net_params = list(ema.parameters()), list(net.parameters())

    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        t0 = time.perf_counter()
        loss_sum = torch.zeros((), device=dev)
        for x0, lm, cond, dens in train_set.batches(cfg["batch"], gen):
            if use_cond and cfg["unbuildable_p"]:
                cond = masks.unbuildable(x0, cond, empty_id, cfg["unbuildable_p"], gen)
            region = None
            if cfg["block_p"]:
                region = masks.block(x0.shape[0], x0.shape[1], x0.shape[2], cfg["block_p"], gen, dev)
            if dens is not None:
                drop = torch.rand(dens.shape, device=dev, generator=gen) < cfg["density_drop"]
                dens = torch.where(drop, torch.full_like(dens, cfg["density_buckets"]), dens)
            loss = diffusion.masked_loss(net, x0, lm, weights, mask_token, gen,
                                         cond=cond if use_cond else None, density=dens, region=region)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            torch._foreach_lerp_(ema_params, net_params, 1.0 - cfg["ema"])
            loss_sum += loss.detach()
        train_loss = float(loss_sum) / steps_per_epoch     # one device->host sync per epoch

        res = diffusion.eval_loss(ema, val_set.cells, val_set.loss_mask, weights, mask_token,
                                  cfg["eval_ratios"], seed=1234, cond=val_set.cond if use_cond else None,
                                  density=val_set.density)
        val_loss = float(sum(v[0] for v in res.values()) / len(res))
        val_acc = {p: round(float(v[1]), 4) for p, v in res.items()}
        dt = time.perf_counter() - t0
        rec = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
               "val_acc": val_acc, "lr": sched.get_last_lr()[0], "sec": round(dt, 1)}
        print(f"epoch {epoch:4d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"acc@0.5 {val_acc.get(0.5, 0):.3f} acc@1.0 {val_acc.get(1.0, 0):.3f}  {dt:.1f}s", flush=True)

        state = {"cfg": cfg, "num_classes": C, "names": train_set.names, "chars": train_set.chars,
                 "density_edges": density_edges,
                 "ema": ema.state_dict(), "net": net.state_dict(), "epoch": epoch, "val_loss": val_loss}
        torch.save(state, os.path.join(out, "ckpt_last.pt"))
        if val_loss < best:
            best = val_loss
            torch.save(state, os.path.join(out, "ckpt_best.pt"))
            rec["best"] = True

        if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            g = torch.Generator(device=dev).manual_seed(42)
            win = val_set.cells.shape[1:]
            samples = diffusion.sample(ema, cfg["sample_n"], tuple(win), C, steps=cfg["sample_steps"],
                                       temperature=cfg["temperature"], conf_noise=cfg["conf_noise"],
                                       generator=g, device=dev).cpu().numpy()
            gen_m = metrics.compute(samples, train_set.names)
            tag = f"e{epoch:03d}"
            with open(os.path.join(out, f"samples_{tag}.txt"), "w", encoding="utf-8") as f:
                f.write(render.ascii_sheet(samples[:8], train_set.chars))
            render.png_sheet(samples, train_set.names, os.path.join(out, f"samples_{tag}.png"))
            json.dump({"real": ref, "generated": gen_m}, open(os.path.join(out, f"metrics_{tag}.json"), "w"), indent=1)
            print(metrics.table(ref, gen_m), flush=True)
            rec["metrics"] = gen_m
            if rock_idx is not None and len(rock_idx):
                cond = val_set.cond[torch.from_numpy(rock_idx).to(dev)]
                samples = diffusion.sample(ema, len(rock_idx), tuple(win), C, steps=cfg["sample_steps"],
                                           temperature=cfg["temperature"], conf_noise=cfg["conf_noise"],
                                           generator=g, device=dev, cond=cond, empty_id=empty_id).cpu().numpy()
                cnp = cond.cpu().numpy()
                rock_m = metrics.compute(samples, train_set.names, cnp)
                with open(os.path.join(out, f"samples_rock_{tag}.txt"), "w", encoding="utf-8") as f:
                    f.write(render.ascii_sheet(samples[:8], train_set.chars, cond=cnp[:8]))
                render.png_sheet(samples, train_set.names, os.path.join(out, f"samples_rock_{tag}.png"), cond=cnp)
                json.dump({"real": ref_rock, "generated": rock_m},
                          open(os.path.join(out, f"metrics_rock_{tag}.json"), "w"), indent=1)
                print("with rock:\n" + metrics.table(ref_rock, rock_m), flush=True)
                rec["metrics_rock"] = rock_m
        log.write(json.dumps(rec) + "\n")
        log.flush()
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
