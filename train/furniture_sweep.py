"""Fill val rooms with a furniture checkpoint at several logit adjustments (and step counts) and compare with real rooms.

Usage (inside WSL, one GPU process):
  ~/venvs/dm/bin/python -u train/furniture_sweep.py runs/f1_mdm/ckpt_last.pt [--adjust 0,0.25,0.5,0.75,1]
      [--steps 16] [--n 1024] [--out runs/f1_mdm/sweep]
Writes per setting samples_<tag>.png / .txt and metrics_<tag>.json, and sweep.json with the table; ends with "done".
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import diffusion  # noqa: E402
import furniture_metrics  # noqa: E402
import model as model_lib  # noqa: E402
import plot_run  # noqa: E402
from train import ROOT, furniture_bootstrap  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--adjust", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--steps", default="16")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    net = model_lib.build(cfg, state["num_classes"]).to(dev)
    net.load_state_dict(state["ema"])
    net.eval()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "sweep")
    os.makedirs(out, exist_ok=True)
    set_dir = os.path.join(ROOT, cfg["set"])
    train_set = data.WindowSet(set_dir, "train", dev)
    val_set = data.WindowSet(set_dir, "val", dev)
    C = train_set.num_classes
    weights, _ = train_set.class_weights(cfg["weight_power"], cfg["weight_cap"], cfg.get("weight_power_class"))
    tk = furniture_metrics.Tokens(train_set.manifest)
    logp = tk.type_class_logp(train_set.cells_np, train_set.rtype_np)
    idx = np.random.default_rng(0).permutation(len(val_set))[:args.n]
    ref = furniture_metrics.compute(val_set.cells_np[idx], val_set.cond_np[idx], val_set.rtype_np[idx], tk, logp)
    floor = furniture_bootstrap(val_set, idx, min(256, args.n), tk, logp, replace=False, seed=1)
    ml = furniture_metrics.METRIC_LIST
    t = torch.from_numpy(idx).to(dev)
    rows = {}
    for steps in [int(s) for s in args.steps.split(",")]:
        for adj in [float(a) for a in args.adjust.split(",")]:
            tag = f"a{adj:g}_s{steps}"
            bias = torch.from_numpy(data.logit_bias(weights.cpu().numpy(), adj)).to(dev) if adj else None
            g = torch.Generator(device=dev).manual_seed(42)
            samples = []
            with torch.no_grad():
                for a in range(0, len(idx), args.batch):
                    tt = t[a:a + args.batch]
                    samples.append(diffusion.sample(net, len(tt), tuple(val_set.cells.shape[1:]), C, steps=steps,
                                                    temperature=cfg.get("temperature", 1.0),
                                                    conf_noise=cfg.get("conf_noise", 4.5), generator=g, device=dev,
                                                    cond=val_set.cond[tt], density=val_set.density[tt], empty_id=0,
                                                    logit_bias=bias).cpu().numpy())
            samples = np.concatenate(samples)
            cnp, rnp = val_set.cond_np[idx], val_set.rtype_np[idx]
            gen = furniture_metrics.compute(samples, cnp, rnp, tk, logp)
            boot = furniture_bootstrap(val_set, idx, len(idx), tk, logp, cells=samples, n=50)
            d = plot_run.distance(gen, ref, ml)
            rows[tag] = {"adjust": adj, "steps": steps, "distance": d, **gen}
            furniture_metrics.png_sheet(samples[:64], cnp[:64], tk, os.path.join(out, f"samples_{tag}.png"))
            with open(os.path.join(out, f"samples_{tag}.txt"), "w", encoding="utf-8") as f:
                f.write(furniture_metrics.ascii_sheet(samples[:12], cnp[:12], rnp[:12], tk))
            np.savez_compressed(os.path.join(out, f"cells_{tag}.npz"), cells=samples.astype(np.uint16), idx=idx)
            json.dump({"real": ref, "generated": gen, "generated_boot": boot, "real_subsets": floor,
                       "metric_list": ml, "label": "Val rooms"}, open(os.path.join(out, f"metrics_{tag}.json"), "w"))
            print(f"{tag}: " + plot_run.distance_line(ref, gen, boot, floor, ml).strip(), flush=True)
    keys = [k for k, _, _ in ml]
    print("\n" + "metric".ljust(22) + "real".rjust(9) + "".join(k.rjust(11) for k in rows))
    for k in keys + ["distance"]:
        print(k.ljust(22) + (f"{ref[k]:9.4f}" if k in ref else " " * 9)
              + "".join(f"{r[k]:11.4f}" for r in rows.values()))
    json.dump({"real": ref, "rows": rows}, open(os.path.join(out, "sweep.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
