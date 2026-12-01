"""Write the deterministic reference sample for checking the C# sampler (tools/csharp_check, in-game dev action).

Runs export_onnx.ort_sample (numpy + ONNX Runtime, argmax, no noise) on one grid and writes it one character per cell
(category id in base 36: 0-9, then a-z), one line per row, row 0 (south) first - the same format as the C# side writes.
Models with more than 36 categories (furniture) write decimal ids separated by spaces instead.
Models with a condition / density input are sampled on export_onnx.reference_scene with REFERENCE_DENSITY; models with
the whole-base input with it set to 1; v5 models with export_onnx.reference_edge (east side blocked, the rest
exposed) and quality REFERENCE_QUALITY (the best bucket); v7+ models with export_onnx.REFERENCE_ROOMS; v8 models with
known = REFERENCE_KNOWN, dig on and dig_bias REFERENCE_DIG_BIAS.

Usage (CPU is enough): python -u train/ort_reference.py Models/v1_mdm [out.txt]
"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_onnx import (REFERENCE_DENSITY, REFERENCE_DIG_BIAS, REFERENCE_KNOWN, ort_sample,  # noqa: E402
                         reference_edge, reference_rooms, reference_scene)

REFERENCE_QUALITY = 3

DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def main():
    model_dir = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(model_dir, "ref_deterministic.txt")
    meta = json.load(open(os.path.join(model_dir, "model_meta.json")))
    sess = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), providers=["CPUExecutionProvider"])
    n = meta["window"]
    cond = reference_scene(n)[None] if meta.get("cond_classes") else None
    density = np.array([REFERENCE_DENSITY]) if meta.get("density_buckets") else None
    empty_id = next(int(k) for k, v in meta["categories"].items() if v == "empty")
    whole = np.array([1]) if meta.get("whole_input") else None
    edge = reference_edge(n, meta["edge_band"])[None] if meta.get("edge_band") else None
    quality = np.array([REFERENCE_QUALITY]) if meta.get("quality_buckets") else None
    rooms = reference_rooms(meta["rooms_input"], meta["room_cap"])[None] if meta.get("rooms_input") else None
    known = np.array([REFERENCE_KNOWN]) if meta.get("known_input") else None
    dig = bool(meta.get("dig"))
    grid = ort_sample(sess, 1, (n, n), meta["num_classes"], meta["sampler"]["steps"],
                      np.array(meta["logit_bias"], np.float32), cond, density, empty_id, whole, edge, quality, rooms,
                      known, dig, REFERENCE_DIG_BIAS if dig else 0.0)[0]
    with open(out, "w", newline="\n") as f:
        if meta["num_classes"] <= len(DIGITS):
            f.write("".join("".join(DIGITS[int(v)] for v in row) + "\n" for row in grid))
        else:   # furniture model (256 tokens): decimal ids separated by spaces
            f.write("".join(" ".join(str(int(v)) for v in row) + "\n" for row in grid))
    print(f"wrote {out} (ONNX Runtime {ort.__version__})")


if __name__ == "__main__":
    main()
