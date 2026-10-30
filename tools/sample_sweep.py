"""Run train/sample.py for several settings in one process (each GPU process exit can hang under WSL).

Usage (inside WSL): python -u tools/sample_sweep.py <ckpt> "--adjust 0.5" "--adjust 0.5 --rock" ...
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
import sample  # noqa: E402

ckpt, settings = sys.argv[1], sys.argv[2:]
for s in settings:
    print("==", s, flush=True)
    sys.argv = ["sample.py", ckpt] + s.split()
    sample.main()
print("done sweep")
