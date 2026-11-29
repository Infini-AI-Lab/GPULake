"""Development driver (not shipped): run the harness on a candidate directory (its roofline fraction).

    python3 dev_run.py APP_DIR LAYER_DIR [--buckets 0,1,...] [--seed N] [--no-extra]
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "environment"))
from hy4moe import harness  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("app")
ap.add_argument("layer_dir")
ap.add_argument("--buckets", default=None)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--no-extra", action="store_true")
ap.add_argument("--out", default=None)
a = ap.parse_args()
seed = a.seed if a.seed is not None else random.randrange(1 << 30)
layers = [(os.path.join(a.layer_dir, f), 1000 + int(f[5:7])) for f in sorted(os.listdir(a.layer_dir))
          if f.endswith(".safetensors")]
t0 = time.time()
res = harness.run(a.app, layers, seed,
                  buckets=[int(b) for b in a.buckets.split(",")] if a.buckets else None, extra=not a.no_extra)
print(harness.summary(res), f"({time.time() - t0:.0f} s)")
for c in res["checks"]:
    print(f"  check {c['what']:34s} ok={c['ok']} max {c.get('max_err', float('nan')):.4f} "
          f"mean {c.get('mean_err', float('nan')):.4f} tied {c.get('tied')}")
if a.out:
    harness.save(res, a.out)
