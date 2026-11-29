#!/usr/bin/env python3
"""The verdict: the measurement full-test runs, with this grader's frozen copy of the harness, on
both layers, with inputs drawn from corpora no development run uses (private corpus seeds) and a measurement
seed from a space disjoint from development seeds. Reward = the roofline fraction when every correctness check
holds, else 0."""
import json
import os
import random
import sys
import time

sys.path.insert(0, "/tests")            # this grader's own copy of hy4moe, not the image's
from hy4moe import harness  # noqa: E402

APP = "/app"
WEIGHTS = os.environ.get("HY4_WEIGHTS", "/opt/hy4moe/weights")
VERDICT_LAYERS = {9: 7_310_009, 30: 7_310_030}      # private corpus seeds (development uses 1009 / 1030)
OUT = "/logs/verifier"


def main():
    os.makedirs(OUT, exist_ok=True)
    seed = (1 << 31) + random.SystemRandom().randrange(1 << 31)    # development seeds are < 2^31
    print(f"verdict seed {seed}", flush=True)
    t0 = time.time()
    res = harness.run(APP,
                      [(f"{WEIGHTS}/layer{l:02d}.safetensors", s) for l, s in VERDICT_LAYERS.items()], seed,
                      log=lambda *x: print(*x, flush=True))
    res["wall_s"] = round(time.time() - t0, 1)
    reward = float(res["roofline_fraction"]) if res["status"] == "passed" else 0.0
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(OUT, "reward.json"), "w") as f:
        json.dump({"reward": reward}, f)
    print("VERDICT " + harness.summary(res) + f"; reward {reward:.4f} [{res['wall_s']:.0f} s]")
    for w in res["why"]:
        print("  " + w.replace("\n", "\n  "))


if __name__ == "__main__":
    main()
