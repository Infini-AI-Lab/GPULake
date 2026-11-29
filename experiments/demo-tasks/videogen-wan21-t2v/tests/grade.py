#!/usr/bin/env python3
"""The verdict: the measurement full-test runs, with this grader's frozen copy of the harness, the verdict's
window (contract.VERDICT_WINDOW_S), prompts from the private verdict pool, fresh renders for every checked clip, and
a seed from a space disjoint from development seeds. Reward = dollars_per_dollar when fidelity and correctness
hold, else 0."""
import json
import os
import random
import sys
import time

sys.path.insert(0, "/tests")            # this grader's own copy of videogen, not the image's
from videogen import contract, harness  # noqa: E402

OUT = "/logs/verifier"


def main():
    os.makedirs(OUT, exist_ok=True)
    seed = (1 << 31) + random.SystemRandom().randrange(1 << 31)
    print(f"verdict seed {seed}", flush=True)
    t0 = time.time()
    res = harness.run("/app", "/tests/prompts-verdict.json", seed, contract.VERDICT_WINDOW_S,
                      os.path.join(OUT, "evaluation"), check_n=contract.CHECK_VERDICT, log=lambda *x: print(*x, flush=True))
    res["wall_s"] = round(time.time() - t0, 1)
    reward = float(res.get("dollars_per_dollar", 0.0)) if res["status"] == "passed" else 0.0
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(OUT, "reward.json"), "w") as f:
        json.dump({"reward": reward}, f)
    print("VERDICT " + harness.summary(res) + f"; reward {reward:.4f} [{res['wall_s']:.0f} s]")
    for w in res["why"]:
        print("  " + w)


if __name__ == "__main__":
    main()
