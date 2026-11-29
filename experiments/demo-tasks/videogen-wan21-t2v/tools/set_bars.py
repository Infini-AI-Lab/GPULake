"""From SGLang's reference runs: the bars (its p90 latency per clip length at the reference operating point, over
both orientations, which have the same arithmetic), then the score of SGLang itself and of the starter under them
(not shipped).

    python3 set_bars.py SGLANG_DIR OP_CONCURRENCY [STARTER_REPLAY_JSON...]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment"))
from videogen import contract, replay  # noqa: E402

sdir, op = sys.argv[1], int(sys.argv[2])
ref = json.load(open(os.path.join(sdir, f"sglang-c{op}.json")))
bars, counts = {}, {}
for f in sorted({c[2] for c, _ in contract.CLIPS}):
    lat = sorted(r["latency"] for r in ref["replay"]["window"] if r.get("ok") and contract.parse_clip(r["clip"])[2] == f)
    counts[f"{f} frames"] = len(lat)
    bar = round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 2) if lat else None
    for clip, _ in contract.CLIPS:
        if clip[2] == f:
            bars[clip] = bar
contract.BARS_S.update(bars)
print("BARS_S =", "{" + ", ".join(f"{k}: {v}" for k, v in bars.items()) + "}", "from", counts)
for c in sorted(int(f[8:-5]) for f in os.listdir(sdir) if f.startswith("sglang-c") and f.endswith(".json")):
    s = replay.score(json.load(open(os.path.join(sdir, f"sglang-c{c}.json")))["replay"])
    print(f"SGLang c={c}: d/d {s['dollars_per_dollar']:.4f} gross {s['gross_dollars_per_dollar']:.4f} "
          f"clips/s {s['clips_per_s']:.4f} utilization {s['compute_utilization']:.3f} "
          f"qualified {s['qualified']}/{s['requests']} billed {s['billed_s']} s")
for path in sys.argv[3:]:
    d = json.load(open(path))
    s = replay.score(d)
    print(f"{path}: c={d['concurrency']} d/d {s['dollars_per_dollar']:.4f} gross {s['gross_dollars_per_dollar']:.4f} "
          f"clips/s {s['clips_per_s']:.4f} utilization {s['compute_utilization']:.3f} "
          f"qualified {s['qualified']}/{s['requests']} billed {s['billed_s']} s")
