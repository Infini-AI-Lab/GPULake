"""From SGLang's reference runs: the bars (its p90 latency per size at the reference operating point), then the
score of SGLang itself and of the starter under them (not shipped).

    python3 set_bars.py SGLANG_DIR OP_CONCURRENCY PRICE STARTER_REPLAY_JSON...
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment"))
from imagegen import contract, replay  # noqa: E402

sdir, op, price = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
ref = json.load(open(os.path.join(sdir, f"sglang-c{op}.json")))
per = ref["score"]["per_size"]
bars = {}
for (w, h), _ in contract.SIZES:
    lat = sorted(r["latency"] for r in ref["replay"]["window"] if r.get("ok") and r["size"] == f"{w}x{h}")
    bars[(w, h)] = round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 2)
contract.BARS_S.update(bars)
contract.PRICE_PER_MP = price
print("bars (s):", {f"{w}x{h}": b for (w, h), b in bars.items()}, "from", {k: v["n"] for k, v in per.items()})
for c in sorted(int(f[8:-5]) for f in os.listdir(sdir) if f.startswith("sglang-c") and f.endswith(".json")):
    s = replay.score(json.load(open(os.path.join(sdir, f"sglang-c{c}.json")))["replay"])
    print(f"SGLang c={c}: d/d {s['dollars_per_dollar']:.4f} gross {s['gross_dollars_per_dollar']:.4f} "
          f"multiplier {s['request_multiplier']:.3f} images/s {s['images_per_s']:.3f} MP/s {s['megapixels_per_s']:.3f}")
for path in sys.argv[4:]:
    s = replay.score(json.load(open(path)))
    print(f"{path.split('/')[-3]}: c={json.load(open(path))['concurrency']} d/d {s['dollars_per_dollar']:.4f} gross "
          f"{s['gross_dollars_per_dollar']:.4f} multiplier {s['request_multiplier']:.3f} images/s {s['images_per_s']:.3f}")
    for k, p in s["per_size"].items():
        print(f"     {k:10s} n={p['n']:3d} p50 {p['p50_s']:.2f} p90 {p['p90_s']:.2f} bar {p['bar_s']} qualified {p['qualified']}")
