"""Calibration (not shipped): re-render pool entries on this GPU and compare them with the stored references, to
confirm a reference rendered on one L40 is what the pinned pipeline gives on another (PSNR 99 = identical).

    python3 check_devchecks.py POOL_DIR [N]     # the pool's probe entries, plus N-6 window entries
"""
import json
import os
import sys

sys.path.insert(0, "/opt/imagegen")
from imagegen import contract, metrics  # noqa: E402
from imagegen.reference import Reference  # noqa: E402

pool_dir = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
entries = json.load(open(os.path.join(pool_dir, "pool.json")))["entries"]
pick = [e for e in entries if e["probe"]] + [e for e in entries if not e["probe"]]
prompts = json.load(open("/opt/imagegen/prompts-dev.json"))["prompts"]
ref = Reference()
out = []
for e in pick[:n]:
    w, h = contract.parse_size(e["size"])
    got = ref.generate(prompts[e["prompt_idx"]], w, h, e["seed"])
    with open(os.path.join(pool_dir, f"ref-{e['i']}.png"), "rb") as f:
        want = metrics.decode_png(f.read())
    out.append(round(min(metrics.psnr(got, want), 99.0), 2))
    print(f"entry {e['i']} {e['size']}: PSNR {out[-1]} dB against the stored reference", flush=True)
print("identical" if all(p == 99.0 for p in out) else "DIFFERENT", out)
