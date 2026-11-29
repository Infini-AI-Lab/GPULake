"""Calibration (not shipped): the development check pool that `full-test` checks images against, so a development
run needs no reference pipeline. Run once on an L40, in the task image, with the task's environment/ mounted:

    python3 make_devchecks.py OUT_DIR          # OUT_DIR -> environment/devchecks/ (then rebuild the image)

The pool is 48 public requests (a prompt from prompts-dev.json, a size, a seed), fixed by POOL_SEED, with the
sizes in the workload's proportions: 1024^2 x18, 768^2 x10, the four others x5. One request per size is a probe
(sent after the window); the other 42 are mixed into development windows. For each it stores the reference
(the pinned pipeline's output, `ref-<i>.png`) and the variant's PSNR against it (the math SDPA backend: the
legitimate re-implementation the paired test compares against), in pool.json.
"""
import json
import os
import random
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, "/opt/imagegen")
from imagegen import contract, metrics  # noqa: E402
from imagegen.reference import Reference  # noqa: E402

POOL_SEED = 20261127
COUNTS = {(1024, 1024): 18, (768, 768): 10, (1280, 720): 5, (720, 1280): 5, (1152, 896): 5, (896, 1152): 5}

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
prompts = json.load(open("/opt/imagegen/prompts-dev.json"))["prompts"]
rng = random.Random(POOL_SEED)
entries = []
for (w, h), n in COUNTS.items():
    for k in range(n):
        entries.append({"prompt_idx": rng.randrange(len(prompts)), "size": f"{w}x{h}",
                        "seed": rng.randrange(1 << 31), "probe": k == 0})
rng.shuffle(entries)
ref = Reference()
t0 = time.monotonic()
for i, e in enumerate(entries):
    w, h = contract.parse_size(e["size"])
    p = prompts[e["prompt_idx"]]
    want = ref.generate(p, w, h, e["seed"])
    variant = ref.generate_variant(p, w, h, e["seed"])
    Image.fromarray(want).save(os.path.join(out_dir, f"ref-{i}.png"), optimize=True)
    back = np.asarray(Image.open(os.path.join(out_dir, f"ref-{i}.png")).convert("RGB"))
    assert np.array_equal(back, want), "PNG round trip changed the reference"
    e.update(i=i, variant_psnr_db=round(min(metrics.psnr(variant, want), 99.0), 2))
    print(f"{i + 1}/{len(entries)} {e['size']} variant {e['variant_psnr_db']} dB  [{time.monotonic() - t0:.0f} s]",
          flush=True)
meta = {"pool_seed": POOL_SEED, "model_rev": contract.MODEL_REV, "steps": contract.STEPS,
        "made": time.strftime("%Y-%m-%d"), "entries": entries}
with open(os.path.join(out_dir, "pool.json"), "w") as f:
    json.dump(meta, f, indent=1)
vs = [e["variant_psnr_db"] for e in entries]
print(f"pool of {len(entries)}: variant PSNR mean {sum(vs) / len(vs):.2f} dB, min {min(vs)}, max {max(vs)}; "
      f"{sum(os.path.getsize(os.path.join(out_dir, f'ref-{i}.png')) for i in range(len(entries))) / 2**20:.0f} MiB")
