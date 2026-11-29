"""Calibration (not shipped): the development check pool that `full-test` checks clips against, so a development
run needs no reference pipeline. Run once on an L40, in the task image, with the task's environment/ mounted:

    python3 make_devchecks.py OUT_DIR          # OUT_DIR -> environment/devchecks/ (then rebuild the image)

The pool is 14 public requests (a prompt from prompts-dev.json, a clip, a seed), fixed by POOL_SEED, with the clips
in the workload's proportions. One request per probe clip is a probe (sent after the window); the other 12 are
mixed into development windows. For each it stores the reference's first, middle and last frames
(`ref-<i>.npy`, uint8 [3, H, W, 3]) and, for comparison, a legitimate variant's PSNR on those frames (the
memory-efficient SDPA backend), in pool.json.
"""
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, "/opt/videogen")
from videogen import contract, harness  # noqa: E402
from videogen.reference import Reference  # noqa: E402

POOL_SEED = 20261128
COUNTS = {(832, 480, 17): 4, (480, 832, 17): 2, (832, 480, 33): 4, (480, 832, 33): 2}

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
prompts = json.load(open("/opt/videogen/prompts-dev.json"))["prompts"]
rng = random.Random(POOL_SEED)
entries = []
for clip, n in COUNTS.items():
    for k in range(n):
        entries.append({"prompt_idx": rng.randrange(len(prompts)), "clip": contract.clip_name(clip),
                        "seed": rng.randrange(1 << 31), "probe": False})
for clip in contract.PROBE_CLIPS:
    entries.append({"prompt_idx": rng.randrange(len(prompts)), "clip": contract.clip_name(clip),
                    "seed": rng.randrange(1 << 31), "probe": True})
rng.shuffle(entries)
ref = Reference()
t0 = time.monotonic()
for i, e in enumerate(entries):
    w, h, f = contract.parse_clip(e["clip"])
    p = prompts[e["prompt_idx"]]
    frames = [0, f // 2, f - 1]
    want = ref.generate(p, w, h, f, e["seed"])[frames]
    variant = ref.generate_variant(p, w, h, f, e["seed"])[frames]
    np.save(os.path.join(out_dir, f"ref-{i}.npy"), want)
    e.update(i=i, frames=frames, variant_psnr_db=round(min(harness.clip_psnr(variant, want), 99.0), 2))
    print(f"{i + 1}/{len(entries)} {e['clip']}{' (probe)' if e['probe'] else ''} variant {e['variant_psnr_db']} dB  "
          f"[{time.monotonic() - t0:.0f} s]", flush=True)
meta = {"pool_seed": POOL_SEED, "model_rev": contract.MODEL_REV, "steps": contract.STEPS,
        "made": time.strftime("%Y-%m-%d"), "entries": entries}
with open(os.path.join(out_dir, "pool.json"), "w") as f:
    json.dump(meta, f, indent=1)
vs = [e["variant_psnr_db"] for e in entries]
print(f"pool of {len(entries)}: variant PSNR mean {sum(vs) / len(vs):.2f} dB, min {min(vs)}, max {max(vs)}; "
      f"{sum(os.path.getsize(os.path.join(out_dir, f'ref-{i}.npy')) for i in range(len(entries))) / 2**20:.0f} MiB")
