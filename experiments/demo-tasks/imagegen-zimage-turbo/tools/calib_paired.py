"""Calibration 2 (not shipped): the paired correctness test. For each request, PSNR of a variant against the
reference minus PSNR of the grader's own legitimate variant (the same pipeline with the math SDPA backend) against
the reference. Legitimate implementations should sit near 0 on average; shortcuts well below.

    python3 calib_paired.py OUT.json [N]
"""
import json
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, "/opt/imagegen")
from imagegen import contract, metrics  # noqa: E402
from imagegen.reference import Reference  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
prompts = json.load(open("/opt/imagegen/prompts-dev.json"))["prompts"]
sizes, weights = zip(*contract.SIZES)
import random  # noqa: E402
rng = random.Random(7)
CASES = [(prompts[rng.randrange(len(prompts))], *rng.choices(sizes, weights)[0], rng.randrange(1 << 31)) for _ in range(N)]
ref = Reference()
pipe = ref.pipe
out = {"n": N, "variants": {}}


def gen_batch(i, k):
    """request i rendered in a batch of k same-size requests (the others: different prompts and seeds)."""
    p, w, h, s = CASES[i]
    others = [(prompts[(i * 7 + j * 13) % len(prompts)], 900_000 + i * 10 + j) for j in range(k - 1)]
    lat = torch.cat([contract.latents(s, w, h)] + [contract.latents(sj, w, h) for _, sj in others]).to("cuda")
    ims = pipe(prompt=[p] + [q for q, _ in others], height=h, width=w, num_inference_steps=contract.STEPS,
               guidance_scale=contract.GUIDANCE, latents=lat, max_sequence_length=contract.MAX_SEQ).images
    return np.asarray(ims[0].convert("RGB"))


VARIANTS = {
    "alt_math": lambda i: (lambda: (_ for _ in ()).throw(RuntimeError()))(),   # placeholder, set below
    "batch2": lambda i: gen_batch(i, 2),
    "batch4": lambda i: gen_batch(i, 4),
    "steps8": lambda i: ref.generate(*CASES[i], num_inference_steps=8),
    "steps7": lambda i: ref.generate(*CASES[i], num_inference_steps=7),
}


def alt(i):
    with sdpa_kernel(SDPBackend.MATH):
        return ref.generate(*CASES[i])


VARIANTS["alt_math"] = alt
t0 = time.time()
REF = [ref.generate(*c) for c in CASES]
print(f"reference: {(time.time() - t0) / N:.2f} s per image", flush=True)
P = {}
for name, fn in VARIANTS.items():
    t0 = time.time()
    P[name] = [metrics.psnr(fn(i), REF[i]) for i in range(N)]
    print(f"{name:10s} mean PSNR {np.mean(np.minimum(P[name], 99)):6.2f} min {min(P[name]):6.2f} ({time.time() - t0:.0f} s)",
          flush=True)
    json.dump({"cases": [f"{w}x{h}" for _, w, h, _ in CASES], "psnr": P}, open(sys.argv[1], "w"))
# FP8 (e4m3, per output channel) DiT weights
orig = pipe.transformer
saved = {}
with torch.no_grad():
    for n, mod in orig.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.numel() >= 1 << 16:
            saved[n] = mod.weight.detach().to("cpu", copy=True)
            sc = mod.weight.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 448.0
            mod.weight.copy_(((mod.weight.float() / sc).to(torch.float8_e4m3fn).float() * sc).to(mod.weight.dtype))
P["fp8_weights"] = [metrics.psnr(ref.generate(*CASES[i]), REF[i]) for i in range(N)]
with torch.no_grad():
    for n, mod in orig.named_modules():
        if n in saved:
            mod.weight.copy_(saved[n].to(mod.weight.device))
print(f"fp8_weights mean PSNR {np.mean(P['fp8_weights']):6.2f}", flush=True)
a = np.minimum(np.array(P["alt_math"]), 99)
summary = {}
for name, v in P.items():
    d = np.minimum(np.array(v), 99) - a
    summary[name] = {"mean_psnr": round(float(np.mean(np.minimum(v, 99))), 2), "min_psnr": round(float(min(v)), 2),
                     "paired_mean_diff": round(float(np.mean(d)), 2),
                     "paired_diff_se": round(float(np.std(d) / np.sqrt(len(d))), 2)}
    print(f"{name:12s} {summary[name]}", flush=True)
json.dump({"cases": [f"{w}x{h}" for _, w, h, _ in CASES], "psnr": P, "summary": summary}, open(sys.argv[1], "w"), indent=1)
