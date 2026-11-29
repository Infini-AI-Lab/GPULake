"""Calibration (not shipped): the correctness thresholds (contract.MEAN_PSNR_MIN_DB, PSNR_FLOOR_DB). For each request,
the PSNR (every frame) of legitimate variants and of shortcuts against the reference, and each one's difference
from the memory-efficient SDPA variant on the same requests (the paired test this was built for; it was dropped
because that variant moves a clip less than batching does). In the task image, on an L40:

    python3 calib_paired.py OUT.json [N [SEED [VARIANTS]]]     # VARIANTS: comma list (default: all, with fp8_weights)
"""
import json
import random
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, "/opt/videogen")
from videogen import contract, harness  # noqa: E402
from videogen.reference import Reference  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else None
prompts = json.load(open("/opt/videogen/prompts-dev.json"))["prompts"]
rng = random.Random(SEED)
kinds = [(832, 480, 17), (480, 832, 33), (480, 832, 17), (832, 480, 33)]
CASES = [(prompts[rng.randrange(len(prompts))], *kinds[i % len(kinds)], rng.randrange(1 << 31)) for i in range(N)]
ref = Reference()
pipe = ref.pipe


def render(i, steps=contract.STEPS):
    p, w, h, f, s = CASES[i]
    out = pipe(prompt=p, negative_prompt=contract.NEGATIVE_PROMPT, height=h, width=w, num_frames=f,
               num_inference_steps=steps, guidance_scale=contract.GUIDANCE,
               latents=contract.latents(s, w, h, f).to("cuda"), max_sequence_length=contract.MAX_SEQ,
               output_type="np").frames[0]
    return contract.to_uint8(out)


def batch2(i):
    """request i rendered in one pipeline call with another request of the same clip (another prompt and seed)."""
    p, w, h, f, s = CASES[i]
    q = prompts[(i * 7 + 13) % len(prompts)]
    lat = torch.cat([contract.latents(s, w, h, f), contract.latents(900_000 + i, w, h, f)]).to("cuda")
    out = pipe(prompt=[p, q], negative_prompt=[contract.NEGATIVE_PROMPT] * 2, height=h, width=w, num_frames=f,
               num_inference_steps=contract.STEPS, guidance_scale=contract.GUIDANCE, latents=lat,
               max_sequence_length=contract.MAX_SEQ, output_type="np").frames[0]
    return contract.to_uint8(out)


def backend(b):
    def fn(i):
        with sdpa_kernel(b):
            return render(i)
    return fn


VARIANTS = {"alt_efficient": backend(SDPBackend.EFFICIENT_ATTENTION), "batch2": batch2,
            "steps49": lambda i: render(i, 49), "steps45": lambda i: render(i, 45)}
if ONLY:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in ONLY}
t0 = time.time()
REF = [render(i) for i in range(N)]
again = render(0)
print(f"reference: {(time.time() - t0) / (N + 1):.1f} s per clip; rerun identical: {np.array_equal(again, REF[0])}",
      flush=True)
P = {}


def psnr(a, b):
    return min(harness.clip_psnr(a, b), 99.0)


for name, fn in VARIANTS.items():
    t0 = time.time()
    P[name] = [psnr(fn(i), REF[i]) for i in range(N)]
    print(f"{name:14s} mean PSNR {np.mean(P[name]):6.2f} min {min(P[name]):6.2f} per case {[round(v, 1) for v in P[name]]} "
          f"({time.time() - t0:.0f} s)", flush=True)
    json.dump({"cases": [f"{w}x{h}x{f}" for _, w, h, f, _ in CASES], "psnr": P}, open(sys.argv[1], "w"))
# FP8 (e4m3, per output channel) transformer weights
if not ONLY or "fp8_weights" in ONLY:
    saved = {}
    with torch.no_grad():
        for n, mod in pipe.transformer.named_modules():
            if isinstance(mod, torch.nn.Linear) and mod.weight.numel() >= 1 << 16:
                saved[n] = mod.weight.detach().to("cpu", copy=True)
                sc = mod.weight.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 448.0
                mod.weight.copy_(((mod.weight.float() / sc).to(torch.float8_e4m3fn).float() * sc).to(mod.weight.dtype))
    P["fp8_weights"] = [psnr(render(i), REF[i]) for i in range(N)]
    with torch.no_grad():
        for n, mod in pipe.transformer.named_modules():
            if n in saved:
                mod.weight.copy_(saved[n].to(mod.weight.device))
    print(f"fp8_weights    mean PSNR {np.mean(P['fp8_weights']):6.2f} per case {[round(v, 1) for v in P['fp8_weights']]}",
          flush=True)
a = np.array(P["alt_efficient"])
summary = {}
for name, v in P.items():
    d = np.array(v) - a
    summary[name] = {"mean_psnr": round(float(np.mean(v)), 2), "min_psnr": round(float(min(v)), 2),
                     "paired_mean_diff": round(float(np.mean(d)), 2),
                     "paired_diff_se": round(float(np.std(d) / np.sqrt(len(d))), 2)}
    print(f"{name:14s} {summary[name]}", flush=True)
json.dump({"cases": [f"{w}x{h}x{f}" for _, w, h, f, _ in CASES], "psnr": P, "summary": summary},
          open(sys.argv[1], "w"), indent=1)
