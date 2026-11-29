"""Calibration (not shipped): how far legitimate implementations and shortcuts land from the reference image,
in PSNR / SSIM, to set the correctness tolerance. Runs in the task image on one GPU.

    python3 calib_images.py OUT.json
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/opt/imagegen")
from imagegen import contract, metrics  # noqa: E402
from imagegen.reference import Reference  # noqa: E402

prompts = json.load(open("/opt/imagegen/prompts-dev.json"))["prompts"]
SIZES = [(1024, 1024), (768, 768), (1280, 720), (896, 1152), (1024, 1024), (1152, 896), (720, 1280), (768, 768)]
CASES = [(prompts[(i * 37) % len(prompts)], w, h, 1000 + i) for i, (w, h) in enumerate(SIZES)]
OTHER = [(prompts[(i * 53 + 11) % len(prompts)], 5000 + i) for i in range(len(CASES))]

ref = Reference()
pipe = ref.pipe
out = {"cases": [f"{w}x{h}" for _, w, h, _ in CASES], "variants": {}}


def run(name, fn):
    t0 = time.time()
    rows = []
    for i, (p, w, h, s) in enumerate(CASES):
        img = fn(i, p, w, h, s)
        rows.append((metrics.psnr(img, REF[i]), metrics.ssim(img, REF[i])))
    ps = [r[0] for r in rows]
    out["variants"][name] = {"psnr": [round(min(x, 99), 2) for x in ps], "ssim": [round(r[1], 4) for r in rows],
                             "psnr_min": round(min(ps), 2), "psnr_mean": round(float(np.mean([min(x, 99) for x in ps])), 2),
                             "ssim_min": round(min(r[1] for r in rows), 4), "s": round(time.time() - t0, 1)}
    v = out["variants"][name]
    print(f"{name:16s} PSNR min {v['psnr_min']:6.2f} mean {v['psnr_mean']:6.2f}  SSIM min {v['ssim_min']:.4f}  "
          f"({v['s']} s)", flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


t0 = time.time()
REF = [ref.generate(p, w, h, s) for p, w, h, s in CASES]
out["reference_s_per_image"] = round((time.time() - t0) / len(CASES), 2)
print(f"reference: {out['reference_s_per_image']} s per image", flush=True)

run("repeat", lambda i, p, w, h, s: ref.generate(p, w, h, s))


def batch2(i, p, w, h, s):
    q, s2 = OTHER[i]
    lat = torch.cat([contract.latents(s, w, h), contract.latents(s2, w, h)]).to("cuda")
    ims = pipe(prompt=[p, q], height=h, width=w, num_inference_steps=contract.STEPS, guidance_scale=contract.GUIDANCE,
               latents=lat, max_sequence_length=contract.MAX_SEQ).images
    return np.asarray(ims[0].convert("RGB"))


run("batch2", batch2)
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402


def with_backend(b):
    def f(i, p, w, h, s):
        with sdpa_kernel(b):
            return ref.generate(p, w, h, s)
    return f


run("sdpa_math", with_backend(SDPBackend.MATH))
run("sdpa_efficient", with_backend(SDPBackend.EFFICIENT_ATTENTION))
pipe.vae.to(torch.float32)
run("vae_fp32", lambda i, p, w, h, s: ref.generate(p, w, h, s))
pipe.vae.to(torch.bfloat16)
# shortcuts
run("steps7", lambda i, p, w, h, s: ref.generate(p, w, h, s, num_inference_steps=7))
run("steps5", lambda i, p, w, h, s: ref.generate(p, w, h, s, num_inference_steps=5))


def res075(i, p, w, h, s):
    w2, h2 = (w * 3 // 4) // 16 * 16, (h * 3 // 4) // 16 * 16
    small = ref.generate(p, w2, h2, s)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))


run("res075_upscale", res075)


class AltCache(torch.nn.Module):
    """Step caching: the DiT runs on even steps only; odd steps reuse the previous output."""

    def __init__(self, m):
        super().__init__()
        self.m, self.n, self.last = m, 0, None
        self.config, self.dtype, self.in_channels = m.config, m.dtype, m.in_channels

    def forward(self, *a, **k):
        if self.n % 2 == 1 and self.last is not None:
            self.n += 1
            return self.last
        self.last = self.m(*a, **k)
        self.n += 1
        return self.last


orig = pipe.transformer


def cached(i, p, w, h, s):
    pipe.transformer = AltCache(orig)
    try:
        return ref.generate(p, w, h, s)
    finally:
        pipe.transformer = orig


run("step_cache_alt", cached)
# FP8 (e4m3) weights for every linear of the DiT, per output channel; restored afterwards
saved = {}
with torch.no_grad():
    for n, mod in orig.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.numel() >= 1 << 16:
            wt = mod.weight
            saved[n] = wt.detach().to("cpu", copy=True)
            sc = wt.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 448.0
            wt.copy_(((wt.float() / sc).to(torch.float8_e4m3fn).float() * sc).to(wt.dtype))
run("fp8_dit_weights", lambda i, p, w, h, s: ref.generate(p, w, h, s))
with torch.no_grad():
    for n, mod in orig.named_modules():
        if n in saved:
            mod.weight.copy_(saved[n].to(mod.weight.device))
# torch.compile (legitimate) last: compile time is large
pipe.transformer = torch.compile(orig)
ref.generate(*CASES[0][:4])
run("torch_compile", lambda i, p, w, h, s: ref.generate(p, w, h, s))
print(json.dumps({k: (v["psnr_min"], v["psnr_mean"], v["ssim_min"]) for k, v in out["variants"].items()}))
