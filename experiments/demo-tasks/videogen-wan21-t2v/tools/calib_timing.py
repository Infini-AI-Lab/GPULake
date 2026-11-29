"""Calibration (not shipped): how long the pinned WanPipeline takes per request on an L40, where the time goes, and
whether it is deterministic. Run in the calibration image (zhuominc/videogen-base:dev) on a GPU:

    python3 calib_timing.py OUT.json

For 832x480 at 17 and 33 frames (50 steps, guidance 5.0, the model card's negative prompt): the end-to-end time of
two runs with the same latents (and whether their frames are identical), the split into text encoding, denoising
and VAE decode, the peak memory, and the PSNR of the math-SDPA variant against the reference.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline

M = os.environ.get("MODEL_PATH", "/models/target")
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
       "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
       "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
       "background, three legs, many people in the background, walking backwards")
PROMPT = "A cat walks on the grass, realistic style, a sunny afternoon, the camera follows it slowly."

vae = AutoencoderKLWan.from_pretrained(M, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(M, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)


def latents(seed, w, h, f):
    g = torch.Generator("cpu").manual_seed(seed)
    return torch.randn((1, 16, (f - 1) // 4 + 1, h // 8, w // 8), generator=g, dtype=torch.float32)


def run(w, h, f, seed, **kw):
    torch.cuda.synchronize()
    t0 = time.time()
    v = pipe(prompt=PROMPT, negative_prompt=NEG, height=h, width=w, num_frames=f, num_inference_steps=50,
             guidance_scale=5.0, latents=latents(seed, w, h, f).to("cuda"), max_sequence_length=512,
             output_type="np", **kw).frames[0]
    torch.cuda.synchronize()
    return (np.clip(v * 255.0, 0, 255).round().astype(np.uint8)), time.time() - t0


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


out = {}
for f in (17, 33):
    w, h = 832, 480
    run(w, h, f, 1)                                     # warm-up (cuDNN/cuBLAS heuristics, allocator)
    torch.cuda.reset_peak_memory_stats()
    a, ta = run(w, h, f, 7)
    b, tb = run(w, h, f, 7)
    # the split: text encoding, one denoising step, VAE decode
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        pe, ne = pipe.encode_prompt(PROMPT, NEG, do_classifier_free_guidance=True, max_sequence_length=512,
                                    device="cuda")
    torch.cuda.synchronize(); t_text = time.time() - t0
    lat = latents(7, w, h, f).to("cuda", torch.bfloat16)
    t = torch.tensor([999.0], device="cuda")
    with torch.no_grad():
        for _ in range(2):
            torch.cuda.synchronize(); t0 = time.time()
            pipe.transformer(hidden_states=lat, timestep=t, encoder_hidden_states=pe, return_dict=False)
            pipe.transformer(hidden_states=lat, timestep=t, encoder_hidden_states=ne, return_dict=False)
            torch.cuda.synchronize(); t_step = time.time() - t0
        z = lat.float() / pipe.vae.config.scaling_factor if hasattr(pipe.vae.config, "scaling_factor") else lat.float()
        torch.cuda.synchronize(); t0 = time.time()
        pipe.vae.decode(lat.float(), return_dict=False)
        torch.cuda.synchronize(); t_vae = time.time() - t0
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        v, tv = run(w, h, f, 7)
    out[f"{w}x{h}x{f}"] = {"e2e_s": [round(ta, 2), round(tb, 2)], "identical": bool(np.array_equal(a, b)),
                           "text_s": round(t_text, 3), "step_s (2 forwards)": round(t_step, 3),
                           "vae_decode_s": round(t_vae, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                           "variant_math_sdpa_psnr_db": round(psnr(v, a), 2), "variant_s": round(tv, 1),
                           "frames": list(a.shape)}
    print(json.dumps({f"{w}x{h}x{f}": out[f"{w}x{h}x{f}"]}), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
