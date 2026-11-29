"""The frozen contract of the image-generation task: the model, the request, the noise, the workload's mix, the
latency bars, the prices and the correctness tolerance. Every number here was set before any agent run."""
from __future__ import annotations

import torch

MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
MODEL_REV = "f332072aa78be7aecdf3ee76d5c247082da564a6"
STEPS = 9                 # the model card's setting: 9 scheduler steps = 8 DiT forwards
GUIDANCE = 0.0            # Turbo runs without classifier-free guidance
MAX_SEQ = 512             # the pipeline's prompt length limit (its own truncation)
LATENT_CHANNELS = 16

# (width, height): share of the requests
SIZES = [((1024, 1024), 0.40), ((1280, 720), 0.10), ((720, 1280), 0.10), ((1152, 896), 0.10), ((896, 1152), 0.10),
         ((768, 768), 0.20)]

# p90 end-to-end latency bars (seconds), per size: SGLang Diffusion (v0.5.19, defaults) on this L40 at its reference
# operating point, 2 lanes (600 s, 121 requests), 2026-11-26
BARS_S = {(1024, 1024): 10.85, (1280, 720): 10.46, (720, 1280): 10.37, (1152, 896): 10.95, (896, 1152): 10.90,
          (768, 768): 8.67}

PRICE_PER_MP = 0.005       # $ per output megapixel of an image that meets its bar
GPU_PRICE_PER_HOUR = 0.82  # 1x L40, as the serving task

# The roofline: the arithmetic of one request at the L40's dense bf16 peak (181 TFLOPS) -- 8 DiT forwards (linear
# layers and attention over the image and caption tokens), the text encoder and the VAE decode -- counted from the
# modules' shapes (tools/calib_roofline.py) with the public pool's mean caption, 52.7 tokens padded to 32. No server
# can produce an image faster; the measurement reports the share of the window your images' roofline time fills.
PEAK_TFLOPS = 181.0
ROOFLINE_TFLOP = {(1024, 1024): 463.4, (1280, 720): 400.8, (720, 1280): 400.8, (1152, 896): 455.2,
                  (896, 1152): 455.2, (768, 768): 246.6}


def roofline_s(width: int, height: int) -> float:
    return ROOFLINE_TFLOP[(width, height)] / PEAK_TFLOPS


def ceiling_dollars_per_dollar() -> float:
    """dollars_per_dollar of a server that computes at the roofline for the whole window, every image on time."""
    mp = sum(p * w * h / 1e6 for (w, h), p in SIZES)
    s = sum(p * roofline_s(w, h) for (w, h), p in SIZES)
    return mp * PRICE_PER_MP / s * 3600 / GPU_PRICE_PER_HOUR
VERDICT_WINDOW_S = 1200
MIN_WINDOW_S, MAX_WINDOW_S = 300, 1200
# Development runs (full-test) mix requests from a fixed public pool with precomputed references
# (/opt/imagegen/devchecks, tools/make_devchecks.py) into the window, this share of the requests until each pool
# request has been sent once, and check those, so no reference pipeline is loaded. The verdict does not: it checks
# random window images on private prompts against fresh renders.
DEV_POOL_SHARE = 1 / 3
READY_TIMEOUT_S = 900
REQUEST_TIMEOUT_S = 300

# correctness: each checked image is compared with the frozen pipeline's output for the same request (PSNR, RGB).
# This 8-step model is chaotic under any bf16-level change (batching, another attention kernel): a legitimate
# re-implementation lands near 24 dB on average, not near infinity. So the test is paired: the grader also renders
# every checked request with a legitimate variant of the pipeline (the math SDPA backend), and the candidate's mean
# PSNR must be within PAIRED_MARGIN_DB of that variant's mean PSNR, on the same requests.
PAIRED_MARGIN_DB = 2.0     # mean PSNR(yours, reference) >= mean PSNR(variant, reference) - this
PSNR_FLOOR_DB = 10.0       # every checked image


def latents(seed: int, width: int, height: int) -> torch.Tensor:
    """The request's initial noise, fixed by its seed whatever computes the image: fp32, on the CPU, [1, 16, H/8, W/8]."""
    g = torch.Generator("cpu").manual_seed(int(seed))
    return torch.randn((1, LATENT_CHANNELS, height // 8, width // 8), generator=g, dtype=torch.float32)


def parse_size(size: str) -> tuple[int, int]:
    w, h = (int(v) for v in str(size).lower().split("x"))
    return w, h
