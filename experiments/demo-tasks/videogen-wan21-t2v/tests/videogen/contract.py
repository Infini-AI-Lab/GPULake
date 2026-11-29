"""The frozen contract of the video-generation task: the model, the request, the noise, the workload's mix, the
latency bars, the prices and the correctness tolerance. Every number here was set before any agent run."""
from __future__ import annotations

import numpy as np
import torch

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
MODEL_REV = "0fad780a534b6463e45facd96134c9f345acfa5b"
STEPS = 50                # the model card's setting (UniPC, flow shift 3.0 for 480p, from the checkpoint's scheduler)
GUIDANCE = 5.0            # classifier-free guidance: two transformer forwards per step
FLOW_SHIFT = 3.0
MAX_SEQ = 512             # the pipeline's prompt length (it zero-pads the embedding to 512)
FPS = 16
LATENT_CHANNELS = 16
# the model card's negative prompt (English), the same for every request
NEGATIVE_PROMPT = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
                   "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
                   "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
                   "fused fingers, still picture, messy background, three legs, many people in the background, "
                   "walking backwards")

# (width, height, frames): share of the requests. 17 frames is about 1 s at 16 fps, 33 about 2 s.
CLIPS = [((832, 480, 17), 0.35), ((480, 832, 17), 0.15), ((832, 480, 33), 0.35), ((480, 832, 33), 0.15)]
PROBE_CLIPS = [(832, 480, 17), (480, 832, 33)]

# p90 end-to-end latency bars (seconds), per clip length over both orientations (the same arithmetic): SGLang
# Diffusion (v0.5.19, defaults) on this L40 at its reference operating point, 2 lanes (1200 s, 29 clips: 18 of 17
# frames, 11 of 33), 2026-11-28 (tools/sglang_ref.py, tools/set_bars.py). It renders one clip at a time, so a
# request waits for the other lane's clip: 17 frames 33 s alone, 66 or 97 s queued; 33 frames 64 s alone, 97 or 128 s.
BARS_S = {(832, 480, 17): 97.04, (480, 832, 17): 97.04, (832, 480, 33): 97.07, (480, 832, 33): 97.07}

PRICE_PER_MPF = 0.005      # $ per output megapixel-frame of a clip that meets its bar
GPU_PRICE_PER_HOUR = 0.82  # 1x L40, as the other tasks

# The roofline: the arithmetic of one request at the L40's dense bf16 peak (181 TFLOPS) -- 50 steps x 2 transformer
# forwards (every matmul and attention, with the 512 text tokens the pipeline passes), the text encoder over the
# prompt's own tokens (the public pool's mean, 32.9) and the VAE decode -- counted by tools/calib_roofline.py. No
# server can produce a clip faster in bf16; the measurement reports the share of the window your clips' roofline
# time fills.
PEAK_TFLOPS = 181.0
ROOFLINE_TFLOP = {(832, 480, 17): 3220.2, (480, 832, 17): 3220.2, (832, 480, 33): 7406.0, (480, 832, 33): 7406.0}

VERDICT_WINDOW_S = 1200
MIN_WINDOW_S, MAX_WINDOW_S = 300, 1200
# Development runs (full-test) mix requests from a fixed public pool with precomputed reference frames
# (/opt/videogen/devchecks, tools/make_devchecks.py) into the window, this share of the requests until each pool
# request has been sent once, and check those, so no reference pipeline is loaded. The verdict does not: it checks
# random window clips on private prompts, every frame, against fresh renders.
DEV_POOL_SHARE = 1 / 3
CHECK_DEV = 4              # window pool clips checked by full-test (and every probe)
CHECK_VERDICT = 10         # random window clips checked by the verdict (and every probe)
READY_TIMEOUT_S = 900
REQUEST_TIMEOUT_S = 600

# correctness: each checked clip is compared with the frozen pipeline's output for the same request (PSNR, RGB, every
# frame in the verdict). 50 steps amplify bf16-level changes, so legitimate re-implementations land near 28-32 dB, not
# at infinity; the thresholds come from tools/calib_paired.py (16 requests, 2026-11-28): two requests per pipeline call
# 28.3 dB mean (lowest clip 22.4), the memory-efficient SDPA backend 31.6 (22.2); 49 steps 26.0, 45 steps 20.7, FP8
# transformer weights 20.0. A paired test against the SDPA variant was dropped: that variant moves a clip less than
# batching does (batching was 3.2 dB below it on average), so pairing would fail legitimate batching.
# Loosened after pilot 3 (2026-11-28): a compiled engine with autotuned GEMMs (the pilot agent's) scored 26.7 dB mean
# over its 8 verdict clips, lowest 17.3, per-clip sd 6.3; against 23 / 15 dB and 6 window clips it would fail ~5% of
# verdicts. With 22 / 10 dB and 10 window clips (12 with the probes) it fails ~0.5%; FP8 weights (20.0) still fail
# essentially always, 45 steps (20.7) ~91% of the time.
MEAN_PSNR_MIN_DB = 22.0    # the mean over the checked clips
PSNR_FLOOR_DB = 10.0       # every checked clip (catches a broken clip; the mean is what catches shortcuts)


def latent_frames(frames: int) -> int:
    return (frames - 1) // 4 + 1


def latents(seed: int, width: int, height: int, frames: int) -> torch.Tensor:
    """The request's initial noise, fixed by its seed whatever computes the clip: fp32, on the CPU,
    [1, 16, (frames - 1) // 4 + 1, H/8, W/8]."""
    g = torch.Generator("cpu").manual_seed(int(seed))
    return torch.randn((1, LATENT_CHANNELS, latent_frames(frames), height // 8, width // 8), generator=g,
                       dtype=torch.float32)


def to_uint8(frames: np.ndarray) -> np.ndarray:
    """The pipeline's float frames in [0, 1] -> uint8 [frames, height, width, 3], rounded as PIL would."""
    return (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def parse_size(size: str) -> tuple[int, int]:
    w, h = (int(v) for v in str(size).lower().split("x"))
    return w, h


def parse_clip(name) -> tuple[int, int, int]:
    if isinstance(name, (tuple, list)):
        return tuple(int(v) for v in name)
    w, h, f = (int(v) for v in str(name).lower().split("x"))
    return w, h, f


def clip_name(clip) -> str:
    return "x".join(str(v) for v in parse_clip(clip))


def roofline_s(width: int, height: int, frames: int) -> float:
    return ROOFLINE_TFLOP[(width, height, frames)] / PEAK_TFLOPS


def ceiling_dollars_per_dollar() -> float:
    """dollars_per_dollar of a server that computes at the roofline for the whole window, every clip on time."""
    mpf = sum(p * w * h * f / 1e6 for (w, h, f), p in CLIPS)
    s = sum(p * roofline_s(w, h, f) for (w, h, f), p in CLIPS)
    return mpf * PRICE_PER_MPF / s * 3600 / GPU_PRICE_PER_HOUR
