"""The reference: what the pinned pipeline computes for a request (the function every clip is checked against)."""
from __future__ import annotations

import os

import numpy as np
import torch

from . import contract


class Reference:
    def __init__(self, model_path: str | None = None, device="cuda"):
        from diffusers import AutoencoderKLWan, WanPipeline
        path = model_path or os.environ.get("MODEL_PATH", "/models/target")
        vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanPipeline.from_pretrained(path, vae=vae, torch_dtype=torch.bfloat16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device

    @torch.no_grad()
    def generate(self, prompt: str, width: int, height: int, frames: int, seed: int) -> np.ndarray:
        """The clip's frames, uint8 [frames, height, width, 3]."""
        out = self.pipe(prompt=prompt, negative_prompt=contract.NEGATIVE_PROMPT, height=height, width=width,
                        num_frames=frames, num_inference_steps=contract.STEPS, guidance_scale=contract.GUIDANCE,
                        latents=contract.latents(seed, width, height, frames).to(self.device),
                        max_sequence_length=contract.MAX_SEQ, output_type="np").frames[0]
        return contract.to_uint8(out)

    def generate_variant(self, prompt: str, width: int, height: int, frames: int, seed: int) -> np.ndarray:
        """A legitimate re-implementation of the same function: the pipeline with the memory-efficient SDPA backend
        instead of the flash one (as fast; the math backend is 4x slower on these sequence lengths)."""
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return self.generate(prompt, width, height, frames, seed)
