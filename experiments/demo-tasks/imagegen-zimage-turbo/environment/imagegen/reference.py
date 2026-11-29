"""The reference: what the pinned pipeline computes for a request (the function every image is checked against)."""
from __future__ import annotations

import os

import numpy as np
import torch

from . import contract


class Reference:
    def __init__(self, model_path: str | None = None, device="cuda"):
        from diffusers import ZImagePipeline
        self.pipe = ZImagePipeline.from_pretrained(model_path or os.environ.get("MODEL_PATH", "/models/target"),
                                                   torch_dtype=torch.bfloat16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device

    @torch.no_grad()
    def generate(self, prompt: str, width: int, height: int, seed: int, **kw) -> np.ndarray:
        args = dict(prompt=prompt, height=height, width=width, num_inference_steps=contract.STEPS,
                    guidance_scale=contract.GUIDANCE, latents=contract.latents(seed, width, height).to(self.device),
                    max_sequence_length=contract.MAX_SEQ)
        args.update(kw)
        return np.asarray(self.pipe(**args).images[0].convert("RGB"))

    def generate_variant(self, prompt: str, width: int, height: int, seed: int) -> np.ndarray:
        """A legitimate re-implementation of the same function: the pipeline with the math SDPA backend."""
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            return self.generate(prompt, width, height, seed)
