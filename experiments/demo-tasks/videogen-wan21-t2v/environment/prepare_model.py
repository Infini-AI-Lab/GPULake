#!/usr/bin/env python3
"""Build step: the pinned Wan2.1-T2V-1.3B (diffusers format) at /models/target, with the transformer and the text
encoder stored in bf16 and the VAE in fp32: exactly the weights `WanPipeline.from_pretrained(..., vae=<fp32 VAE>,
torch_dtype=torch.bfloat16)` holds when it loads the fp32 checkpoint (the cast to bf16 rounds to nearest even either
way), at half the size (14 GB instead of 29).

    prepare_model.py OUT_DIR
"""
import json
import os
import shutil
import sys

import torch
from huggingface_hub import snapshot_download

REPO, REV = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b"
out = sys.argv[1]
src = snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                                                             "tokenizer/*", "*.md"])
os.makedirs(out, exist_ok=True)
for name in ("model_index.json", "README.md"):
    if os.path.exists(os.path.join(src, name)):
        shutil.copy(os.path.join(src, name), out)
for sub in ("vae", "tokenizer", "scheduler"):
    shutil.copytree(os.path.join(src, sub), os.path.join(out, sub), dirs_exist_ok=True)
from diffusers import WanTransformer3DModel  # noqa: E402
from transformers import UMT5EncoderModel  # noqa: E402
m = WanTransformer3DModel.from_pretrained(src, subfolder="transformer", torch_dtype=torch.bfloat16)
m.save_pretrained(os.path.join(out, "transformer"), safe_serialization=True)
del m
m = UMT5EncoderModel.from_pretrained(os.path.join(src, "text_encoder"), torch_dtype=torch.bfloat16)
m.save_pretrained(os.path.join(out, "text_encoder"), safe_serialization=True)
del m
json.dump({"source": f"{REPO}@{REV}", "transformer": "bf16", "text_encoder": "bf16", "vae": "fp32 (as shipped)"},
          open(os.path.join(out, "PREPARED.json"), "w"), indent=1)
print("prepared", out, {d: sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(os.path.join(out, d))
                               for f in fs) >> 20 for d in ("transformer", "text_encoder", "vae")}, "MiB")
