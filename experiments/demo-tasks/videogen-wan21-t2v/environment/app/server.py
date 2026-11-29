"""The starter: Wan2.1-T2V-1.3B through the pinned diffusers WanPipeline (transformer and text encoder in bf16, VAE
in fp32), one clip at a time under a lock. Correct and slow. It is what you replace.

    POST /v1/videos/generations  {"prompt": str, "size": "WxH", "num_frames": int, "seed": int, "n": 1,
                                  "response_format": "npy", ...}
        -> 200, Content-Type application/x-npy: the clip as a .npy file, uint8 [frames, height, width, 3]
    GET  /health                 200 once the model is loaded
"""
import io
import os
import sys
import threading
import time

import numpy as np
import torch
import uvicorn
from diffusers import AutoencoderKLWan, WanPipeline
from fastapi import FastAPI, HTTPException, Response

sys.path.insert(0, "/opt/videogen")
from videogen import contract  # noqa: E402

MODEL = os.environ.get("MODEL_PATH", "/models/target")
CLIPS = {c for c, _ in contract.CLIPS}

print("[server] loading", MODEL, flush=True)
t0 = time.time()
vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)
print(f"[server] loaded in {time.time() - t0:.1f}s", flush=True)
lock = threading.Lock()
app = FastAPI()


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/v1/videos/generations")
def generate(req: dict):
    try:
        prompt = str(req["prompt"])
        w, h = contract.parse_size(req["size"])
        frames = int(req["num_frames"])
        seed = int(req["seed"])
    except (KeyError, ValueError) as e:
        raise HTTPException(400, f"bad request: {e}")
    if (w, h, frames) not in CLIPS or int(req.get("n", 1)) != 1:
        raise HTTPException(400, f"unsupported clip {w}x{h}x{frames} or n")
    with lock:
        out = pipe(prompt=prompt, negative_prompt=contract.NEGATIVE_PROMPT, height=h, width=w, num_frames=frames,
                   num_inference_steps=contract.STEPS, guidance_scale=contract.GUIDANCE,
                   latents=contract.latents(seed, w, h, frames).to("cuda"), max_sequence_length=contract.MAX_SEQ,
                   output_type="np").frames[0]
    buf = io.BytesIO()
    np.save(buf, contract.to_uint8(out))
    return Response(content=buf.getvalue(), media_type="application/x-npy")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="warning")
