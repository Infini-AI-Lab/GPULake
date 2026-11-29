"""The starter: Z-Image-Turbo through the pinned diffusers ZImagePipeline, one image at a time under a lock.
Correct and slow. It is what you replace.

    POST /v1/images/generations  {"prompt": str, "size": "WxH", "seed": int, "n": 1, "response_format": "b64_json"}
        -> {"created": int, "data": [{"b64_json": <PNG, base64>}]}
    GET  /health                 200 once the model is loaded
"""
import base64
import io
import os
import sys
import threading
import time

import torch
import uvicorn
from diffusers import ZImagePipeline
from fastapi import FastAPI, HTTPException

sys.path.insert(0, "/opt/imagegen")
from imagegen import contract  # noqa: E402

MODEL = os.environ.get("MODEL_PATH", "/models/target")
SIZES = {s for s, _ in contract.SIZES}

print("[server] loading", MODEL, flush=True)
t0 = time.time()
pipe = ZImagePipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
pipe.set_progress_bar_config(disable=True)
print(f"[server] loaded in {time.time() - t0:.1f}s", flush=True)
lock = threading.Lock()
app = FastAPI()


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/v1/images/generations")
def generate(req: dict):
    try:
        prompt = str(req["prompt"])
        w, h = contract.parse_size(req.get("size", "1024x1024"))
        seed = int(req["seed"])
    except (KeyError, ValueError) as e:
        raise HTTPException(400, f"bad request: {e}")
    if (w, h) not in SIZES or int(req.get("n", 1)) != 1:
        raise HTTPException(400, f"unsupported size {w}x{h} or n")
    with lock:
        image = pipe(prompt=prompt, height=h, width=w, num_inference_steps=contract.STEPS,
                     guidance_scale=contract.GUIDANCE, latents=contract.latents(seed, w, h).to("cuda"),
                     max_sequence_length=contract.MAX_SEQ).images[0]
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)
    return {"created": int(time.time()), "data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="warning")
