#!/usr/bin/env python3
"""Baseline server for Ming-3.0-tts-0.5B: Ming's reference pipeline behind an HTTP API. The grader's speedup
is measured against it.

It implements the full contract (see the task instruction):
  GET  /health            200 once the model is loaded
  POST /v1/audio/speech   {"input": text, "voice": "US_Emma" | "UK_George", "response_format": "wav"}
                          -> 44.1 kHz mono 16-bit WAV

How it works: one request at a time (a lock around the GPU), each through `MingTTS.synthesize` exactly as
Ming's README shows for built-in voices: task "IP", the voice as the `ip` control, a zero speaker
embedding, the default sampler (10 flow-matching steps, CFG 2.0, sigma 0.25, temperature 0), the text split
at clause boundaries into fragments of ~24, trailing silence trimmed. Ming's reference code decodes one
utterance at batch size 1 with a Python loop per 80 ms of audio; nothing here batches or compiles.
"""
import asyncio, io, os, sys, threading, time

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

MING_CODE = os.environ.get("MING_CODE", "/opt/ming-tts")
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Ming-3.0-tts-0.5B")
PORT = int(os.environ.get("PORT", "8000"))
VOICES = ("US_Emma", "UK_George")

sys.path.insert(0, MING_CODE)
os.chdir(MING_CODE)          # Ming's frontend loads some resources relative to its checkout
from ming_tts import MingTTS  # noqa: E402

tts = MingTTS(MODEL_PATH, device="cuda:0", text_normalization=False)
SR = tts.sample_rate
lock = threading.Lock()


def synthesize(text, voice):
    with lock:
        wav = tts.synthesize(task="IP", text=text, controls={"ip": voice}, use_zero_spk_emb=True)
    buf = io.BytesIO()
    sf.write(buf, wav.squeeze(0).numpy(), SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


t0 = time.time()
for v in VOICES:             # warm up (first CUDA/cuBLAS calls) before /health
    synthesize("Hello there, this is a short warm up sentence.", v)
print(f"[server] loaded {MODEL_PATH}; sample rate {SR}; warmed up in {time.time() - t0:.1f} s", flush=True)

app = FastAPI()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/audio/speech")
async def speech(request: Request):
    body = await request.json()
    text, voice = body.get("input"), body.get("voice")
    if not isinstance(text, str) or not text.strip():
        return JSONResponse({"error": "input must be a non-empty string"}, status_code=400)
    if voice not in VOICES:
        return JSONResponse({"error": f"voice must be one of {VOICES}"}, status_code=400)
    if body.get("response_format", "wav") != "wav":
        return JSONResponse({"error": "only response_format=wav is supported"}, status_code=400)
    data = await asyncio.get_running_loop().run_in_executor(None, synthesize, text, voice)
    return Response(content=data, media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning", timeout_keep_alive=3600)
