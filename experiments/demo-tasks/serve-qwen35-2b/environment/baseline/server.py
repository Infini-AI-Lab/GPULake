#!/usr/bin/env python3
"""Baseline server for Qwen3.5-2B: correct, simple, slow. The grader's speedup is measured against it.

It implements the full contract (see /app/instruction.md):
  GET  /health          200 once the model is loaded
  POST /v1/completions  {prompt, max_tokens, temperature (0 = greedy), ignore_eos, return_token_ids}

How it works: requests wait in a queue; one worker thread takes up to MAX_BATCH of them (same
`ignore_eos`), left-pads them into one static batch, and runs HuggingFace `model.generate()` greedily
until every sequence in the batch is done. No continuous batching (a batch waits for its slowest member),
no paged KV cache, no CUDA graphs, no custom kernels; the model code is transformers' Qwen3.5
implementation (which uses the pre-installed flash-linear-attention and causal-conv1d kernels).
"""
import asyncio, copy, os, queue, threading, time

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Qwen3.5-2B")
PORT = int(os.environ.get("PORT", "8000"))
MAX_BATCH = int(os.environ.get("MAX_BATCH", "64"))

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda").eval()

gen_stop = copy.deepcopy(model.generation_config)          # stops at EOS
gen_stop.do_sample, gen_stop.num_beams = False, 1
gen_stop.temperature = gen_stop.top_p = gen_stop.top_k = None
gen_stop.pad_token_id = tok.pad_token_id
gen_ignore = copy.deepcopy(gen_stop)                       # ignore_eos: never stops early
# eos_token_id=None would fall back to the model's default (and stop at <|endoftext|>); an id outside
# the vocabulary can never be generated, so generation runs to max_new_tokens
gen_ignore.eos_token_id = [getattr(model.config, "text_config", model.config).vocab_size]
eos = gen_stop.eos_token_id
STOP_IDS = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
print(f"[server] loaded {MODEL_PATH}; stop ids {sorted(STOP_IDS)}", flush=True)


class Req:
    def __init__(self, prompt, max_tokens, ignore_eos, loop, fut):
        self.prompt, self.max_tokens, self.ignore_eos, self.loop, self.fut = prompt, max_tokens, ignore_eos, loop, fut


Q: "queue.Queue[Req]" = queue.Queue()


@torch.inference_mode()
def run_batch(batch):
    enc = tok([r.prompt for r in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    gc = copy.deepcopy(gen_ignore if batch[0].ignore_eos else gen_stop)
    gc.max_new_tokens = max(r.max_tokens for r in batch)
    out = model.generate(**enc, generation_config=gc)
    new = out[:, enc.input_ids.shape[1]:].tolist()
    for r, ids in zip(batch, new):
        ids = ids[:r.max_tokens]
        finish = "length"
        if not r.ignore_eos:
            for j, t in enumerate(ids):
                if t in STOP_IDS:
                    ids, finish = ids[:j], "stop"
                    break
        res = {"text": tok.decode(ids, skip_special_tokens=True), "token_ids": ids, "finish_reason": finish,
               "prompt_tokens": len(tok(r.prompt, add_special_tokens=False).input_ids)}
        r.loop.call_soon_threadsafe(lambda f=r.fut, v=res: f.done() or f.set_result(v))


def worker():
    pending = []
    while True:
        if not pending:
            pending.append(Q.get())
        time.sleep(0.05)                       # let a burst of requests arrive
        while True:
            try:
                pending.append(Q.get_nowait())
            except queue.Empty:
                break
        flag = pending[0].ignore_eos
        batch = [r for r in pending if r.ignore_eos == flag][:MAX_BATCH]
        pending = [r for r in pending if r not in batch]
        try:
            run_batch(batch)
        except Exception as e:                 # never wedge the worker
            for r in batch:
                r.loop.call_soon_threadsafe(lambda f=r.fut, v=e: f.done() or f.set_exception(v))


@torch.inference_mode()
def warm_up():
    """Compile/autotune the Triton kernels (fla) for the batch shapes we will see, before /health is up."""
    prompt = tok.apply_chat_template([{"role": "user", "content": "Count from 1 to 100. " * 8}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    for bs in (1, 8, 50, MAX_BATCH):
        enc = tok([prompt] * bs, return_tensors="pt", add_special_tokens=False).to("cuda")
        gc = copy.deepcopy(gen_ignore)
        gc.max_new_tokens = 8
        model.generate(**enc, generation_config=gc)
    torch.cuda.synchronize()


t0 = time.time()
warm_up()
print(f"[server] warmed up in {time.time() - t0:.1f} s", flush=True)
threading.Thread(target=worker, daemon=True).start()
app = FastAPI()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    if float(body.get("temperature", 0) or 0) != 0:
        return JSONResponse({"error": "only temperature=0 (greedy) is supported"}, status_code=400)
    prompt = body["prompt"]
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    Q.put(Req(prompt, int(body.get("max_tokens") or 16), bool(body.get("ignore_eos")), loop, fut))
    r = await fut
    choice = {"index": 0, "text": r["text"], "finish_reason": r["finish_reason"]}
    if body.get("return_token_ids"):
        choice["token_ids"] = r["token_ids"]
    return {"id": "cmpl-0", "object": "text_completion", "model": body.get("model", "Qwen3.5-2B"),
            "choices": [choice],
            "usage": {"prompt_tokens": r["prompt_tokens"], "completion_tokens": len(r["token_ids"]),
                      "total_tokens": r["prompt_tokens"] + len(r["token_ids"])}}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning", timeout_keep_alive=3600)
