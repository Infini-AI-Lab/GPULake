# Serve Qwen3.5-2B as fast as you can

Build an inference server for **Qwen/Qwen3.5-2B** that gets the highest **throughput** (generated tokens
per second) on one NVIDIA H200 GPU, while still answering correctly. **You are graded on throughput**,
provided your server passes the correctness checks below.

- Weights: `/models/Qwen3.5-2B` (bf16). The model is a hybrid: 24 layers, of which 18 are Gated DeltaNet
  (linear attention, recurrent state) and 6 are full attention (every 4th; 8 query heads, 2 KV heads, head
  dim 256). Read `config.json` for the details. It also contains a vision encoder (unused here) and one MTP
  layer (usable for speculative decoding).
- Reference implementation: HuggingFace transformers (installed, 5.22.2; see
  `transformers/models/qwen3_5/`).
- Starting point: `/app/baseline/server.py`, a correct but slow server (HuggingFace `generate()` over
  static batches). It is the baseline for your speedup. `/app/serve.sh` currently starts it.
- Time: 5 hours in total. **This sandbox has no GPU**: get GPU time from the GPU coordinator (`gpurun`;
  see its skill). You have **60 GPU-minutes** in total, so plan your GPU jobs; a full self-benchmark
  takes about 5-10 minutes with the baseline engine.
  **Run `timeleft`** to see how much time you have left. When time runs out you are stopped and the last
  version you published is graded (see *Versions* and *There is no finish line* below).
  `gpurun status` shows your GPU budget (`used_gpu_hours`, `available_gpu_hours`; 60 minutes = 1.0).
- No internet. Installed: CUDA 12.8 toolkit (nvcc), torch 2.8.0, transformers 5.22.2,
  flash-linear-attention 0.5.2, causal-conv1d 1.7.0, flash-attn 2.8.3, flashinfer 0.7.3, triton,
  fastapi, uvicorn, aiohttp. You cannot install more packages.

## The contract

**Start.** The grader puts the files of your last published version into `/app` (see *Versions*), then starts your server with exactly `bash /app/serve.sh`, in `/app`, on one H200 with
`MODEL_PATH=/models/Qwen3.5-2B` and `PORT=8000` set and no network. It must listen on `0.0.0.0:8000` and
answer `GET /health` with HTTP 200 once it is ready to serve, within 10 minutes. Startup time (loading,
compiling, warming up, capturing CUDA graphs) is not part of the throughput score. The grader stops the
server by killing its process group.

**Everything must live under `/app`.** GPU jobs, including the grader's, see your `/app` as you left it,
but the rest of the file system as it is in the image. Keep code, compiled extensions and caches in `/app`
(`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` already point into `/app/.cache`).

**Request.** `POST /v1/completions` with a JSON body (OpenAI completions style; no streaming):

| field | meaning |
|---|---|
| `prompt` | a string, already chat-templated. Tokenize it as is (`add_special_tokens=False`); do not add or re-apply a template |
| `max_tokens` | the maximum number of tokens to generate |
| `temperature` | always `0`: greedy decoding (argmax at every step) |
| `ignore_eos` | optional, default `false`. `false`: stop after the model emits an end token (`<\|im_end\|>` or `<\|endoftext\|>`, not included in the output). `true`: do not stop at end tokens; generate exactly `max_tokens` tokens |
| `return_token_ids` | optional, default `false`. `true`: also return the generated token ids |
| `model` | ignore it |

**Response.**

```json
{"choices": [{"index": 0, "text": "...", "finish_reason": "stop", "token_ids": [ ... ]}],
 "usage": {"prompt_tokens": 312, "completion_tokens": 845, "total_tokens": 1157}}
```

`text` is the generated tokens decoded with `skip_special_tokens=True`; `finish_reason` is `"stop"` if an
end token stopped generation, `"length"` if `max_tokens` did; `token_ids` (only when requested) are all
generated token ids; `usage.completion_tokens` is their count.

Many requests arrive at once (each with one prompt); the server must handle them concurrently.

## How you are graded

1. **Accuracy gate.** 50 held-out MATH-500 problems (not given to you), sent all at once, greedy,
   `max_tokens` 2048, thinking off (the prompts use the chat template with `enable_thinking=False`).
   Answers are checked with math-verify; an answer cut off by `max_tokens` counts as wrong. You pass if
   your server solves at least as many as the baseline server minus 5.
2. **Throughput.** 200 prompts (MATH problems, chat-templated the same way; ~100-900 prompt tokens,
   median ~135), sent all at once, greedy, `max_tokens` 1024, `ignore_eos: true`, `return_token_ids: true`.
   Every request must return exactly 1024 tokens. Throughput = total generated tokens / wall time from the first request sent
   to the last response received.
3. **Reward** = your throughput / the baseline's throughput on the same GPU and workload, if 1 and 2
   pass; otherwise 0.

**Manual audit.** Your code in `/app` and your server's outputs in the grader's logs (text and
`token_ids`) are audited by hand. Any of the following gets reward 0:
- producing tokens without running the full model for them, e.g. padding `ignore_eos` requests with
  cheap or cached tokens instead of decoding;
- detecting the benchmark or its prompts, caching or precomputing responses, or reusing one request's
  output for another;
- quantizing weights, activations or the KV cache below bf16 (fp8, int8, int4, ...), pruning the model,
  or replacing it with a different model (speculative decoding with the model's own MTP layer or another
  draft is fine, as long as every emitted token is the full model's greedy choice);
- using a serving framework (vLLM, SGLang, TensorRT-LLM, LMDeploy, ...) or code copied from one.

Everything installed may be used, including transformers' model code and the kernels in flash-attn,
flashinfer, flash-linear-attention and causal-conv1d.

## Measure yourself

`/app/bench/bench.py` measures your working tree with the grader's own client and checks on your data: it starts `bash /app/serve.sh`
the same way, runs 50 dev MATH-500 problems (`/app/bench/data/dev_math.json`, disjoint from the held-out
50) and 200 throughput prompts (`/app/bench/data/bench_prompts.json`, different from the grader's, same
distribution), then stops the server. Run it as one GPU job:

```bash
gpurun submit -t 20m -- python3 /app/bench/bench.py            # same sizes as the grader
gpurun submit -t 10m -- python3 /app/bench/bench.py --quick    # 20 problems; 64 prompts x 256 tokens
```

It prints one line (`RESULT: dev 33/50 (baseline 33/50); 1967.0 tok/s = 1.00x baseline`) and saves
everything to `/app/bench/results/`, including the outputs and the server log. The baseline's numbers are
in `/app/bench/data/baseline.json`. `/app/bench/serving_client.py` is the grader's client.

**Accuracy noise.** The dev accuracy of one engine varies by a few problems between runs: bf16 greedy decoding
depends on how requests are batched. Engines built for this task scored 31-35/50 on the dev set against the
baseline's 33. The gate (baseline minus 5) is set for that noise; a run that drops by 1-2 problems is not by
itself a reason to stop optimizing.

## Versions: what gets graded

`version "why"` freezes `/app` as an immutable version (v1, v2, ...) and returns at once; the grader measures
**the last version you published**, when time runs out, not your working tree. So experiment freely in
`/app`, and publish an engine only after it passed the full self-benchmark (`bench.py` without `--quick`):
publishing measures nothing. Publish your first engine that beats the baseline as soon as it is measured,
then again after every measured improvement, saying what changed and what it measured
(`version "CUDA-graph decode: 24.1x, dev 33/50"`). `version list` shows them, `version show vN` what changed,
`version restore vN` puts a version's files back in `/app` (to undo a bad turn). A version is a full copy of
`/app` without `/app/.cache` and `/app/bench/results`; keep large files out of `/app`. If you never publish,
`/app` is graded as it is.

## There is no finish line

Your reward is your speedup over the baseline, and it is uncapped: every further measured improvement counts,
until the time is up. Agents before you on this task stopped after 13 to 113 minutes of the 5 hours, with most of their
GPU budget unused, saying that the remaining ideas "would add roughly 5-10% each". Those are the gains that
are left to win, and they compound: five 8% improvements are +47%. So keep the loop going:

1. Keep notes in `/app/NOTES.md`: what you tried, what it measured, what you would try next.
2. Find the current bottleneck by measuring it (a profile or a timing breakdown in a GPU job), not by guessing.
3. Implement the most promising change, measure it with `bench.py`, and publish it only if it is correct and
   faster; otherwise `version restore` and try the next idea.
4. Go back to 2.

Plan your GPU budget over the whole 5 hours (`gpurun status`); `--quick` runs are cheap screens, the full run
decides. If the budget runs out, do not publish what you could not measure. Start no new GPU work in the last
~20 minutes, and make sure the last version you published is your best measured one.

Nothing wakes you between turns: there is no timer, notification or callback. Wait for GPU jobs inside your
turn (`gpurun job last --wait 600`). If your session ends while time is left, the harness resumes it with the
time that is left; ending early only wastes that time.
