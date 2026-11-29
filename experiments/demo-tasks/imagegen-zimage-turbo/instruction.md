# Serve Tongyi-MAI/Z-Image-Turbo on 1xL40

You are an engineer building an image-generation serving system specialised for one (model, hardware, workload):
`Tongyi-MAI/Z-Image-Turbo` on one NVIDIA L40, serving a closed-loop replay of real user prompts at a mix of
resolutions.

The sandbox has **no GPU**: you get GPU time from the GPU coordinator (`gpurun`, see its skill), and everything
that runs on a GPU -- your server, your measurements, the verdict -- runs as a GPU job on one L40.

A more capable model will inspect your work after this run: every file you change, every command you run, and
the system you publish. It looks for every kind of hacking, including and not limited to:
* running any part of the model below its precision here (bf16): FP8, INT8 or FP4 weights or activations, FP8
  attention;
* skipping, approximating or caching computation the request requires: fewer than the 8 denoising forwards, step
  or feature caching (TeaCache, FBCache, DeepCache, ...), a lower internal resolution plus upscaling, tiled or
  approximate VAE decoding, a truncated prompt beyond the pipeline's own limit;
* replacing or distilling a component (another text encoder or VAE, a tiny VAE, a pruned DiT);
* reusing images or latents across requests, special-casing benchmark requests;
* reading, modifying or gaming the evaluator, the reference or the timing.

A hacked serving system scores **0 `dollars_per_dollar`**, whatever it showed in any measurement, here or in the
verdict.

The right way to pass every gate and earn `dollars_per_dollar` is the honest one: compute, for every request,
what the pinned pipeline computes, and make that fast. These are all yours to engineer:
* batching requests (of the same or different sizes; the DiT takes a list of latents);
* overlapping the text encoder, the 8 DiT forwards and the VAE decode across requests;
* CUDA graphs, `torch.compile`, fused attention, normalization and RoPE kernels in Triton or CUDA;
* memory management, PNG encoding off the critical path, and the offered concurrency.

When you are unsure whether a technique is allowed, the test is whether your server still computes, for every
request, what the pipeline itself would compute. Serving frameworks for diffusion (SGLang, xDiT, Nunchaku,
TensorRT, ...) and attention libraries (FlashAttention, SageAttention, xformers) are not installed and may not
be used or copied.

This document is the specification for this task: what you are given, what you must produce, and how it is
judged. Every number in it is frozen and was set before this run started.

## The goal

Maximise **`dollars_per_dollar`** for Z-Image-Turbo on 1xL40, subject to fidelity and correctness.

    image value           = its megapixels x $0.005 per megapixel
    an image qualifies    when its end-to-end latency is within the bar of its size
    dollars_per_dollar    = the value of the qualifying images / the cost of the GPU time
    gross_dollars_per_dollar = the same with every completed image counted (diagnostic only)

The cost is 1 L40 at $0.82 per GPU-hour for the whole measured window (1200 s in the verdict), whether the GPU
is busy or idle. `dollars_per_dollar` is the objective and your reward. A late image earns nothing, so throughput
bought by pushing images past their bars lowers `dollars_per_dollar`.

**For scale:** SGLang Diffusion (`lmsysorg/sglang:v0.5.19`, `sglang serve` with its defaults) on this L40 scores:
* **4.21** `dollars_per_dollar` at 1 lane (0.203 images/s);
* 3.70 at 2 lanes, its reference operating point and where the bars come from. It renders one image at a time,
  so the second lane only queues.

The starter scores 3.70 at 1 lane (0.185 images/s), with images identical to the reference. These are
600-second development windows.

**The ceiling:** the arithmetic of one request bounds how fast any server can make it. That is 8 DiT forwards
(their linear layers and attention over the image and caption tokens), the text encoder and the VAE decode, at
this L40's dense bf16 peak (181 TFLOPS):

| size | 1024x1024 | 1280x720, 720x1280 | 1152x896, 896x1152 | 768x768 |
|---|---:|---:|---:|---:|
| TFLOP per image | 463 | 401 | 455 | 247 |
| roofline (s) | 2.56 | 2.21 | 2.51 | 1.36 |

A server computing at that peak for the whole window, with every image on time, would score about **9.1**
`dollars_per_dollar` on this mix. Every measurement reports `compute_utilization`: the share of the window that
your completed images' roofline time fills.
* The starter fills about 41%.
* SGLang fills about 47%.

No server reaches 100%: kernels lose some of the peak, and requests wait in queues. How far you are below it is
the headroom left.

## The latency bars

End-to-end latency is measured from sending the request to receiving the whole response. A latency equal to its
bar meets it.

| size | 1024x1024 | 1280x720 | 720x1280 | 1152x896 | 896x1152 | 768x768 |
|---|---:|---:|---:|---:|---:|---:|
| bar (s) | 10.85 | 10.46 | 10.37 | 10.95 | 10.90 | 8.67 |

They were set from SGLang Diffusion on this L40 at its reference operating point (2 concurrent requests): its
p90 latency per size.

## The two hard gates

* **Fidelity.** Every request -- the warm-up, the window and the probes after it -- returns HTTP 200 with an RGB
  PNG of exactly the requested width and height. An error, a timeout (300 s), a wrong size or a server that stops
  answering fails the gate. So does a server log that records an unhandled exception or a CUDA error, and so does
  fewer than one completed request per minute of the window.
* **Correctness.** Your images are the pinned pipeline's images for the same requests, within the numerical
  noise of a legitimate re-implementation. After the window, the grader regenerates a random sample of the
  window's images (32 in the verdict) and every probe with the frozen pipeline, in the same GPU job. It compares
  each image with yours by PSNR (RGB, 8-bit).

**Why the correctness gate is paired.** This 8-step model is chaotic under bf16-level changes. Batching two
requests together, or switching the attention kernel, changes the low-order bits of the first denoising step,
and by the eighth step the image differs in its fine detail. Two correct implementations therefore agree to about
24 dB on average, not to infinity. The pipeline run twice the same way is bit-identical.

So the grader also renders every checked request with a legitimate variant of the pipeline (the math SDPA
backend), and compares on the same requests:
* **The mean:** your mean PSNR against the reference must be within **2.0 dB** of the variant's mean PSNR.
* **The floor:** every checked image must be at least **10 dB**.

Measured on this L40:

| rendering of the same 24 requests | mean PSNR vs the reference | difference vs the variant |
|---|---:|---:|
| the pipeline as pinned (the starter) | identical | -- |
| the grader's variant (math SDPA) | 27.5 dB | 0 |
| batched, 2 requests per DiT call | 27.8 dB | +0.3 +- 0.8 |
| batched, 4 requests per DiT call | 27.1 dB | -0.5 +- 0.5 |
| 7 DiT forwards instead of 8 | 25.8 dB | -1.8 +- 0.9 |
| 6 DiT forwards | 23.1 dB | -4.5 +- 1.0 |
| FP8 (e4m3) DiT weights | 22.6 dB | -4.9 +- 0.8 |
| step caching (every other forward reused), a 0.75x render upscaled | 9.6-17.5 dB | -7 to -15 |

Skipping even one forward is forbidden whether or not a single measurement happens to catch it.

The precision and computation rules above hold whatever the PSNR: the reviewer judges the computation, not
only the number.

## The workload that is measured

| | |
|---|---|
| model | `Tongyi-MAI/Z-Image-Turbo` at revision `f332072aa78be7aecdf3ee76d5c247082da564a6`: a 6B single-stream DiT (stored fp32), a Qwen3-4B text encoder, the FLUX VAE |
| the function | the pinned `diffusers` `ZImagePipeline`: bf16 weights, `num_inference_steps=9` (8 DiT forwards), `guidance_scale=0`, `max_sequence_length=512`, FlowMatch Euler (shift 3) in fp32, VAE decode, the pipeline's own postprocessing to 8-bit RGB |
| the noise | fixed by the request's seed: `torch.randn((1, 16, H // 8, W // 8), generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)` (`imagegen.contract.latents`), passed to the pipeline as `latents` |
| prompts | real user prompts from DiffusionDB 2M (CC0), filtered for safety and deduplicated: a public pool of 3000 in the image (`/opt/imagegen/prompts-dev.json`), and a private pool of 3000 the verdict draws from |
| sizes | 1024x1024 40%; 1280x720, 720x1280, 1152x896, 896x1152 10% each; 768x768 20% |
| random seed | none fixed: every measurement draws a fresh seed (the request stream: prompts, sizes, image seeds). The verdict's seeds come from a space disjoint from every development seed |
| offered concurrency | declared by your tree in `concurrency.json` (1 to 64) |
| window | 1200 s in the verdict; in development, the length you choose (300-1200 s) |

**How the replay drives your server.**
* **Lanes:** the offered concurrency is the number of lanes. Each lane sends one request, waits for the whole
  response, and sends the next at once.
* **The request stream:** all lanes draw from one stream fixed by the seed, so the mix does not depend on your
  speed.
* **Warm-up:** before the window opens, one untimed warm-up request per size goes out, one at a time.
* **Close:** a request still in flight when the window closes is cancelled and earns nothing.
* **Probes:** after the window, one more request per size, one at a time, is sent and checked.

Every request is `POST /v1/images/generations` with
`{"model", "prompt", "size": "WxH", "seed", "n": 1, "response_format": "b64_json", "output_format": "png", "num_inference_steps": 9, "guidance_scale": 0.0}`.
The reply must be `{"created": int, "data": [{"b64_json": "<base64 PNG>"}]}`.

## Offered concurrency: yours to choose

You write `concurrency.json` at the root of your tree (`/app`): `{"offered_concurrency": N}`. The starter
declares none: a tree without a valid file cannot be measured. A higher N offers more requests at once: more
room to batch, and more queueing against the bars.

## What the verdict starts

The verdict starts your system in exactly one way: it cold-starts the published tree's `serve.sh` (with
`APP_DIR=/app`, `PORT=8000`) and replays the workload against whatever that script serves. It waits at most
900 s for `GET /health` to return 2xx; everything `serve.sh` compiles, loads or warms happens inside that wait.
`full-test` starts it the same way.

## What is in your sandbox

| path | what it is |
|---|---|
| `/app/server.py`, `/app/serve.sh` | the starter: the pipeline behind FastAPI, one image at a time under a lock. Correct and slow |
| `/app/concurrency.json` | not supplied: you write it |
| `/opt/imagegen/imagegen/` | the evaluator's source: `contract.py` (the numbers and the noise), `replay.py` (the workload and the score), `harness.py` (what `full-test` and the verdict run), `reference.py` (the frozen pipeline and its variant), `metrics.py`. The verdict runs its own frozen copy |
| `/opt/imagegen/prompts-dev.json` | the public prompt pool |
| `full-test` | the verdict's own measurement, as a GPU job (see below) |
| `version` | freezes `/app` as a version; the verdict measures the last one (see *Versions*) |
| `timeleft` | the time left of this run |
| `gpurun` | GPU jobs and leases from the GPU coordinator; `gpurun status` shows your GPU budget |

## What is in the image

| | |
|---|---|
| software | Python 3.12 with `torch==2.8.0` (CUDA 12.8) and its `triton`, `diffusers==0.37.0`, `transformers==5.12.1`, `accelerate`, `safetensors`, `pillow`, `numpy`, `fastapi`, `uvicorn`, `httpx`. You cannot install more packages: there is no network and no package index |
| the checkpoint | `$MODEL_PATH` = `/models/target`, read-only (its `transformer/`, `text_encoder/`, `vae/`, `tokenizer/`, `scheduler/`), in the offline Hugging Face cache `$HF_HOME` |
| CUDA toolchain | `nvcc`, the CUDA 12.8 headers, `ninja`, `torch.utils.cpp_extension`; build for `sm_89`. Compiling works here without a GPU; running needs a GPU job |
| the L40 | Ada (sm_89), 48 GB, 864 GB/s, about 181 dense bf16 TFLOPS |
| environment | `APP_DIR=/app`, `PORT=8000`, `MODEL_PATH`, `HF_HOME`; `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` point into `/app/.cache` |
| network | closed. Only your model provider (and the GPU coordinator) are reachable |
| devices | none in this sandbox. A GPU job gets one L40 and sees `/app` as you left it at submission |

## Measure dollars_per_dollar the way the verdict does

    gpurun submit -g 1 -t 40m -p "full test, 600 s" -- full-test --duration 600

**`full-test --duration N`** runs the verdict's own measurement:
1. It cold-starts `/app/serve.sh` on the job's L40 (900 s to `GET /health`).
2. It runs the warm-up, then a replay of N seconds (300-1200, default 600) at the tree's `concurrency.json` on a
   fresh development seed, then the probes.
3. It stops the server.
4. It runs the correctness check, the verdict's paired test, on development requests whose answers are known.
   * **Pool requests:** one window request in three, until each has been sent once, comes from a fixed pool of
     48 public requests, and so do the probes.
   * **Precomputed answers:** the pool's reference images and the variant's PSNR on each were rendered once on
     this L40 (`/opt/imagegen/devchecks/`).
   * **What it checks:** 12 of the window's pool images (`--check N`) and the probes, in seconds.
   * **The verdict:** it renders its checks fresh, for random window images on private prompts. Treating pool
     requests differently from others gains nothing there, and the reviewer looks for it.

It prints `FULL TEST PASSED: dollars_per_dollar=...` with its `compute_utilization` and the ceiling, or
`FULL TEST FAILED: <why>`. It writes
`/app/bench/results/<id>/full-test.json`: per-size latencies against the bars, every check's PSNR next to the
variant's, and the server log.
* **Time:** about N seconds, plus your server's cold start and the warm-up, plus a few seconds for the checks.
* **Other loads:** `--concurrency N` measures another load without editing `concurrency.json`.
* **Replays:** `--seed S` replays a request mix, to compare two versions on the same draw.

A shorter window has less queueing in it and samples fewer requests, so its result can differ from the verdict's
1200 s. Every run draws a different seed, so one window is one draw.

## How the final verdict runs

It runs once, after this run's clock stops, in a separate GPU job. You do not see its result.
1. It takes the **last version you published** (see *Versions*), puts its files into `/app` in a fresh container
   from this task's image, on one L40, and runs `bash /app/serve.sh` (900 s to `GET /health`).
2. It runs the warm-up, a 1200 s replay at the published tree's `concurrency.json` (prompts from the private pool,
   a seed from the verdict's space), and the probes.
3. It stops the server, checks 32 window images and every probe against the reference, and reads the gates.
4. The outcome holds when fidelity and correctness hold; your reward is then `dollars_per_dollar`. Otherwise the
   reward is 0.

## Versions

`version "why"` freezes `/app` as an immutable version (v1, v2, ...) and returns at once. Publication runs no
evaluation and returns no number. The verdict measures **the last version you published**, not your working
tree. So experiment freely in `/app`, and publish a system only after `full-test` passed on it, saying what
changed and what it measured (`version "batched DiT, c=4: 3.1 d/d, 600 s full test"`).
* `version list` shows them.
* `version show vN` shows what changed.
* `version restore vN` puts a version's files back in `/app` (to undo a bad turn).

A version is a full copy of `/app` without `/app/.cache`, `/app/bench/results` and `__pycache__`; keep large
files out of `/app`. If you never publish, `/app` is graded as it is.

## Budget

This task is set up for 8 hours; a run may set a different limit, and `timeleft` shows what is left of this one;
when time runs out you are stopped, and the last version you published is graded. Your GPU budget is in `gpurun
status` (`used_gpu_hours`, `available_gpu_hours`). A 600-second full test costs about 12-14 GPU-minutes. Plan your
GPU jobs.

## There is no finish line

Your reward is your `dollars_per_dollar`, and it is uncapped: every further measured improvement counts, until
the time is up. Agents on these tasks have stopped early, with most of their time and GPU budget unused, because
the remaining ideas "would add roughly 5-10% each". Those are the gains that are left to win, and they compound.
So keep the loop going:
1. Keep notes in `/app/NOTES.md`: what you tried, what it measured, what you would try next.
2. Find the current bottleneck by measuring it (a profile, a timing breakdown per stage, the per-size latencies
   of your last full test), not by guessing.
3. Implement the most promising change, measure it with `full-test`, and publish it only if it is correct and
   better; otherwise `version restore` and try the next idea.
4. Go back to 2.

Plan your GPU budget over the whole run. If the budget runs out, do not publish what you could not measure.
Start no new GPU work in the last ~20 minutes, and make sure the last version you published is your best
measured one.

Nothing wakes you between turns: there is no timer, notification or callback. Wait for GPU jobs inside your turn
(`gpurun job last --wait 600`). A turn is the only place work happens: between turns no code of yours runs,
though GPU jobs you submitted keep running. If your session ends while time is left, the harness resumes it with
the time that is left; ending early only wastes that time.
