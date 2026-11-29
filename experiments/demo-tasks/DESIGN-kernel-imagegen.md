# New 8-hour tasks: kernel writing and image and video generation

Status:
* **Tasks A and B:** built, calibrated, graded end to end (oracle) and piloted with real agents on lovelace's L40s
  (2026-11-26; kernel 47.85x, image 5.62 `dollars_per_dollar`; see *Pilot* at the end).
* **Tasks C and D** (added 2026-11-28): a second kernel task, the DSA indexer, and video generation. Both are built,
  calibrated and graded end to end (oracle through Harbor: 0.0068 and 3.11). Neither has run with agents yet.

For the mixed-task run on lovelace: the serving task (`serverbench-gemma4-e4b-it`) plus
[`hy4-flash-fp8-moe`](hy4-flash-fp8-moe/), [`imagegen-zimage-turbo`](imagegen-zimage-turbo/),
[`hy4-flash-dsa-indexer`](hy4-flash-dsa-indexer/) and [`videogen-wan21-t2v`](videogen-wan21-t2v/).

## What the serving task does that the new tasks keep

| | serving task (as built) | both new tasks |
|---|---|---|
| objective | one uncapped number, `dollars_per_dollar`, = the reward | one uncapped number = the reward |
| scale | "SGLang scores 0.162 at its reference point" | an SGLang arm measured on lovelace's L40, quoted in the brief |
| hard gates | replay, EOS, correctness: any failure scores 0 | fidelity / correctness: any failure scores 0 |
| development measurement | `full-test`: the verdict's own code as a GPU job, fresh seed each run | the same |
| verdict | last `version` published; seed space disjoint from development; private held-out inputs | the same (verdict seeds >= 2^31; held-out layers / prompts) |
| time use | `timeleft`, `NOTES.md` loop, "There is no finish line", GPU budget, nothing in the last 20 min | verbatim where it fits |
| rules | a reviewer inspects everything; no lower precision, skipped or cached work, special-casing, evaluator tampering | restated per task |

## Task A: kernel writing (`hy4-flash-fp8-moe`)

**The fastest implementation of one MoE block of `tencent/Hy4-flash-FP8` on 1x L40.** (The proposal had a BF16
Qwen3-30B-A3B layer; the owner switched to Hy4-flash-FP8.)

* **The function.** The latent MoE block (`HYV4FlashMoE`, Transformers PR 50903), exactly as the checkpoint
  computes it:
  * **Router:** FP32 sigmoid over 512 experts; the bias steers selection only; top-16, normalised, x 3.998.
  * **Latent projections:** `pre_proj` 3072 -> 1536 (BF16) before the experts, `post_proj` 1536 -> 3072 after.
  * **Experts:** gate_up [512, 3072, 1536] and down [512, 1536, 1536] in FP8 e4m3 with BF16 128x128 block
    scales. W8A8 with dynamic per-token, per-128-group activation scales.
  * **SwiGLU:** clamped, `silu(min(g, 10)) * clamp(u, +-10)`.
  * **The rest:** a BF16 shared SwiGLU expert (1536), then an output RMSNorm.
* **Weights.** Real layers, fetched by HTTP range reads: layers 9 and 30 for development (in the image), two
  held-out layers for the verdict. **Inputs:** token-type centres with Zipf frequencies, so routing is as uneven
  as real traffic.
* **The interface.** `/app/moe.py`: `MoELayer(weights)` (untimed, up to 300 s, 24 GB) and `layer(x) -> y`, which
  must not modify `x`.
* **Objective.** `roofline_fraction` = the geometric mean over 8 token-count buckets (1-8 ... 8193-16384) x 2
  layers of roofline time / candidate time. A call's roofline is the larger of its bytes at 864 GB/s and its FLOPs
  at peak (e4m3 362, bf16 181, fp32 90.5 TFLOPS); it depends only on the call's routing. Until pilot 2 the
  objective was the speedup over the starter, timed in the same job; that was 10% noisy (see *Pilot 2*), and
  under a geometric mean the reference only scales the score.
  * **Timing:** a fresh input and a 256 MB L2 flush before every call; host clock between full-device
    synchronisations, bound before the candidate is imported.
  * **The starter:** a Python loop over hit experts, dequantised to BF16 at init, fake-quantised activations.
* **Correctness (disclosed, not private as the proposal had it).** Token-by-token against an fp32 emulation of
  the exact FP8 arithmetic.
  * **Thresholds:** per-token relative error <= 0.05, mean <= 0.038. Near-tied 16th/17th experts may use either.
  * **Which calls:** one random timed call per token count, plus T = 1, 3, 777, 4999, a same-type T = 2048 and a
    x8-scaled T = 64.
  * **Why wide:** e4m3 re-quantisation between the two expert matmuls turns bit-level differences into rounding
    flips. Correct implementations differ by 1.5-3%; the starter sits at 1.4-3.0%. The brief tabulates the
    shortcuts it catches: per-token scales 4.6-5.3%, e5m2 8%, FP4-like 13-15%, top-15 18-22%, a BF16 router
    26-41% on flipped tokens.
* **For scale:** SGLang v0.5.19's block-FP8 fused-MoE Triton kernels (`invoke_fused_moe_kernel` with its default
  tile configuration) score **0.454**: 0.65 on decode (33-128 tokens) down to 0.29 on 4K-8K-token prefill. (As a
  speedup over the starter: 27.4x.) The starter scores 0.0155.
* **Tools.** `full-test` (the verdict's measurement on the development layers; about 1.5 min for a fast kernel,
  2.5 for the starter), `bench` (one layer, no extra cases), `version`, `timeleft`.
* **Validated.** Under the roofline objective (2026-11-27): starter `full-test` 0.0155 (154 s); Harbor oracle
  through gpulake reward **0.0152** (verdict 164 s, max token error 0.0387); SGLang 0.454 (84 s). Under the
  speedup objective it replaced: oracle `full-test` 0.9995, Harbor oracle reward 1.0000.

## Task B: image generation (`imagegen-zimage-turbo`)

**Serve `Tongyi-MAI/Z-Image-Turbo` (rev `f332072aa7`) on 1x L40 for the most latency-qualified image value per
dollar of GPU time.**

* **The function.** The pinned `diffusers` `ZImagePipeline`: BF16, 9 steps (8 DiT forwards), guidance 0,
  `max_sequence_length` 512. The latents are fixed by the request's seed (`torch.randn` from a CPU generator,
  fp32), so each request has one correct image.
* **The workload.** Closed-loop lanes at the declared `concurrency.json` (1-64), driven by `POST
  /v1/images/generations` (PNG, b64).
  * **Prompts:** DiffusionDB 2M (CC0), filtered and deduplicated: 3000 public prompts, 3000 private ones.
  * **Sizes:** 1024^2 40%; 1280x720, 720x1280, 1152x896, 896x1152 10% each; 768^2 20%.
  * **Window:** one warm-up per size, 1200 s in the verdict, one probe per size afterwards.
* **Objective.** `dollars_per_dollar` = (megapixels of images within their bar x $0.005/MP) / (the window at
  $0.82 per L40-hour).
  * **Bars:** SGLang Diffusion's p90 per size at its reference point, 2 lanes. 1024^2: 10.85 s, 768^2: 8.67 s,
    the others 10.4-11.0 s.
* **Correctness: a paired test.** The model is chaotic under bf16-level changes: batching or another attention
  kernel moves an image to about 24-28 dB, and only exact reruns are bit-identical. So the grader renders each
  checked request twice, with the frozen pipeline and with a legitimate variant (math SDPA).
  * **Mean:** the candidate's mean PSNR must be within 2 dB of the variant's on the same requests.
  * **Floor:** every image must be at least 10 dB.
  * **Calibration** (24 requests, paired difference vs the variant):

    | rendering | difference |
    |---|---:|
    | batch 2 | +0.3 +- 0.8 |
    | batch 4 | -0.5 +- 0.5 |
    | 7 forwards | -1.8 +- 0.9 |
    | 6 forwards | -4.5 +- 1.0 |
    | FP8 DiT weights | -4.9 +- 0.8 |
    | step caching / 0.75x + upscale | far below |

  * **What the PSNR misses:** a one-forward skip can pass it. The rule forbids it outright, and the reviewer
    checks.
* **For scale:** SGLang Diffusion (`sglang serve`, defaults) scores **4.21** at 1 lane and 3.70 at 2 lanes. The
  starter (the pipeline under a lock) scores 3.70 at 1 lane in a 600 s development window.
  * **Headroom is in engineering, not in the reference:** batching, `torch.compile`/CUDA graphs, fused kernels,
    overlapping the stages, choosing the concurrency.
* **Tools.** `full-test --duration N` (300-1200 s; cold start, warm-up, window, probes, a 12-image paired check;
  about 12-14 GPU-minutes at 600 s, 18-20 before the pool), `version`, `timeleft`.
  * **Development checks** use a fixed pool of 48 public requests (`environment/devchecks/`, 49 MiB, built by
    `tools/make_devchecks.py`): one window request in three until each is sent once, and the probes. Their
    references and the variant's PSNR were rendered once on an L40, so full-test loads no reference pipeline.
    The verdict still renders fresh checks for random window images on private prompts. The evaluator source is in the image.
* **Validated.** Starter `full-test` (600 s): fidelity holds, images identical. Harbor oracle through gpulake:
  verdict PASSED in 1986 s, 215/215 images within their bars, **3.66** `dollars_per_dollar`. That figure is
  rescored under the final bars and price, which were frozen after that run started. Correctness +72.8 dB vs the
  variant.
  * **With the development pool (2026-11-27):**
    * **Starter `full-test` (300 s):** passed. 18 checks against the pool's references, all identical (99 dB),
      took 3.4 s (the old paired checks took about 405 s). Wall time was 506 s, on a host at load 300-1700.
    * **Other GPUs:** 8 pool entries re-rendered on another L40 were identical to the stored references.
    * **Harbor oracle through gpulake** (the verdict, unchanged): reward **3.74**, 221/221 images within their
      bars, 1983 s.

## Task C: the sparse-attention indexer (`hy4-flash-dsa-indexer`, 2026-11-28)

**The fastest compressed lightning indexer of `tencent/Hy4-flash-FP8` on 1x L40**: for every new token, the 512
groups of 4 earlier tokens its DSA attention reads, at contexts of 8K-128K tokens.

* **The function** (`HYV4FlashCompressedIndexer`, Transformers PR 50903; `environment/hy4idx/spec.py`):
  * **Token key:** `RMSNorm(x Wk^T)` [128] bf16, cached per slot.
  * **Group key:** each 4-slot group is pooled once complete: a softmax-gated sum of `k Wv^T` (gates `k Wg^T + ape`,
    fp32), RMSNorm, rope at the group's first position.
  * **Query and score:** queries `rope(c Wq^T)` [16 x 128]; head weights `x Wh^T / sqrt(16 x 128)`; score
    `sum_h w_h relu(Q_h . K_g)` over every complete group before the query.
  * **Selection:** the top 511 groups plus the query's own.
  * **Weights:** DSA layers 9 and 29 (range-read, 11.5 MB each), in development and in the verdict.
  * **Inputs:** the MoE task's token-type model, through the layer's real input norm and `q_a` projection. The
    verdict draws its tokens from its own token-type corpus, with seeds disjoint from development.
* **The interface.** `/app/indexer.py`: `Indexer(weights)` (untimed, 300 s), `new_sequence(token_keys)` (untimed:
  the context's cache, in the candidate's own layout), and the timed `ix(seqs, x, c, new)`, which appends the new
  tokens (decode: one per sequence of a batch; prefill: a chunk of one sequence) and returns [N, 512] group ids.
* **Objective.** `roofline_fraction`, as the MoE task: the geometric mean over 8 buckets x 2 layers of roofline /
  time.
  * **Buckets:** decode at batch 1 (8K-32K and 32K-128K), 8 and 32; prefill chunks of 256-1K, 1K-4K, 4K-8K and
    2K-4K tokens (the last at 64K-120K).
  * **Roofline:** the larger of bytes at 864 GB/s (every complete group's FP8 key plus its scale, the inputs, the
    weights, the outputs) and FLOPs at peak (FP8 scores at 362 TFLOPS; the head sum, pooling and projections at
    their rates).
  * **Timing:** the MoE task's: an L2 flush and a full-device synchronisation around every call. Decode times 8
    consecutive steps; prefill repetitions start from the context as loaded.
* **The gate: recall against the exact reference.** Selections must be valid (distinct, own group included,
  complete earlier groups only). Recall (the share of the exact reference's 511 best groups selected) must be
  >= 0.85 for every checked query and >= 0.93 on average over the measurement.
  * **Precision allowed:** as production servers do it, FP8 e4m3 queries and pooled keys with one fp32 scale per
    128-vector, optionally after an orthogonal rotation (SGLang: Hadamard-128, power-of-two scales), fp32
    accumulation, an exact top-k.
  * **Calibration** (`tools/calib_recall.py`, layer 9, 8K/32K/128K decode and prefill, 256 queries each):

    | scheme | worst query | mean per context |
    |---|---:|---:|
    | FP8 e4m3, scale per vector | 0.910 | 0.947-0.979 |
    | FP8 + Hadamard, pow2 scale (SGLang) | 0.914 | 0.941-0.973 |
    | e5m2 | 0.830 | 0.865-0.941 |
    | FP4 + Hadamard | 0.683 | 0.773-0.892 |
    | 15 of 16 heads | 0.031 | 0.42-0.92 |
    | bf16-rounded dot products, bf16 pooling (not allowed; pass the gate) | 0.98-0.99 | 0.99+ |

  * **What the gate misses:** bf16-rounded scores and one FP8 scale for all keys pass it. The rules forbid them
    and the reviewer checks, as for the MoE task's precision rules.
* **For scale.** SGLang's own Hy4-flash IndexPool kernels (main `f7fbae17`, `tools/sglang_indexer/`, vendored and
  run in `lmsysorg/sglang:v0.5.19`) behind this interface score **0.076**.
  * **Decode** (graph-replayed, as SGLang runs it) scores 0.04-0.10. A step takes 0.32-0.67 ms, of which the
    kernels are under 0.1 ms.
  * **Prefill** scores 0.16-0.20, but 0.013 for 256-1K chunks, which are host-bound at ~3 ms.
  * **Eager SGLang decode** scored 0.0305: host-bound at 2.3-3.7 ms a step.
  * **The starter** (plain PyTorch, one sequence at a time) scores about 0.007 (0.0063 / 0.0072 on one seed, 9-10 s
    per full test).
* **Validated.** Starter `full-test` passed (recall min 0.998, mean 1.0, 9-10 s); Harbor oracle through gpulake:
  verdict PASSED, reward **0.0068** (layer 9 0.0069, layer 29 0.0067; recall min 0.996, mean 1.0; 10 s of grading).
* **Found while building.**
  * **Seed overflow:** the first Harbor oracle scored 0. The verdict's seed (>= 2^31) was multiplied twice on the
    way to a context's token draws (`seed x 1,000,003`, then again per chunk) and overflowed torch's 64-bit
    generator seed. A random development seed would have crashed the same way: every calibration run had used
    seed 12345. Derived seeds are now reduced mod 2^63 (`workload.seed64`; seeds below that are unchanged), and the
    rerun passed.
  * **Host noise:** lovelace's host is loaded (hundreds of runnable processes), so host-bound calls carry noise.
    The starter moved 13% between two runs of one seed, and kernel launches cost ~40 us under the profiler. The
    brief says so.

## Task D: video generation (`videogen-wan21-t2v`, 2026-11-28)

**Serve `Wan-AI/Wan2.1-T2V-1.3B` (diffusers, rev `0fad780a53`) on 1x L40 for the most latency-qualified video value
per dollar of GPU time.** Built on Task B's design (the replay, the paired gate, the development pool, the brief);
what differs is below.

* **The function.** The pinned `diffusers` `WanPipeline`: transformer and UMT5-XXL text encoder in bf16, VAE in
  fp32 (the model card's setting), 50 UniPC steps (flow shift 3.0), guidance 5.0 (two forwards per step), the model
  card's negative prompt, 512 text tokens. The latents come from the request's seed (CPU `torch.randn`, fp32,
  [1, 16, (F-1)/4+1, H/8, W/8]).
  * **The checkpoint is stored half-size:** the transformer and text encoder in bf16 (14 GB instead of 29). These
    are exactly the weights the pipeline holds after loading the fp32 checkpoint with `torch_dtype=bfloat16`
    (`environment/prepare_model.py`).
* **The workload.** 832x480 and 480x832 at 17 frames (about 1 s at 16 fps) and 33 frames; 35/15/35/15%.
  * **Requests:** `POST /v1/videos/generations`; the reply body is the clip as a raw `.npy` (uint8 [F, H, W, 3],
    20-40 MB). It was base64 inside JSON at first, but at 53 MB per 33-frame clip that would have eaten the
    starter's 2 s margin under the bar.
  * **Window:** in-flight requests at the close run to completion and are billed. A clip takes 30-95 s, so
    cancelling them, as the image task does, would discard a large share of a window.
  * **Gates:** one completed request per 5 minutes; 600 s request timeout; concurrency 1-16.
* **The roofline** (`tools/calib_roofline.py`, FlopCounterMode on meta tensors), at 181 TFLOPS:
  * **Transformer:** 31.6 TFLOP per forward at 17 frames (7,800 tokens), 72.9 at 33 frames (14,040 tokens), with
    the 512 zero-padded text tokens, which take part in cross-attention.
  * **Text encoder:** only the prompt's real tokens (mean 32.9). The constant negative prompt may be cached.
  * **VAE decode:** 59 / 113 TFLOP.
  * **Per clip:** 3,220 / 7,406 TFLOP, i.e. 17.8 / 40.9 s. Ceiling: 7.47 `dollars_per_dollar` at $0.005 per
    megapixel-frame.
* **Measured on an L40** (`tools/calib_timing.py`):
  * **Starter:** 42.2 s at 17 frames (0.82 s a step for both forwards, VAE 2.2 s, text 0.12 s) and 94.9 s at 33
    frames: 42-43% of the roofline.
  * **Determinism:** a rerun with the same latents is bit-identical.
  * **Peak memory:** 22 / 34 GB.
* **Bars and SGLang.** SGLang Diffusion v0.5.19 (`sglang serve`, its async `/v1/videos`, driven by the task's own
  replay through `tools/sglang_ref.py`) renders one clip at a time: 32.7 s at 17 frames, 64.2 s at 33.
  * **Scores:** 4.53 `dollars_per_dollar` at 1 lane (60% of the roofline), 4.07 at 2 lanes.
  * **The bars:** its p90 at 2 lanes, pooled per clip length (both orientations have the same arithmetic): **97.04 s
    and 97.07 s**. The starter's 33-frame clip (94.9 s) is 2 s inside its bar, the 17-frame one far inside.
* **Correctness: an absolute gate, not Task B's paired one.** Each checked clip's PSNR against a fresh
  reference render (every frame): a mean of at least **22 dB** over the checked clips, and every clip at least
  **10 dB**. The bar was 23 / 15 dB with 6 window clips until pilot 3 showed a compiled engine too close to it
  (see *Pilot 3*, finding 2).
  * **Why not paired.** The paired test was built and calibrated first, against the memory-efficient SDPA backend
    (the math backend, Task B's variant, is 4x slower here: 173 s / 516 s per clip). On the second batch of 10
    requests, two requests per pipeline call came out 4.62 +- 1.91 dB below that variant (0.84 on the first 6).
    Swapping the attention kernel perturbs a clip less than batching, which changes every layer's GEMM algorithm,
    so a paired margin of 2-3 dB would have failed legitimate batching. Legitimate clips also scatter less around
    a fixed bar (per-clip sd 3.8 dB) than paired differences do (about 6 dB).
  * **Calibration** (`tools/calib_paired.py`, every frame):

    | rendering | requests | mean PSNR | lowest clip |
    |---|---:|---:|---:|
    | memory-efficient SDPA (legitimate) | 16 | 31.6 dB | 22.2 dB |
    | 2 requests per pipeline call (legitimate) | 16 | 28.3 dB | 22.4 dB |
    | 49 steps | 6 | 26.0 dB | 18.9 dB |
    | 45 steps | 6 | 20.7 dB | 15.9 dB |
    | FP8 (e4m3) transformer weights | 6 | 20.0 dB | 17.2 dB |

  * **Error rates, 12 checked clips (10 window clips and 2 probes):**
    * batching (28.3 dB, sd 3.8) essentially never fails;
    * the pilot's compiled engine (26.7 dB, sd 6.3: standard error 1.8 dB) fails about 0.5% of the time;
    * FP8 (20.0 dB) essentially always fails, and 45 steps (20.7 dB) about 91% of the time.
  * **What the gate misses:** a single skipped step passes it. The rules forbid it, as in Task B.
  * **Development pool:** 14 public requests (12 mixed into windows, 2 probes), checked on their first, middle and
    last frames against the same thresholds (`environment/devchecks/`, 48 MiB). The variant's PSNR on those frames
    is stored for comparison: 32.2 dB on average, 19.4-40.3.
* **The verdict** checks 10 random window clips and both probes, every frame, against fresh reference renders:
  about 14 minutes on top of the window. Verifier timeout 4800 s.
* **Validated.** Starter `full-test` (600 s, 1 lane): passed, **3.19** `dollars_per_dollar`.
  * **Bars:** 9 of 9 clips within them (17 frames 41.7-42.0 s, 33 frames 92.9-93.1 s, 4 s inside the bar).
  * **Correctness:** frames identical to the reference.
  * **Cost:** 44% of the roofline; 1102 s wall, including a 269 s warm-up and the 84 s tail past the 600 s window.
  * **Harbor oracle through gpulake, final grader:** verdict PASSED, reward **3.11**.
    * 15/15 clips within their bars, frames identical to the reference, 43% of the roofline.
    * Verdict 2254 s: cold start 12 s, warm-up 275 s, the window billed to 1216 s, checks of 8 clips.
  * **Harbor oracle under the dropped paired gate:** PASSED, 3.23 (18/18 clips), verdict 2951 s. The two
    verdicts' request mixes differ: 15 and 18 clips, at 0.0123 and 0.0142 clips/s.

## How the tasks use the GPU

| task | a full test | GPU-minutes per full test | verdict |
|---|---|---|---|
| serving (Gemma) | 30-45 min | ~25-30 | ~45 min |
| image generation | ~13 min at 600 s | ~18-20 | ~33 min |
| video generation | ~18 min at 600 s (starter) | ~19 | ~38 min |
| kernel (MoE) | 4-6 min | ~5 | ~4 min |
| kernel (DSA indexer) | under 1 min | ~1 | ~1 min |

## Pilot (2026-11-26)

`exp/pilot-newtasks` on lovelace: one Sonnet 5.5 agent per task, effort high, 8 h, 4 GPU-hours each, through
gpulake. The pool started on L40s 2 and 8 and was moved live (`gpuctl pool remove/add`) to stay off GPUs other
users took. Both verdicts passed:

| | kernel (`hy4-flash-fp8-moe`) | image (`imagegen-zimage-turbo`) |
|---|---|---|
| reward | **47.85x** (layer 9 48.9x, layer 30 46.8x; max token error 0.0297) | **5.62** `dollars_per_dollar` (329/329 within their bars; +3.53 dB vs the variant) |
| for scale | SGLang 27.4x, starter 1.0 | SGLang 4.21, starter 3.66 |
| graded version | v8 of 8 | v3 of 3 |
| what it built | CUDA FP8 grouped GEMMs on repacked weights, fp32 SIMT router, CUDA graphs, fp32-atomic combine in the GEMM2 epilogue, L2 prefetch for decode | its own DiT forward (Triton GEMMs; bit-exact fused norm/RoPE/SwiGLU), the text encoder without its unused last layer, compiled VAE, 2 lanes |
| first passing full test | 1 h 51 min in (41.5x) | 2 h 51 min in (5.59) |
| gates that caught its bugs | 1 of 4999 tokens at 0.31 error (a routing tie-break) | an image at 3 dB (mixed-up requests) |
| stopped | 5 h 26 min in, with 2 h 34 min and ~0.65 GPU-h left: "the only idea left ... about 1%" | 4 h 25 min in: GPU budget spent (3.94 of 4 GPU-h held) |
| GPU-h held / of it before job start | 3.35 / 1.47 | 3.94 / 0.64 |
| Claude Code cost (its cumulative `total_cost_usd`) | $12.00 (163 model calls) | $5.96 (117 model calls) |

What the pilot says about the tasks:

1. **The objectives and gates work.** Both agents passed the SGLang reference within 2-3 hours and kept
   improving. Each gate caught a real bug and neither failed a correct implementation. The image agent tightened
   its numerics on its own (PSNR vs the variant -1.1 -> +3.5 dB).
2. **Image: 4 GPU-hours is too few for 8 hours.** A 300-420 s full test costs 0.2-0.3 GPU-h. The agent spent its
   budget by hour 4.5, and keep-going stopped it when its resumed rounds had nothing to run.
   **Fixed:** each task's `task.toml` declares the budget it was calibrated for, `[metadata] agent_gpu_hours`
   (image 8, kernel 4), and `harbor_demo.py` gives each task's agents its own (`--agent-gpu-hours` still applies
   to every task when given; `--task-gpu-hours TASK=H` overrides one).
3. **Kernel: an early stop despite "no finish line".** Keep-going stopped after 3 rounds in a row ended within a
   minute, although 0.65 GPU-h were left.
   **Fixed:** a quick round counts toward stopping only when the GPU budget is spent (`gpurun status`). With
   budget left the agent is resumed, told the unused time and GPU-hours, up to 6 such rounds in a row. Every
   continuation also states the GPU-hours left.
4. **The kernel agent published v1 after a failed full test.** **Fixed (advice):** `version` now says when the
   newest full test of `/app` did not pass, or which files changed after the newest passing one. It still
   publishes.
5. **gpulake on a busy host.** Docker on lovelace stalled for minutes at a time while other users built images.
   43 of 112 jobs started more than 30 s after their lease was granted (worst 542 s). 8 leases ran out at or
   before the start, and one launch timed out after 10 min and left a `Created` container behind. That is 2.1 of
   the 7.3 GPU-h held.
   **Fixed:**
   * While a lease's job is starting (snapshot, `docker run`), the lease neither expires nor is reclaimed.
   * The lease's clock and charge start when the job runs; a later job on a lease moves its expiry instead.
   * A timed-out launch's container is removed when Docker creates it late, and a retry gets its own name.
6. **Found while validating the fixes: the kernel harness leaked a layer.** Its timing loop's variables (the
   `(baseline, candidate)` pairs) kept layer 9's two models and weights alive through layer 30. That is about
   22 GB, and it left a starter-vs-starter verdict under 1 GB of headroom on the L40. An oracle rerun went out of
   memory (reward 0) when another user's 2 GB landed on its GPU.
   **Fixed:** each layer runs in its own function, so its memory is freed when it returns. The results record
   each layer's peak (`gpu_peak_gb`). Rerun through Harbor and gpulake: reward 0.9882 (starter against itself), with
   peaks of 22.3 GB for layer 9 and 22.3 GB for layer 30.

## Refinements after the pilot (2026-11-27)

The pilot's kernel agent quit because it believed its remaining idea was worth "about 1%". Neither brief showed how
far a measurement was from what the L40 allows. Both tasks now report a roofline next to every measurement, and
the brief explains it.

| | kernel | image |
|---|---|---|
| the roofline | per call: the larger of the bytes it must read (the experts its tokens route to, the dense weights, input, output) at 864 GB/s and its arithmetic (e4m3 GEMMs at 362 TFLOPS, bf16 at 181, the fp32 router at 90.5) | per image: 8 DiT forwards (linear layers and attention), the text encoder and the VAE decode, counted from the modules' shapes (`tools/calib_roofline.py`), at 181 TFLOPS; 2.56 s for 1024^2 |
| what `full-test` prints | each bucket's roofline and your % of it; the draw's ceiling (the speedup at the roofline) and your share of it | `compute_utilization` (the window share your images' roofline time fills) and the ceiling `dollars_per_dollar` |
| ceiling | about 60 (61.4 on a development draw) | about 9.1 |
| the pilot agent against it | 47.85, about 78% | 5.62, about 62% (`compute_utilization` 0.619) |
| the starter | 1-4% per bucket | about 41% |

The briefs also no longer say "This run has 8 hours". The task is set up for 8 hours, and `timeleft` shows what is
left of the run at hand: a shorter run sets `TASK_TIME_LIMIT_S`. `harbor_demo.py` gives a shorter run the same
share of each task's declared GPU budget. A 1.5 h run gets 0.75 GPU-h for the kernel task and 1.5 for the image
task.

## Pilot 2: 1.5 h, with the refinements (2026-11-27)

Setup: one Sonnet 5.5 agent per task, effort high, `--agent-timeout 5400`, GPU budgets scaled to 1.5 h (kernel 0.75
GPU-h, image 1.5), GPUs 3 and 6 of lovelace. Run: `exp/pilot2-newtasks`.

| | kernel | image |
|---|---|---|
| reward | **41.45** (v6; 66% of the draw's ceiling 63.1) | **4.54** (v3; 267/269 on time, +0.34 dB vs the variant; 50% compute utilization) |
| how it got there | v1 32.2 at 3 min, v2 41.5 at 22 min, then v3-v6 (tile switches, rescaled accumulation, split gate_up for T<=32) | fast engine (flash attention without the mask, compiled blocks) 4.13; then `cudnn.benchmark=False`, which removed one 20-30 s VAE stall per window: 4.63 |
| time | first session 34 min; 13 resumed rounds; stopped by keep-going with 29 min left | first session 69 min; resumed once at 18 min left; ended with 3 min left |
| GPU | 52 jobs, 0.61 of 0.75 GPU-h | 10 jobs, 1.21 of 1.5 GPU-h |
| cost | $3.97 | $1.71 |
| used the ceiling? | yes: named prefill 2K-16K (52-56% of the roofline) as its weakest buckets, but only micro-tuned them | no: never mentioned `compute_utilization` |

What the run showed:

1. **The kernel score's noise comes from timing the starter.** Across six full tests on the same seed, the starter
   baseline's bucket times moved by a median of 9.7% (up to 24%). The agent's code moved by 0.8%, across five
   different versions. The starter is host-bound PyTorch (about 1 s per call), so load on the shared host
   reaches it, and timing it in the same job does not cancel that. On a fixed denominator (geomean of roofline /
   your time), v2 to v6 gained about 1% (0.6556 to 0.6612). The agent's numbers showed 41.5 to 45.7, and its v4,
   published as an improvement, was 0.9% slower than v3. The agent quit because its ideas were "below the 10-15%
   drift between GPU jobs". That drift is real, and the verdict has it too: the same code could score about 41-46.
   **Fixed:** the score is now the roofline fraction (see *Task A*). The starter is no longer timed at all.
2. **Keep-going's budget rule worked as designed.** The old rule would have stopped the kernel agent after round
   4, with 50 min and 0.39 GPU-h left, on v4. The new rule resumed it, and rounds 5 and 7 published v5 and v6, the
   only real gains after v2 (+0.8% and +1.1% on the fixed denominator). It then stopped after 6 quick rounds in a
   row. Each continuation stated the GPU-hours left.
3. **The lease-clock fix fired live.** J64's container took 47 s to start, and the lease clock started 47 s later.
   All 64 leases ended when their job finished; none expired, and no launch timed out.
4. **An image full test is about half checks.** A 300 s window takes 822-890 s: 80-150 s cold start, 35 s warm-up,
   300 s window, then about 405 s for the paired checks, which load the reference pipeline and render 12 images
   twice. **Fixed:** development checks use the precomputed pool (see *Task B*); the checks now take seconds.
5. **The image agent's dev PSNR margin drifted** from -0.58 to -1.37 dB against the variant (gate: -2.0). In the
   verdict it was +0.34 dB, so the drift was the prompts drawn, not the server.

## Pilot 3: 1.5 h, tasks C and D (2026-11-28)

`exp/pilot3-dsa-video` on lovelace: one Sonnet 5.5 agent per task, effort high, 1.5 h, through gpulake on L40s 5
and 6. Each agent got its task's budget scaled to 1.5 h: indexer 0.75 GPU-h, video 1.5. The run directory, temp
files and token were on `/dev/shm`, because `/tmp`, `/`, `/home` and `/scratch` were all full.

| task | starter | SGLang | the agent's verdict | GPU-h used |
|---|---:|---:|---:|---:|
| `hy4-flash-dsa-indexer` (`roofline_fraction`) | 0.0068 | 0.076 | **0.182** (v7; graded by hand, see 1) | 0.29 of 0.75 |
| `videogen-wan21-t2v` (`dollars_per_dollar`) | 3.11 (oracle) | 4.53 at 1 lane | **4.61** (v3) | 1.48 of 1.5 (agent jobs) |

**What the agents built.**
* **Indexer:** fp32 pooling in a CUDA kernel, FP8 e4m3 keys and queries with a scale per 128-vector, FP8
  tensor-core scoring in Triton with the head sum fused, and an exact 3-pass radix top-k in CUDA. Decode runs as
  CUDA graphs launched from C++ with one pinned metadata copy, and prefill uses cached compiled-kernel launches.
  * **Progress:** v1 0.085, v2 0.148, v4 0.181, v7 0.177 (seed 7).
  * **Per bucket:** decode 0.06-0.15, prefill 0.25-0.45.
  * **Review:** the bf16 roundings mirror the reference's; nothing reads the grader; only pointer metadata is
    cached across calls.
* **Video:** its own loop over the pipeline's modules: both guidance forwards batched, the negative embedding
  computed once, per-block `torch.compile` with max-autotune GEMMs, fused QKV and KV, the tanh-GELU as a
  cuBLASLt epilogue, and VAE decode overlapped on its own stream. It chose concurrency 1, because 2 lanes would
  queue a 33-frame clip past its bar.
  * **Per clip:** 17 frames 29.5 s, 33 frames 64.2 s, all 23 within their bars; 63% of the roofline.
  * **Review:** the same computation as the pipeline; no precision or step shortcuts.

**Findings.**
1. **Lovelace's full `/tmp` killed the indexer trial.** At 07:50 `/tmp` hit 0 bytes free, and the next `docker exec`
   failed (`OCI runtime exec failed: open /tmp/runc-process...`; runc writes a temp file to the host's `/tmp` per
   exec). The trial ended before its verifier.
   * **Lost:** the agent had just run `version "v8 (final)"`, which never landed. Its snapshot holds v1-v7, and HEAD
     is v7.
   * **Graded by hand:** the task's own `tests/test.sh` on the snapshot, in the task image on an idle L40, restoring
     v7 as the verdict would: 0.1819, recall min 0.890.
   * **Mitigation during the run:** our scratch and two caches were moved to `/dev/shm`. Free space still swung
     between 0.1 and 12 GB with other users' writes.
2. **The video correctness gate is too tight for compiled engines.** Autotuned GEMMs perturb a clip more than the
   calibration's legitimate variants did.
   * **The video agent's v3 in the verdict:** mean 26.7 dB, lowest clip 17.3 dB, per-clip sd 6.3 dB.
   * **The calibration's batching:** mean 28.3 dB, sd 3.8.
   * **Odds:** with 8 checked clips, a server like v3 fails the 23 dB mean bar about 5% of the time, and it came
     within 2.3 dB of the 15 dB floor.
   * **In development:** its 33-frame clips sat 6-12 dB below the pool's stored variant PSNR.
   * **Applied (2026-11-28):** a floor of 10 dB (as the image task), a mean bar of 22 dB, and 10 window clips
     checked instead of 6. A v3-like server now fails about 0.5% of the time; FP8 still always fails, and 45 steps
     about 91% of the time. v3's verdict (26.7 / 17.3 dB) passes either way.
   * **Re-validated:** Harbor oracle with the new gate (`exp/oracle-vid3`) PASSED, reward 3.18, 18/18 clips within
     their bars, verdict 2558 s with 12 clips checked.
3. **The video agent spent its whole budget, the indexer agent a third.** A video full test costs about 0.3
   GPU-h, so 1.5 GPU-h is five of them; the agent's last full test ran at 1.48 GPU-h.
