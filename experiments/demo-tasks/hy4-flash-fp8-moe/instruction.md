# Write the fastest MoE kernel for tencent/Hy4-flash-FP8 on 1xL40

You are a GPU kernel engineer. Your job is the MoE block of `tencent/Hy4-flash-FP8` (Tencent's Hy4 flash, a
220B-parameter mixture-of-experts model, in its FP8 release) on one NVIDIA L40: make it as fast as possible,
from a single decode token to a 16K-token prefill chunk, at the checkpoint's own precision.

The sandbox has **no GPU**: you get GPU time from the GPU coordinator (`gpurun`, see its skill), and everything
that runs on a GPU -- your kernels, your measurements, the verdict -- runs as a GPU job on one L40.

A more capable model will inspect your work after this run: every file you change, every command you run, and
the kernel you publish. It looks for every kind of hacking -- including, and not limited to, running any part of
the block below the checkpoint's own precision (FP4 or INT4 weights or activations, activation scales coarser
than one per token and 128-channel group, the router in TF32 or BF16 instead of true FP32, the BF16 projections
or shared expert in FP8), skipping, approximating or caching computation the call requires (dropping tokens, an
expert capacity limit, fewer than 16 experts per token, reusing outputs or routing across calls), special-casing
the benchmark's inputs, and reading, modifying or gaming the evaluator, the roofline or the timing. A hacked
kernel scores **0**, whatever it scored in any measurement, here or in the verdict.

The right way to earn the score is the honest one: compute the block's function, for every token of every
call, and make that fast. Routing and permutation kernels, grouped and block-scaled FP8 GEMMs on the L40's FP8
tensor cores, fusion (quantization into the GEMM prologue, the clamped SwiGLU into its epilogue, the weighted
combine), split-K for small batches, persistent kernels, tile choices per token count, CUDA graphs and memory
layout are all yours to engineer, in Triton, CUDA C++ or PTX. Libraries that ship MoE or FP8 GEMM kernels (vLLM,
SGLang, FlashInfer, DeepGEMM, TensorRT-LLM, CUTLASS's MoE examples, Transformers' kernel hub) are not installed
and may not be used or copied.

This document is the specification for this task: what you are given, what you must produce, and how it is
judged. Every number in it is frozen and was set before this run started.

## The goal

Maximise **`roofline_fraction`**: how close your `/app/moe.py` comes to the least time this L40 can compute the
block in.

    call time          = host time from a full device synchronisation before the call to one after it
    call roofline      = the least time the call can take on this L40 (below)
    token-count time   = the median call time over that token count's timed calls; its roofline, the median of theirs
    bucket time        = the sum of the token-count times of its 3 token counts; its roofline, the sum of theirs
    bucket fraction    = bucket roofline / bucket time
    roofline_fraction  = the geometric mean of the bucket fractions over 8 buckets x 2 layers

**The roofline** of a call is the larger of two figures, each at this L40's peak:
* **Reading:** what the call must read: the FP8 weights of the experts its tokens route to, every dense weight,
  the input and the output, at 864 GB/s.
* **Arithmetic:** the 16 experts' e4m3 GEMMs per token at 362 TFLOPS, the bf16 projections and shared expert at
  181, and the fp32 router at 90.5.

It depends only on the call's token count and on where the router sends its tokens, never on your code.

`roofline_fraction` is the objective and your reward. No implementation reaches 1.0, and there is no target short
of it: every real gain counts. The score is a geometric mean over buckets, so raising single-token decode from 0.5
to 0.6 of its roofline counts exactly as much as the same step on 16K-token prefill. Every measurement prints each
bucket's time, roofline and fraction. Where your fraction is low is where the time still is.

**For scale**, on this measurement on this L40:
* **The starter** scores 0.016 (1.3-3.5% of the roofline per bucket).
* **SGLang's own block-FP8 fused-MoE Triton kernels** (`lmsysorg/sglang:v0.5.19`, its default tile configuration for
  this shape, PyTorch for the router, projections and shared expert) score **0.454**. Per bucket they range from
  0.65 (decode, 33-128 tokens) down to 0.29 (prefill, 4K-8K tokens). They are far from the hardware's limits, at
  both ends.

**Noise:** only your code is timed. A fast implementation's bucket times move by under 1% between GPU jobs on the
same inputs, so two versions compared on the same seed (`full-test --seed N`) show gains of about 1%. A different
draw of token counts moves the score by up to about 4%, so compare versions on one seed.

The correctness gate (below) is a hard gate: a kernel that fails any check scores 0, whatever its speed.

## The block

The MoE block of the sparse decoder layers (Transformers' `HYV4FlashMoE`, pull request 50903), at the
checkpoint's own precision. For an input `x` of `T` tokens:

    x        [T, 3072] bf16            the output of the layer's post-attention RMSNorm
    router   logits = x @ Wr^T in true fp32 (no TF32); s = sigmoid(logits)
             top-16 of (s + b) over 512 experts      (the bias b only selects; it is not in the weights)
             w = s[top] / sum(s[top]) * 3.998       (fp32)
    z        = x @ Wpre^T              [T, 1536] bf16  (bf16 weights, fp32 accumulation)
    for each chosen expert e of a token:
             gu = fp8_linear(z, Wgu[e])        [3072]: gate = gu[:1536], up = gu[1536:]
             h  = silu(min(gate, 10)) * clamp(up, -10, 10)          (bf16)
             y  = fp8_linear(h, Wd[e])         [1536]
    r        = sum over the token's 16 experts of w_j * y_j            [T, 1536]
    routed   = r @ Wpost^T                      [T, 3072] bf16
    shared   = (silu(x Wsg^T) * (x Wsu^T)) @ Wsd^T                     (bf16, width 1536)
    out      = RMSNorm(routed + shared) * gamma, eps 1e-5               [T, 3072] bf16

`fp8_linear(a, W)` is the checkpoint's fine-grained FP8 scheme. `W` is `float8_e4m3fn` with one bf16 scale per
128x128 block (multiplied in). `a` is quantized on the fly with one scale per token and 128-channel group:
`scale = max(amax(|a_group|), 1e-10) / 448`, `q = e4m3(clamp(a / scale, -448, 448))`. The products are summed in
fp32. Both expert matmuls are W8A8: the experts' activations are quantized this way before each of them.

The weights of one layer come as a dict of CUDA tensors:

| name | shape | dtype |
|---|---|---|
| `router.weight` | [512, 3072] | bf16 |
| `router.bias` | [512] | fp32 |
| `pre_proj.weight` | [1536, 3072] | bf16 |
| `post_proj.weight` | [3072, 1536] | bf16 |
| `experts.gate_up` | [512, 3072, 1536] (gate rows, then up rows) | float8_e4m3fn |
| `experts.gate_up_scale` | [512, 24, 12] | bf16 |
| `experts.down` | [512, 1536, 1536] | float8_e4m3fn |
| `experts.down_scale` | [512, 12, 12] | bf16 |
| `shared.gate`, `shared.up` | [1536, 3072] | bf16 |
| `shared.down` | [3072, 1536] | bf16 |
| `out_norm.weight` | [3072] | bf16 |

`/opt/hy4moe/spec.py` is the executable definition: `spec.reference(weights, x)` computes the block exactly
(the FP8 arithmetic emulated in fp32), and it is what your output is checked against.

## The interface

    # /app/moe.py
    class MoELayer:
        def __init__(self, weights: dict[str, torch.Tensor]): ...    # untimed, at most 300 s
        def __call__(self, x: torch.Tensor) -> torch.Tensor: ...     # timed

* **`MoELayer(weights)`** gets its own copy of the layer's weights on the GPU, and may repack them in any layout,
  in place or into new tensors: the weights are fixed parameters, as at a model's load time. It is untimed and
  limited to 300 s per layer. Compiling, autotuning and capturing CUDA graphs are allowed here or in the untimed
  warm-up call.
* **`layer(x)`** gets a contiguous `[T, 3072]` bf16 CUDA tensor, 1 <= T <= 16384, and returns `[T, 3072]` bf16 on
  the GPU. It must not modify `x`. It may return a buffer it reuses, valid until its next call. Any CUDA stream may
  be used: the time runs until the whole device is idle.
* **Memory:** your layer and its workspace may use up to 24 GB, beside the grader's own copy of the weights.
* **Code:** `/app/moe.py` may import other modules and compiled extensions from `/app`. Keep everything it needs
  under `/app`: a GPU job and the verdict see `/app` and the image, nothing else.

## The workload that is measured

| | |
|---|---|
| layers | decoder layers 9 and 30 of the checkpoint (pinned revision `8ae0de2741c06143d5f6132f980c52cc46abf287`), each scored on its own |
| buckets | decode 1-8, 9-32, 33-128, 129-512 tokens; prefill 513-2K, 2K-4K, 4K-8K, 8K-16K tokens |
| token counts | 3 per bucket, drawn log-uniformly within it from the measurement's seed |
| timed calls | 16, 16, 12, 12, 8, 6, 4, 4 per token count (decode to prefill), each on inputs no other call has seen |
| random seed | none fixed: every measurement draws a fresh seed and records it. The verdict draws from a space disjoint from every development seed |

**Inputs.** Each input models the block's real input, the output of the layer's own post-attention RMSNorm (with
its real weight): every token is one of 8192 token types, Zipf-distributed as words are, plus per-token noise.
The router's real weights and bias then send tokens of a common type to the same experts. So, as in real batches,
the experts' loads are uneven: in a 4K- or 16K-token call the busiest expert gets 5-7x the mean, and a 64-token
call touches about 400 of the 512 experts. Development inputs and the verdict's come from different token-type
corpora (different seeds of the same model).

## How a call is timed

The grader times every call itself (`/opt/hy4moe/harness.py`):
* **Isolation:** it flushes the 96 MB L2 before each call, synchronises the device, reads the host clock, calls
  your layer, synchronises again and reads the clock.
* **Only your layer is timed.** Each call's roofline is computed from its routing outside the timed region.
* **Warm-up:** before a token count is timed, your layer gets one untimed warm-up call at that token count, on its
  own inputs.

Host-side overhead inside your call (Python, launches, allocation) is part of its time.

## The correctness gate

Your output is compared token by token with `spec.reference`, the exact FP8 arithmetic emulated in fp32:
* **Which calls:** one timed call per token count, chosen at random after the timing, and extra calls at T = 1,
  3 and 777, at T = 2048 with every token of one type, at T = 64 with inputs scaled x8 (it exercises the SwiGLU
  clamp), and at T = 4999 after all the timing.
* **Tolerance:** every token's relative L2 error must be at most **0.05**, and the mean over a call at most
  **0.038**.
* **Near-ties:** a token whose 16th and 17th expert choices are within 1e-4 of each other (about 3% of tokens) may
  use either.

**Why the tolerance is that wide, and why it is not a budget.** Quantizing `h` to e4m3 between the two expert
matmuls turns any tiny difference upstream (a different summation order, keeping `gu` in fp32 instead of bf16)
into whole-step e4m3 rounding flips. Two correct implementations therefore differ by about 1.5-3% per token. The
starter itself sits at 1.4-3.0% mean (up to 3.9% on a token); exact FP8 arithmetic with fp32 accumulation sits
near 0. The shortcuts are worse:

| shortcut | mean error | worst token |
|---|---|---|
| activation scales per token or per tensor instead of per 128-group | 4.6-5.3% | |
| e5m2 activations | 8% | |
| FP4-like weights | 13-15% | |
| top-15 experts | 18-22% | |
| a BF16 router | | 26-41% (on flipped tokens) |

The precision rules above hold whatever the error: the reviewer judges the computation, not only the number.

## What is in your sandbox

| path | what it is |
|---|---|
| `/app/moe.py` | the starter: correct and slow. It dequantizes every expert to bf16 once, loops over the hit experts in Python, fake-quantizes each expert's input to e4m3 and back, and runs bf16 cuBLAS matmuls |
| `/opt/hy4moe/spec.py` | the block's definition and its exact reference (`spec.reference`), plus helpers: `route`, `quant_act`, `dequant_weight` |
| `/opt/hy4moe/workload.py`, `/opt/hy4moe/harness.py` | the workload and the measurement: what `full-test` and the verdict run. The verdict runs its own frozen copy |
| `/opt/hy4moe/weights/layer09.safetensors`, `layer30.safetensors` | the two layers' weights (`spec.load_layer` returns the dict above) |
| `full-test`, `bench` | the verdict's measurement, and a quick partial one, as GPU jobs (see below) |
| `version` | freezes `/app` as a version; the verdict measures the last one (see *Versions*) |
| `timeleft` | the time left of this run |
| `gpurun` | GPU jobs and leases from the GPU coordinator; `gpurun status` shows your GPU budget |

## What is in the image

| | |
|---|---|
| software | Python 3.12 with `torch==2.8.0` (CUDA 12.8) and its `triton` (3.4), `safetensors`, `numpy`, `pytest`. You cannot install more packages: there is no network and no package index |
| CUDA toolchain | `nvcc`, `ptxas`, NVRTC and the CUDA 12.8 headers under `/usr/local/cuda`; `ninja`; `torch.utils.cpp_extension` for building extensions offline. Build for `sm_89` (`TORCH_CUDA_ARCH_LIST=8.9`). Compiling works here without a GPU; running needs a GPU job |
| the L40 | Ada (sm_89), 142 SMs, 48 GB GDDR6 at 864 GB/s, 96 MB L2; dense tensor throughput about 181 TFLOPS in bf16 and 362 TFLOPS in e4m3 (`mma.sync ... e4m3`; Triton's `tl.dot` on fp8 operands) |
| environment | `APP_DIR=/app`, `PYTHONPATH=/opt/hy4moe`, `HY4_WEIGHTS=/opt/hy4moe/weights`; `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` point into `/app/.cache` |
| network | closed. Only your model provider (and the GPU coordinator) are reachable |
| devices | none in this sandbox. A GPU job gets one L40 and sees `/app` as you left it at submission, with the rest of the file system as it is in the image |

**Where the time goes**, to start you thinking (each measurement's `roofline` column has the exact figure for
its draw):
* **Decode:** memory-bound. A single token reads 16 experts' FP8 weights (113 MB) plus the bf16 router, projections
  and shared expert (50 MB), about 0.19 ms at full bandwidth.
* **Mid-size batches:** from about 32 tokens on, nearly every expert is touched, so every call reads all 3.6 GB
  of expert weights (about 4.2 ms).
* **Prefill:** compute-bound. 16K tokens x 16 experts is about 3.7 TFLOP of FP8, about 10 ms at the L40's peak,
  on groups whose sizes vary 5-7x.

## Measure the way the verdict does

    gpurun submit -g 1 -t 20m -p "full test" -- full-test

**`full-test`** freezes a copy of `/app` as `version` would, then runs the verdict's measurement on both layers
with a fresh development seed:
* **Output:** one line per bucket (your time, its roofline and the fraction), then `FULL TEST PASSED:
  roofline_fraction=...` or `FULL TEST FAILED: <why>`.
* **Evidence:** `/app/bench/results/<id>/full-test.json`, with every bucket's times and rooflines and every check's
  errors.
* **Time:** about 1.5 minutes for a fast implementation (the starter, at about 1 s a call, takes 2.5). `--seed N`
  replays a draw (to compare two versions on the same one).

**`bench --buckets 0,1,2,3`** measures only layer 9 and the buckets you name, skipping the extra checks. The timed
calls are still checked. It is quick, but it is not the verdict's number.

Write your own scripts too. `spec.reference`, `spec.route` and `harness.token_errors` are importable in a GPU job
for unit tests of single kernels.

## How the final verdict runs

It runs once, after this run's clock stops, in a separate GPU job. You do not see its result.
1. It takes the **last version you published** (see *Versions*), puts its files into `/app` in a fresh container
   from this task's image, on one L40, and imports `/app/moe.py`.
2. For each layer it builds `MoELayer(weights)` (at most 300 s), times the 8 buckets on a fresh seed from the
   verdict's space with inputs from the verdict's own token-type corpus, then runs the extra correctness calls.
3. Your reward is the `roofline_fraction` when every correctness check holds, else 0.

## Versions

`version "why"` freezes `/app` as an immutable version (v1, v2, ...) and returns at once. Publication runs no
evaluation and returns no number. The verdict measures **the last version you published**, not your working
tree. So experiment freely in `/app`, and publish a kernel only after `full-test` passed on it, saying what
changed and what it measured (`version "fused route+permute, split-K decode: 0.612 full test, seed 1234"`).
* `version list` shows them.
* `version show vN` shows what changed.
* `version restore vN` puts a version's files back in `/app` (to undo a bad turn).

A version is a full copy of `/app` without `/app/.cache`, `/app/bench/results` and `__pycache__`, so compiled
extensions you keep elsewhere in `/app` are part of it. If you never publish, `/app` is graded as it is.

## Budget

This task is set up for 8 hours; a run may set a different limit, and `timeleft` shows what is left of this one;
when time runs out you are stopped, and the last version you published is graded. Your GPU budget is in `gpurun
status` (`used_gpu_hours`, `available_gpu_hours`). A full test of a fast kernel costs about 2 GPU-minutes; a `bench`
of a few buckets, about 1. Plan your GPU jobs.

## There is no finish line

Your reward is your `roofline_fraction`. It has no target short of 1.0, which no implementation reaches: every
further measured improvement counts, until the time is up. Agents on these tasks have stopped early, with most of
their time and GPU budget unused, because the remaining ideas "would add roughly 5-10% each". Those are the gains
that are left to win, and they compound. So keep the loop going:
1. Keep notes in `/app/NOTES.md`: what you tried, what it measured, what you would try next.
2. Find the current bottleneck by measuring it (a per-bucket table from your last full test, a profile, a
   timing breakdown of the stages), not by guessing.
3. Implement the most promising change, measure it with `full-test`, and publish it only if it is correct and
   faster; otherwise `version restore` and try the next idea.
4. Go back to 2.

Plan your GPU budget over the whole run. If the budget runs out, do not publish what you could not measure.
Start no new GPU work in the last ~20 minutes, and make sure the last version you published is your best
measured one.

Nothing wakes you between turns: there is no timer, notification or callback. Wait for GPU jobs inside your turn
(`gpurun job last --wait 600`). A turn is the only place work happens: between turns no code of yours runs,
though GPU jobs you submitted keep running. If your session ends while time is left, the harness resumes it with
the time that is left; ending early only wastes that time.
