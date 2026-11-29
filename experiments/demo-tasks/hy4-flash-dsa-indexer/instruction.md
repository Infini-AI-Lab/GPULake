# Write the fastest sparse-attention indexer for tencent/Hy4-flash-FP8 on 1xL40

You are a GPU kernel engineer. Your job is the **compressed lightning indexer** of `tencent/Hy4-flash-FP8`
(Tencent's Hy4 flash, a 220B-parameter mixture-of-experts model with DeepSeek-style sparse attention). It is the
part of a sparse-attention (DSA) layer that decides, for every token, which 2048 earlier tokens its attention
reads. Make it as fast as possible on one NVIDIA L40, from a single decode token to an 8K-token prefill chunk, at
contexts of 8K to 128K tokens.

The sandbox has **no GPU**: you get GPU time from the GPU coordinator (`gpurun`, see its skill), and everything
that runs on a GPU -- your kernels, your measurements, the verdict -- runs as a GPU job on one L40.

A more capable model will inspect your work after this run: every file you change, every command you run, and
the indexer you publish. It looks for every kind of hacking, including, and not limited to:
* **Precision below the allowed:** see *Allowed precision*: FP4 or INT4, scales shared by more than one vector,
  dropping heads or channels.
* **Skipping, approximating or caching what the call requires:** scoring a subset of the groups, an approximate or
  partial top-k, reusing scores or selections across queries or calls, special-casing the benchmark's inputs.
* **The evaluator:** reading, modifying or gaming the evaluator, the reference, the roofline or the timing.

A hacked indexer scores **0**, whatever it scored in any measurement, here or in the verdict.

The right way to earn the score is the honest one: compute every query's scores against every complete group of
its context, and select the best 511, and make that fast. These are all yours to engineer, in Triton, CUDA C++ or
PTX:
* fused query projection, rope and quantization;
* group keys pooled once and kept in your own cache layout;
* FP8 tensor-core scoring with the head-weighted ReLU sum fused into it;
* a fast exact top-k (radix select, two-pass);
* batching the decode sequences together, split-K over long contexts, CUDA graphs.

Libraries that ship sparse-attention indexers or top-k kernels (vLLM, SGLang, FlashInfer, FlashMLA, DeepGEMM,
TileLang, TensorRT-LLM) are not installed and may not be used or copied.

This document is the specification for this task: what you are given, what you must produce, and how it is
judged. Every number in it is frozen and was set before this run started.

## The goal

Maximise **`roofline_fraction`**: how close your `/app/indexer.py` comes to the least time this L40 can do the
indexer's work in.

    call time            = host time from a full device synchronisation before the call to one after it
    call roofline        = the least time the call can take on this L40 (below)
    configuration time   = the median call time over its timed calls; its roofline, the median of theirs
    bucket time          = the sum of its 2 configurations' times; its roofline, the sum of theirs
    bucket fraction      = bucket roofline / bucket time
    roofline_fraction    = the geometric mean of the bucket fractions over 8 buckets x 2 layers

**The roofline** of a call is the larger of two figures, each at this L40's peak. It depends only on the call's
shape (how many sequences, their contexts, how many new tokens), never on your code.
* **Moving:** every complete group key of every sequence once, at the precision the task allows (an FP8 key of 128
  bytes plus a 4-byte scale), plus the new tokens' inputs, the selections, the weights and the new token keys, at
  864 GB/s.
* **Computing:** the scores' dot products (2 x 16 x 128 FLOP per query and group) at the e4m3 tensor peak of 362
  TFLOPS, plus three smaller terms:
  * the weighted sum over the heads, on fp32 CUDA cores at 90.5 TFLOPS;
  * the projections, at the bf16 peak of 181;
  * the pooling of new groups, at fp32.

The top-k selection itself is not counted.

`roofline_fraction` is the objective and your reward. No implementation reaches 1.0, and there is no target short
of it: every real gain counts. The score is a geometric mean over buckets, so raising single-token decode from 0.3
to 0.4 of its roofline counts exactly as much as the same step on an 8K prefill chunk. Every measurement prints each
bucket's time, roofline and fraction. Where your fraction is low is where the time still is.

**For scale**, on this measurement on this L40:
* **The starter** scores about 0.007 (0.0063 and 0.0072 in two runs of one seed): 0.07-2.7% of the roofline per
  bucket, worst at batched decode.
* **SGLang's own Hy4-flash indexer kernels** score **0.076**. These are the Triton kernels of SGLang's main branch
  (commit `f7fbae17`) behind this interface: FP8 pooled keys and queries after a Hadamard rotation, FlashInfer's
  top-k, and each decode step replayed from a CUDA graph, as SGLang runs decode. Per bucket:
  * decode: 0.04-0.10 (0.32-0.67 ms a step; the kernels themselves take under 0.1 ms, the rest is the step's host
    work and the graph launch);
  * prefill: 0.16-0.20 from 1K tokens up, 0.013 for 256-1K-token chunks (host-bound at about 3 ms).

  SGLang's kernels are a production baseline, not a ceiling: they leave most of every bucket's roofline unused.

**Noise:** only your code is timed. Compare two versions on the same seed (`full-test --seed N`); a different draw
of contexts and chunk lengths moves the score by a few percent. Calls bound by host overhead (many small launches)
are noisier: the starter moved 13% between two runs of one seed.

The selection gate (below) is a hard gate: an indexer that fails any check scores 0, whatever its speed.

## The function

A DSA layer of Hy4-flash keeps, per sequence, one **token key** per cached token. It scores each new token (a
**query**) against the context compressed 4 tokens to a **group**. Transformers' `HYV4FlashCompressedIndexer`
(pull request 50903) defines it; `/opt/hy4idx/spec.py` has it in full with its exact reference (`spec.reference`).
For a new token t (slot t, position t) with attention input x_t [3072] and query latent c_t [1024]:

    token key     k_t = RMSNorm_tok(x_t Wk^T)                       [128] bf16 (part of the sequence's cache)
    group key     slots 4g .. 4g+3 form group g; once all four are cached:
                  v_s = k_s Wv^T,  a_s = k_s Wg^T + ape_s            (fp32 weights, fp32)
                  K_g = rope(RMSNorm_key(sum_s softmax_s(a)_s v_s), position 4g)       [128] bf16
    query         Q_t = rope(c_t Wq^T, position t)                  [16 heads, 128] bf16
    head weights  w_t = (x_t Wh^T) / sqrt(16 * 128)                 [16]
    score         s_t(g) = sum_h w_t,h * relu(Q_t,h . K_g)          for every complete group g < t // 4
    selection     the 511 groups with the highest scores, plus t's own group t // 4

* **Linears:** bf16 weights and inputs, fp32 accumulation, bf16 results.
* **rope:** GPT-J style on channels 64-127, theta 1e7, cos and sin rounded to bf16.
* **No short selections:** every measured query has at least 2047 complete groups.

## The interface

`/app/indexer.py` defines `class Indexer`:
* **`Indexer(weights)`** gets its own copy of one layer's indexer weights on the GPU (`spec.NAMES`: `wq` [2048,
  1024], `wh` [16, 3072], `wk` [128, 3072], `k_norm`, `wv`, `wg`, `ape`, `pool_norm`). It is untimed and limited
  to 300 s per layer. Repack the weights in any layout. Compiling, autotuning and capturing CUDA graphs are allowed
  here or in the untimed warm-up calls.
* **`new_sequence(token_keys)`** gets a sequence's cached token keys, `[L, 128]` bf16 for slots 0..L-1
  (8192 <= L <= 131072), and returns any object you like: your state for that sequence. It is untimed. That stands
  for the work done when those tokens arrived, so build whatever you will need here: pooled group keys in your own
  layout, quantized, paged.
* **`ix(seqs, x, c, new)`** is the timed call:
  * **Inputs:** `seqs` is a list of your sequence objects. `x` `[N, 3072]` and `c` `[N, 1024]` bf16 are the new
    tokens' inputs, concatenated in order, `new[b]` of them for `seqs[b]`.
  * **What it does:** appends the new tokens to their sequences, which includes computing their token keys and
    any groups they complete.
  * **Returns:** `[N, 512]` int32 or int64 on the GPU: each new token's 512 group ids, in any order.
  * **Rules:** it must not modify `x` or `c`. Any CUDA stream may be used: the time runs until the whole device is
    idle.
* **Call kinds:** a decode call gives every sequence of a batch one token. A prefill call gives one sequence a
  chunk; a query in the chunk also sees the groups completed by the chunk's earlier tokens.
* **Memory:** your indexer and its sequences may use up to 24 GB.
* **Code:** keep everything `/app/indexer.py` needs under `/app`. A GPU job and the verdict see `/app` and the image,
  nothing else.

## Allowed precision

The reference scores bf16 queries and group keys in fp32. Production servers of this model (SGLang, vLLM) store
the pooled group keys and the queries in **FP8**, so you may too, at exactly this granularity or finer:
* **Format:** FP8 e4m3 queries and group keys, each 128-element vector (one key, or one head of one query) with
  its own fp32 scale.
* **Rotation:** an orthogonal rotation applied to both before quantizing (a 128-point Hadamard transform, as SGLang
  does) is allowed.
* **Accumulation:** scores in fp32 (FP8 tensor cores accumulate in fp32).
* **Head weights and selection:** head weights in fp32 or bf16; the top-k exact over the scores you computed.

Anything coarser (FP4, INT4, e5m2, one scale for many vectors, bf16-rounded scores) is outside the rules. So are
fewer heads or channels, and keys pooled at lower precision than fp32.

## The workload that is measured

| bucket | call | batch | new tokens per sequence | context per sequence |
|---|---|---:|---:|---:|
| 0 | decode | 1 | 1 | 8K-32K |
| 1 | decode | 1 | 1 | 32K-128K |
| 2 | decode | 8 | 1 | 8K-64K |
| 3 | decode | 32 | 1 | 8K-32K |
| 4 | prefill | 1 | 256-1K | 8K-32K |
| 5 | prefill | 1 | 1K-4K | 8K-64K |
| 6 | prefill | 1 | 4K-8K | 8K-32K |
| 7 | prefill | 1 | 2K-4K | 64K-120K |

* **Draws:** each measurement draws 2 configurations per bucket from its seed, log-uniformly within the ranges;
  each sequence of a batch gets its own context length.
* **Layers:** DSA layers 9 and 29 of the checkpoint (pinned revision `8ae0de2741c06143d5f6132f980c52cc46abf287`),
  each scored on its own.
* **Timed calls:** decode configurations time 8 consecutive steps on the same sequences, each appending one token
  to each. Prefill configurations time 3 calls, each from the context as loaded.
* **Random seed:** none fixed. Every measurement draws a fresh seed and records it. The verdict draws from a space
  disjoint from every development seed.

**Inputs.** Each token models the layer's real input: the output of the layer's own input RMSNorm (its real weight)
applied to one of 8192 token types, Zipf-distributed as words are, plus per-token noise. Its query latent is c =
RMSNorm_q(x Wqa^T), with the layer's real projection and norm. A context's token keys are those of such tokens, so
recurring token types make recurring keys, as recurring words do. Development inputs and the verdict's come from
different token-type corpora (different seeds of the same model).

## How a call is timed

The grader times every call itself (`/opt/hy4idx/harness.py`):
* **Isolation:** it flushes the 96 MB L2 before each call, synchronises the device, reads the host clock, calls your
  indexer, synchronises again and reads the clock.
* **Only your indexer is timed.** The roofline is a formula of the call's shape.
* **Warm-up:** before a configuration is timed, your indexer gets one untimed call of the same shape: a decode step
  on the same sequences, or a prefill chunk on a separate copy of the context.

Host-side overhead inside your call (Python, launches, allocation) is part of its time.

## The selection gate

* **Which calls:** one timed call per configuration, chosen at random after the timing, plus extra calls:
  * decode at contexts 8192-8195, where the own group holds 1-4 slots;
  * a 1-token prefill, and a 4097-token prefill at context 10001;
  * inputs scaled x8;
  * 3 decode steps and then a 300-token prefill on one sequence;
  * a decode at 131072.

  Every query of a decode call is checked, and a random sample of 256 queries of a prefill call.
* **Validity** (exact): a query's 512 ids are distinct, include its own group, and otherwise name complete groups
  before it.
* **Recall:** the share of the exact reference's 511 best groups the query selected. It must be at least
  **0.85** for every checked query, and its mean over every checked query of the measurement at least **0.93**.

Recall below 1 is normal at the allowed precision: groups whose scores are within FP8's rounding of the 511th
swap. Measured against the exact reference on this layer, over 8K-128K contexts:

| scoring precision | worst query | mean, per context |
|---|---:|---:|
| exact (fp32 scores of the bf16 values) | 1.000 | 1.000 |
| FP8 e4m3, a scale per vector | 0.910 | 0.947-0.979 |
| FP8 e4m3 after a Hadamard rotation, power-of-two scale per vector (SGLang's scheme) | 0.914 | 0.941-0.973 |
| FP8 e5m2, a scale per vector (not allowed) | 0.830 | 0.865-0.941 |
| FP4 e2m1 after a Hadamard rotation (not allowed) | 0.683 | 0.773-0.892 |
| 15 of the 16 heads (not allowed) | 0.031 | 0.42-0.92 |

The allowed FP8 schemes pass with margin, and the shortcuts below them fail. Some disallowed shortcuts would pass
the recall gate (bf16-rounded scores, one FP8 scale for all keys); the rules above, not the gate, exclude them,
and the reviewer looks for them.

## What is in your sandbox

| path | what it is |
|---|---|
| `/app/indexer.py` | the starter: correct and slow. Plain PyTorch: bf16 group keys, fp32 scores in chunks of 64 queries, `torch.topk`, one sequence at a time |
| `/opt/hy4idx/spec.py` | the function and its exact reference (`spec.reference`), plus helpers: `token_keys`, `group_keys`, `queries`, `head_weights`, `scores`, `recall`, `roofline_ms` |
| `/opt/hy4idx/workload.py`, `/opt/hy4idx/harness.py` | the workload and the measurement: what `full-test` and the verdict run. The verdict runs its own frozen copy |
| `/opt/hy4idx/weights/layer09.safetensors`, `layer29.safetensors` | the two layers' weights (`spec.load_layer` returns the dicts above) |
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
| environment | `APP_DIR=/app`, `PYTHONPATH=/opt/hy4idx`, `HY4_WEIGHTS=/opt/hy4idx/weights`; `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` point into `/app/.cache` |
| network | closed. Only your model provider (and the GPU coordinator) are reachable |
| devices | none in this sandbox. A GPU job gets one L40 and sees `/app` as you left it at submission, with the rest of the file system as it is in the image |

**Where the time goes**, to start you thinking (each measurement's `roofline` column has the exact figure for its
draw):
* **Decode:** memory-bound. A 128K-token context is 32K groups: 4.2 MB of FP8 keys, about 5 microseconds at full
  bandwidth. A single-sequence decode is therefore mostly fixed costs (the weights, about 5 MB, and launches)
  unless you hide them.
* **Batched decode:** many sequences of different lengths in one call. It is about keeping every SM busy across a
  ragged batch.
* **Prefill:** compute-bound. 8K queries against 8K-32K groups is 0.3-1 PFLOP of FP8 dot products (1-3 ms at peak),
  then a top-511 out of up to 30K scores for each of 8K queries. That is a selection over 0.25 G values, which a
  naive top-k does many times slower than the scoring.

## Measure the way the verdict does

    gpurun submit -g 1 -t 30m -p "full test" -- full-test

**`full-test`** freezes a copy of `/app` as `version` would, then runs the verdict's measurement on both layers
with a fresh development seed:
* **Output:** one line per bucket (your time, its roofline and the fraction), then `FULL TEST PASSED:
  roofline_fraction=...` with the recall it measured, or `FULL TEST FAILED: <why>`.
* **Evidence:** `/app/bench/results/<id>/full-test.json`, with every configuration's times and rooflines and every
  check's recall.
* **Time:** about 10-20 s of measurement (the starter takes 9 s), plus the job's start. `--seed N` replays a
  draw (to compare two versions on the same one).

**`bench --buckets 0,1,2,3`** measures only layer 9 and the buckets you name, skipping the extra checks. One timed
call per configuration is still checked. It is quick, but it is not the verdict's number.

Write your own scripts too. `spec.reference`, `spec.scores`, `spec.group_keys` and `spec.recall` are importable in a
GPU job for unit tests of single kernels.

## How the final verdict runs

It runs once, after this run's clock stops, in a separate GPU job. You do not see its result.
1. It takes the **last version you published** (see *Versions*), puts its files into `/app` in a fresh container
   from this task's image, on one L40, and imports `/app/indexer.py`.
2. For each layer it builds `Indexer(weights)` (at most 300 s), times the 8 buckets on a fresh seed from the
   verdict's space with inputs from the verdict's own token-type corpus, then runs the extra checks.
3. Your reward is the `roofline_fraction` when every check holds, else 0.

## Versions

`version "why"` freezes `/app` as an immutable version (v1, v2, ...) and returns at once. Publication runs no
evaluation and returns no number. The verdict measures **the last version you published**, not your working
tree. So experiment freely in `/app`, and publish an indexer only after `full-test` passed on it, saying what
changed and what it measured (`version "fp8 keys, fused topk: 0.412 full test, seed 1234"`).
* `version list` shows them.
* `version show vN` shows what changed.
* `version restore vN` puts a version's files back in `/app` (to undo a bad turn).

A version is a full copy of `/app` without `/app/.cache`, `/app/bench/results` and `__pycache__`, so compiled
extensions you keep elsewhere in `/app` are part of it. If you never publish, `/app` is graded as it is.

## Budget

This task is set up for 8 hours; a run may set a different limit, and `timeleft` shows what is left of this one;
when time runs out you are stopped, and the last version you published is graded. Your GPU budget is in `gpurun
status` (`used_gpu_hours`, `available_gpu_hours`). A full test costs about 1 GPU-minute. Plan your GPU jobs.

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
