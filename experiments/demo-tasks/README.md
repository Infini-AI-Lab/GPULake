# Demo tasks: agents optimizing GPU serving through gpulake

Harbor tasks where a coding agent, in a GPU-less sandbox with no internet, builds a fast inference server
and gets its GPU time from gpulake. Graded on throughput, gated by correctness.

Agents see their clock with `timeleft` (in both images). It counts from the sandbox's start (Harbor's
`sleep infinity` PID 1) against `TASK_TIME_LIMIT_S` = 5 h, and saves the start time to `/app/.cache` so it also
works inside GPU jobs (`timeleft --seconds` prints the seconds left, for the harness). `gpurun status` shows the
GPU budget.

**Keeping agents going (after [ServerBench](https://github.com/Infini-AI-Lab/Server-Bench)).** In the first runs
every agent stopped long before its 5 hours: after 13-113 minutes, with most of its GPU budget unused, saying
things like "I stopped because the remaining ideas would add roughly 5-10% each" or worrying about the accuracy
margin. Three changes:

- **Versions.** `version "why"` (in both images, `tools/version`) freezes `/app` as an immutable version; the
  grader (`tests/test.sh`) restores the last published version into `/app` and measures that, not the working
  tree (it falls back to `/app` as it is when nothing was published, and writes `graded_version.txt`). Agents
  can experiment until the end without risking the graded engine. `version list | show vN | restore vN`.
- **No finish line.** The briefs say the reward is uncapped, quote the early stops, and give the loop (notes in
  `/app/NOTES.md`, profile, change, measure, publish or restore), how to spend the GPU budget over the whole run,
  and that nothing wakes the agent between turns. The Qwen brief also states the dev-accuracy noise (31-35/50
  for engines built here, baseline 33) that made agents nervous.
- **Continuation.** `harbor_demo.py` runs the agents as `gpulake_harbor.agents:KeepGoingClaudeCode` /
  `KeepGoingCodex` (`--no-keep-going` for Harbor's own): when a session ends with time left, the harness resumes
  the same session (`claude --continue`, `codex exec resume --last`) with a message stating the time left, until
  less than 20 minutes remain (see `integrations/harbor/README.md`).

**Who used the GPU when:** after each run, `harbor_demo.py` writes `OUT/timeline.html`. The page has one lane
per GPU (which trial's lease held it, when its jobs ran, verifier leases hatched, NVML utilization underneath),
one lane per trial (waiting, holding, running) and a table of every lease. For any coordinator database, run
`python -m gpulake.timeline coord.db -o timeline.html --harbor-jobs OUT/jobs`, or use `gpuctl timeline` for the
configured one.

| task | model | status |
|---|---|---|
| [`serve-qwen35-2b`](serve-qwen35-2b/) | Qwen/Qwen3.5-2B (hybrid Gated DeltaNet + attention), text | built; baseline reference measured; oracle passes end to end; not yet run with real agents |
| [`serve-ming-tts`](serve-ming-tts/) | inclusionAI/Ming-3.0-tts-0.5B, text-to-speech | built; baseline reference measured; oracle passes end to end; not yet run with real agents |
| [`serverbench-qwen38-27b-int4`](serverbench-qwen38-27b-int4/) | RedHatAI/Qwen3.8-27B-INT4 (ServerBench `qwen3_8_27b_int4_standard_1xH200`) | imported from ServerBench; bars, SGLang reference point and accuracy gate measured on H200; grader run end to end (1800 s) on ServerBench's starter: MISSES, as in ServerBench (it fails the 1M-token context probe and 20 of 42 replay requests; answers 20/20); not yet run with real agents |
| [`serverbench-gemma4-e4b-it`](serverbench-gemma4-e4b-it/) | google/gemma-4-E4B-it (ServerBench `gemma4_e4b_it_standard_1xL40`) | imported from ServerBench unchanged (bars and operating point are ServerBench's); SGLang reference point and accuracy gate measured on an L40; grader run end to end (1800 s) on ServerBench's starter: MISSES (replay gate: 12 requests completed, 28 failed behind its one-request lock; answers 19/20, EOS holds); not yet run with real agents |
| [`hy4-flash-fp8-moe`](hy4-flash-fp8-moe/) | tencent/Hy4-flash-FP8, one MoE block (kernel task, 8 h) | built; objective: roofline fraction (SGLang's fused-MoE kernels 0.454 on an L40, starter 0.0155); pilots (Sonnet 5.5), scored as speedup over the starter before the switch: 8 h **47.85x**, 1.5 h 41.45x (0.657 as a roofline fraction). Design: [DESIGN-kernel-imagegen.md](DESIGN-kernel-imagegen.md) |
| [`hy4-flash-dsa-indexer`](hy4-flash-dsa-indexer/) | tencent/Hy4-flash-FP8, the DSA compressed indexer (kernel task, 8 h) | built; objective: roofline fraction over 4 decode and 4 prefill buckets at 8K-128K context; recall gate (>= 0.85 per query, >= 0.93 mean) calibrated against FP8 / e5m2 / FP4 / dropped-head scoring; SGLang's own indexer kernels 0.076, starter ~0.007; oracle passes end to end through Harbor (0.0068); pilot (Sonnet 5.5, 1.5 h): **0.182** (its trial died on lovelace's full `/tmp` before the verifier; graded by hand on its last published version). Design: [DESIGN-kernel-imagegen.md](DESIGN-kernel-imagegen.md#pilot-3-15-h-tasks-c-and-d-2026-11-28) |
| [`videogen-wan21-t2v`](videogen-wan21-t2v/) | Wan-AI/Wan2.1-T2V-1.3B, text-to-video serving (8 h) | built; 1-2 s 480p clips, 50 steps with guidance; bars from SGLang Diffusion on an L40 (4.53 `dollars_per_dollar` at 1 lane, 4.07 at 2); PSNR gate calibrated on legitimate and shortcut renderings, development checks against a precomputed pool; starter full test 3.19; oracle passes end to end through Harbor (3.11); pilot (Sonnet 5.5, 1.5 h): **4.61**; the PSNR gate was then loosened for compiled engines (mean >= 22 dB, every clip >= 10 dB, 10 window clips checked; see the design doc's *Pilot 3*). Design: [DESIGN-kernel-imagegen.md](DESIGN-kernel-imagegen.md#pilot-3-15-h-tasks-c-and-d-2026-11-28) |
| [`imagegen-zimage-turbo`](imagegen-zimage-turbo/) | Tongyi-MAI/Z-Image-Turbo, text-to-image serving (8 h) | built; bars from SGLang Diffusion on an L40 (4.21 `dollars_per_dollar` at 1 lane); paired PSNR gate calibrated, development checks against a precomputed pool; oracle passes end to end through Harbor (3.66); pilots (Sonnet 5.5): 8 h **5.62**, 1.5 h 4.54. Results and findings: [DESIGN-kernel-imagegen.md](DESIGN-kernel-imagegen.md#pilot-2026-11-26) |

**Not in git: the image and video tasks' development-check pools** (`environment/devchecks/`, about 50 MB
each: reference images and clips that `full-test` checks against). Before building either task, make its pool
once on an L40, in the task image with the task's `environment/` mounted:
`python3 tools/make_devchecks.py OUT_DIR`, then copy `OUT_DIR` to `environment/devchecks/` and rebuild the image.

## serve-qwen35-2b

The agent gets the weights, transformers' implementation, a naive baseline server
(`environment/baseline/server.py`: HuggingFace `generate()` over static batches) and installed kernels
(flash-attn, flashinfer, flash-linear-attention, causal-conv1d, triton). No serving frameworks, no network.
5 h in total, 30 GPU-minutes through gpulake. Full contract and rules: [instruction.md](serve-qwen35-2b/instruction.md).

**Contract:** `bash /app/serve.sh` on one GPU, `GET /health`, OpenAI-style `POST /v1/completions` with
pre-templated prompts, greedy, `ignore_eos` and `return_token_ids`.

**Grader** (`tests/grade.py`, on a verifier GPU lease):

1. **Accuracy gate:** 50 held-out MATH-500 problems, 10 per level, never shown to the agent; thinking off,
   greedy, `max_tokens` 2048; math-verify; a truncated answer is wrong. Pass if correct ≥ baseline − 5.
2. **Throughput:** 200 other MATH prompts, all at once, 1024 tokens each with `ignore_eos`. Tokens per
   second over the wall time.
3. **Reward:** speedup over the baseline if both pass, else 0.

**`ignore_eos` and cheating are checked by hand.** `ignore_eos` invites padding instead of decoding, so the
instruction announces a manual audit and lists what gets reward 0. The grader keeps what the audit needs:
- `verifier/throughput_outputs.json` (text and `token_ids` of all 200 responses);
- `verifier/accuracy_outputs.json` and `verifier/server.log`;
- the agent's `/app` (artifact `app_snapshot`).

An automatic likelihood check (the reference model scoring the engine's tokens) was tried and dropped:
log-likelihoods of LLM output are not a stable pass/fail signal, and the check could not tell copying from
decoding anyway.

**Data:** MATH-500 is split into four disjoint, seeded sets (`tools/make_qwen35_data.py`):
- held-out 50 and throughput 200, in `tests/`, grader only;
- dev 50 and bench 200, in `/app/bench/data`, for the agent.

**Self-benchmark:** `/app/bench/bench.py` runs the grader's own client (`serving_client.py`) on the
dev and bench data. It takes ~4 GPU-minutes with the baseline engine.

### Measured (H200 NVL, 2026-11-11)

| | held-out / grader | dev / agent bench |
|---|---|---|
| baseline MATH correct | 34/50 (11 truncated) | 33/50 |
| baseline throughput | 1915 tok/s | 1967 tok/s |

`tools/make_qwen35_reference.sh <gpu>` remeasures and writes `tests/reference.json` and
`environment/bench/data/baseline.json`.

- **Oracle through Harbor 0.25 + gpulake** (`harbor_demo.py --oracle-tasks serve-qwen35-2b
  --agent-timeout 0 --agent-gpu-hours 0.75`):
  - reward 0.994: 34/50, 1903 tok/s (with the likelihood check, since removed);
  - the verifier leased the GPU (0.061 GPU-h);
  - from the sandbox, pypi.org, huggingface.co and github.com were unreachable, and the coordinator was
    reachable.
**Found while building:**
- **fla 0.6.0** needs a newer Triton than torch 2.8 ships. Its import fails, and transformers then
  silently uses its slow PyTorch path for Gated DeltaNet. The image pins fla 0.5.2, and the build fails if
  transformers can't find the kernels.
- **transformers 5** treats `eos_token_id=None` as "use the model's default", so `generate()` still
  stopped at `<|endoftext|>` and padded. The baseline's first version therefore did not implement
  `ignore_eos`: its tokens after the first `<|endoftext|>` were padding. It now passes an id outside
  the vocabulary as the stop token.
- **The baseline warms up its Triton kernels before `/health`.** A cold first run was ~30% slower.

transformers' own continuous batching (`transformers serve`, `generate_batch`) is allowed: it is part of
the installed reference library, not a serving framework.

### Run with agents

```bash
python3 experiments/timeshare/harbor_demo.py --gpu 7 --out /tmp/q35 --agent-timeout 0 --agent-gpu-hours 0.5 \
    --claude-tasks serve-qwen35-2b --codex-tasks serve-qwen35-2b
```

`--agent-timeout 0` keeps the task's 5 h. `--agent-gpu-hours 0.5` gives each trial its 30 GPU-minutes;
verifier leases are not charged against it. The agent phase may reach only `api.anthropic.com`,
`api.openai.com`, `chatgpt.com` and `auth.openai.com` (task.toml), plus the coordinator.

## serve-ming-tts

The agent gets the Ming-3.0-tts-0.5B weights (MIT), Ming's reference inference code (`/opt/ming-tts`,
pinned commit), and a baseline server (`environment/baseline/server.py`): Ming's `MingTTS.synthesize`
behind `POST /v1/audio/speech`, one request at a time at batch size 1. Also torch 2.6, transformers 4.46.3
(Ming's pins) and flash-attn 2.7.4. No serving frameworks (vLLM-Omni is Ming's own accelerated path, so it
is excluded), no network. 5 h in total, 30 GPU-minutes through gpulake. Full contract and rules:
[instruction.md](serve-ming-tts/instruction.md).

**Model, per 80 ms of audio:**
- one backbone step (Qwen2 0.5B, KV cache);
- the flow-matching head (an 8-layer DiT): 10 Euler steps with CFG 2.0;
- the stop head.

At the end the audio VAE decodes to 44.1 kHz. The baseline runs at ~1.1 s of audio per second with the
GPU ~33% busy: a Python loop at batch size 1. Batching across requests, CUDA graphs and fusing the
10-step DiT loop are the obvious wins.

**Contract:** `bash /app/serve.sh`, `GET /health`, OpenAI-style `POST /v1/audio/speech`
(`input`, `voice` ∈ {US_Emma, UK_George}, `response_format: wav`) → 44.1 kHz mono 16-bit WAV. The sampler
is fixed: 10 flow steps, CFG 2.0, sigma 0.25, temperature 0, Ming's stop rule and text splitting.

**Data:** English sentences from LibriSpeech-PC (OpenSLR 145, CC BY 4.0), built by
`tools/make_ming_data.py`:
- kept: 4-10 s originals, letters and simple punctuation only (no digits, so text normalization and
  pynini are not needed), at least 6 words;
- held-out 50 and throughput 200 come from test-clean, in `tests/`, grader only;
- dev 50 and bench 200 come from dev-clean (other books and readers), in `/app/bench/data`, for the agent;
- voices alternate between the two.

**Grader** (`tests/grade.py`, on a verifier GPU lease):

1. Held-out 50, then throughput 200, each sent all at once. Sentences/s over the wall time of the 200.
2. The engine is stopped; then the quality of both sets, each against the baseline's numbers on the same
   sentences:
   - **WER** of Whisper large-v3 transcripts (Whisper's English normalizer, jiwer) ≤ baseline + 0.02;
   - **voice:** mean CAM++ cosine similarity (Ming's `campplus.onnx`) to the voice's reference embedding
     (the mean over the baseline's 200 throughput clips) ≥ baseline − 0.05;
   - **duration:** ≤ 10% of clips outside 0.5-2× the baseline's clip for the same sentence.
3. Reward = speedup in sentences/s if every check passes, else 0.

Ming's sampling is stochastic (random starting noise), so nothing is compared sample by sample. The grader
keeps every held-out WAV, 20 throughput WAVs, per-clip transcripts and similarities, the server log and the
agent's `/app` (artifact `app_snapshot`) for the manual audit. The audit list is in the instruction:
skipped flow steps or CFG, a changed stop rule, time-stretching, caching, quantization below bf16 and
serving frameworks all get reward 0.

**Self-benchmark:** `/app/bench/bench.py` runs the grader's client and checks on dev/bench. The voice
references, per-sentence durations and baseline numbers come from `data/baseline.json`. On the baseline
engine a full run takes ~25 GPU-minutes; agents don't need to run it, since the numbers are given.

### Measured (H200 NVL, 2026-11-11)

| | held-out / grader | throughput / grader | dev / agent | bench / agent |
|---|---|---|---|---|
| baseline WER | 0.017 | 0.017 | 0.003 | 0.012 |
| baseline similarity | 0.933 | 0.936 | 0.936 | 0.938 |
| baseline sentences/s | 0.181 | **0.178** | 0.173 | **0.170** |

**Run-to-run noise.** Two more runs of the baseline engine were graded against this reference:

| | WER held-out / throughput | similarity held-out / throughput | sentences/s | reward |
|---|---|---|---|---|
| reference run | 0.017 / 0.017 | 0.933 / 0.936 | 0.178 | (reference) |
| direct re-run | 0.016 / 0.017 | 0.931 / 0.932 | 0.183 | 1.029 |
| Harbor oracle | 0.014 / 0.021 | 0.930 / 0.932 | 0.183 | 1.028 |

All gates passed in both runs. No duration ratio fell outside 0.5-2× (mean 0.998-1.006). WER moves by up to
~0.004 between runs and similarity by ~0.004, both well inside the margins (+0.02, −0.05). The WER margin
also covers one bad clip in the 50 held-out (~+0.01).

**Oracle through Harbor 0.25 + gpulake** (`harbor_demo.py --oracle-tasks serve-ming-tts --agent-timeout 0
--agent-gpu-hours 0.75`):
- reward 1.028;
- the verifier leased one GPU for 0.395 GPU-h (1.5 GPU-h requested; 24 min of grading);
- the `app_snapshot` artifact is 108 KB (code only); the verifier output with WAVs is 38 MB.

`tools/make_ming_reference.sh <gpu>` remeasures. It writes `tests/reference.json` and
`environment/bench/data/baseline.json`, then rebuilds the image, taking ~50 GPU-minutes.

**Found while building:**
- Ming's `text_normalization=True` needs pynini, which the image does not install. The sentences
  have no digits, so the baseline turns normalization off.
- Ming logs the full prompt at INFO and draws a tqdm bar per fragment, so server logs are large but harmless.

### Run with agents

```bash
python3 experiments/timeshare/harbor_demo.py --gpu 7 --out /tmp/ming --agent-timeout 0 --agent-gpu-hours 0.5 \
    --claude-tasks serve-ming-tts --codex-tasks serve-ming-tts
```

The verifier needs ~25 min on the baseline engine and less on a faster one, inside its 1 h timeout.

## serverbench-qwen38-27b-int4

[ServerBench](https://github.com/Infini-AI-Lab/Server-Bench)'s `qwen3_8_27b_int4_standard` task, imported as it is
and re-targeted from 2x L40 to **1x H200**, with the agent in a GPU-less sandbox that gets its GPU time from
gpulake. The agent builds a serving system for RedHatAI/Qwen3.8-27B-INT4 (compressed-tensors W4A16, hybrid Gated
DeltaNet + attention, 1M-token context) from ServerBench's correctness-first starter; the objective is ServerBench's
**dollars_per_dollar**: the token value ($0.0898/M input, $2.657/M output) of the requests in an 1800 s AgentX
`inferencex-agentx-mvp` replay of real coding-agent sessions that meet both p90 bars, over the window's GPU cost
($4.54/GPU-hour, Modal's H200 list price). Replay fidelity, the EOS rule and held-out answer accuracy are hard gates.

**What is ServerBench's, unchanged** (copied by `tools/import_serverbench.py`, which `--check`s it is in step): the
starter (`environment/app/`), the packaged evaluator (`final_verdict/`, `replay-verify`; in the image under
`/app/tests` and with the grader under `tests/sb`), the task data (`task_context/`: `contract.yaml`, and
`reference.yaml` without its private `correctness` block), the private correctness stage
(`tests/final_validate/`), the AgentX pin, the corpus, the package set of its agent image, and most of the brief.
The task itself was created and is maintained with ServerBench's own `taskctl` (`taskctl new
qwen3_8_27b_int4_standard_1xH200 --from-demo qwen3_8_27b_int4_standard_2xL40 ...`, then `taskctl set`), in a
ServerBench checkout on branch `h200-27b-int4`.

**What is gpulake's:** the sandbox has no GPU, so ServerBench's in-container `./full-test` becomes `full-test`
run as a GPU job (`gpurun submit -g 1 -t 75m -- full-test --duration 900`; `sbrun.py`, shared by the imported
ServerBench tasks in `tools/serverbench/`, the same stages
and pass rule as ServerBench's `lifecycle/full_test.py`), the verdict runs in the verifier's GPU job
(`tests/grade.py`, also shared, on the same `sbrun.py`, with the workload seed drawn from the verdict's odd space), versions are
the shared `version` tool, and the keep-going harness resumes the agent (8 h; give it `--agent-gpu-hours 4`).

**Measured on one H200 NVL (2026-11-18), the way ServerBench measures a new task's hardware:**

- **SGLang operating point** (`lmsysorg/sglang:v0.5.19`, the task's launch line; one 1800 s window per load; rule:
  max gross dollars_per_dollar / p90 end-to-end latency, ServerBench's gate-free rule): **16 sessions**.

  | offered | p90 TTFT | p90 TPOT | out tok/s | requests | p90 e2e | gross $/$ |
  |---:|---:|---:|---:|---:|---:|---:|
  | 2 | 6.4 s | 17.1 ms | 80 | 107 | 42 s | 0.63 |
  | 4 | 3.2 s | 15.5 ms | 73 | 140 | 46 s | 0.88 |
  | 8 | 5.2 s | 25.0 ms | 110 | 135 | 74 s | 1.28 |
  | **16** | 5.2 s | 23.4 ms | 136 | 258 | 46 s | **1.41** |
  | 32 | 774 s | 2471 ms | 8.5 | 32 | 1062 s | 0.24 |

- **The SLO (p90 bars): TTFT <= 13,680.3 ms, TPOT <= 52.7699 ms.** ServerBench's rule: the worst p90 TTFT and the
  worst p90 TPOT of five more 1800 s SGLang runs at 16 sessions, each on a fresh seed (TTFT 13.0 / 7.5 / 13.7 / 8.4 /
  5.1 s, TPOT 34.8 / 52.8 / 37.8 / 43.7 / 45.6 ms), multiplier 1.0, rounded up to 6 significant figures (recorded
  in `reference.yaml` under `concurrency_search.slo_derivation`). The 2x L40 task's were 10,298.8 ms / 48.38 ms.
  Under them **SGLang scores 1.047 dollars_per_dollar** (0.85-1.29 over the five seeds); the grader reports a
  candidate's `x_sglang` against it (`tests/heldout/reference.json`).
- **The accuracy gate.** ServerBench's: a fresh draw of 20 of the 1,319 GSM8K test questions per verdict, greedy,
  thinking off, <= 1024 tokens; the candidate may answer at most 4 fewer correctly than the plain checkpoint. The
  plain checkpoint (the SGLang arm in ServerBench's plain form: Triton attention, deterministic inference, no radix
  cache) answers **1,252/1,319 (94.9%)**; its replies are stored (`tests/heldout/plain_reference.json`) instead of
  re-run each verdict, since the verifier cannot start SGLang. Over 20,000 draws the reference gets 19-20 right in
  73% of them; a candidate as accurate as the plain checkpoint, with independent errors, fails the gate in ~0.1% of
  verdicts. (Measured batched, 64 at a time: SGLang's deterministic mode is not batch-invariant for this model, 2 of 8
  replies matched a one-at-a-time run word for word, all 8 answers agreed.)

**Differences from ServerBench's verdict:** the plain reference's answers are stored rather than re-run; the EOS
padding audit lists suspect replies for the manual audit instead of teacher-forcing up to 16 of them on a plain
SGLang (native ids must still decode to the streamed text, and the stop probe must pass); no egress broker or
model-API audit; no `nsys`/`ncu` in the image; no offline wheelhouse (`.venv` rules dropped: GPU jobs see `/app` as
it is, so compiled extensions may stay in it).

**Costs to know:** every 1800 s AgentX measurement takes about an hour of GPU time: the server's cold start (SGLang:
5 min), AgentX loading the corpus (3 min), its warmup (each live session's previous turn replayed with its whole
context before the window opens: 18 min at 16 sessions, 25 min at 32), then the window. AgentX memory-maps 6-7 GB of
dataset per run; the image's `aiperf` wrapper puts it in `/dev/shm` (32 GB in gpulake job containers) rather than
the container's disk. The image is ~40 GB (the checkpoint and the corpus are baked in).

```bash
python3 experiments/demo-tasks/tools/import_serverbench.py --serverbench ~/server-bench-h200   # re-import, render
python3 experiments/timeshare/harbor_demo.py --gpu 5 --out /tmp/sb27 --agent-timeout 0 --agent-gpu-hours 4 \
    --claude-tasks serverbench-qwen38-27b-int4 --codex-tasks serverbench-qwen38-27b-int4
```

## serverbench-gemma4-e4b-it

[ServerBench](https://github.com/Infini-AI-Lab/Server-Bench)'s `gemma4_e4b_it_standard_1xL40` task, imported directly
(the task, its bars and its SGLang operating point are ServerBench's, on the same hardware: **1x L40**), with the
agent in a GPU-less sandbox that gets its GPU time from gpulake. The agent builds a serving system for
google/gemma-4-E4B-it (BF16, 131,072-token window) from ServerBench's correctness-first starter; the objective is
**dollars_per_dollar**: the token value ($0.02/M input, $0.10/M output) of the requests in an 1800 s AgentX
`inferencex-agentx-mvp` replay that meet both p90 bars (TTFT <= 2,526.93 ms, TPOT <= 121.706 ms), over the window's
GPU cost ($0.82/GPU-hour). Replay fidelity, the EOS rule and held-out answer accuracy are hard gates. 8 hours
(ServerBench gives 4; set here so a run's time equals its GPU budget, `--agent-gpu-hours 8`).

Imported like the 27B task (`tools/import_serverbench.py --serverbench <checkout> --task
gemma4_e4b_it_standard_1xL40`, from the public repository at b80a3fb); the brief is ServerBench's, adapted the same
way (GPU jobs, `full-test`, versions, no finish line). The image is ServerBench's `evolve-agent:cu128` package set
with the checkpoint and the corpus baked in (38 GB), building for `sm_89`.

**Measured on one L40 (lovelace, 2026-11-21), with ServerBench's own harness (`tools/serverbench/`):**

- **The accuracy gate.** The plain checkpoint (the task's SGLang arm in ServerBench's plain form: no speculative
  decoding, Triton attention, deterministic inference, no radix cache; `plain_pool.py --parallel 64`) answers
  **1,218/1,319 GSM8K test questions (92.3%)**, 18 truncated at 1,024 tokens; its replies are
  `tests/heldout/plain_reference.json`. A verdict draws 20; the candidate may answer at most 4 fewer correctly.
- **SGLang's reference point** (`lmsysorg/sglang:v0.5.19`, the task's launch line with NEXTN speculative decoding,
  2 sessions; `final_validate.concurrency --points 2`, then `score_ref.py`): **0.162 dollars_per_dollar**, the mean
  of three 1800 s runs on fresh seeds (0.079 / 0.194 / 0.213; 27-78 requests per window, so one window is a noisy
  draw). A fourth run cannot be scored by the verdict's code (one reply's client token count disagrees with the
  aggregate), and one of the three missed the TTFT bar at p90 (6.6 s) yet still earned 0.213 from the requests that
  met both bars.
- **The grader, end to end** (the task image on one L40, one GPU, `--shm-size 32g`, no network, as gpulake's
  verifier job runs it) on ServerBench's starter, published as it is at one session: cold start 12 s, probes pass
  before and after the window, held-out answers 19/20 (the plain checkpoint: 20/20; holds), EOS gate holds, but the
  replay gate fails: 12 requests completed and 28 failed in the window (the starter serves one request at a time,
  so requests queue behind long prefills until the client gives up). **MISSES, reward 0**: the starter is the floor.
- A 900 s `full-test` costs about 25 GPU-minutes plus the server's cold start (probes ~3 min on each side, warmup
  under a minute at 2 sessions).

```bash
python3 experiments/demo-tasks/tools/import_serverbench.py --check     # in step, briefs rendered
python3 experiments/timeshare/harbor_demo.py --gpu none --backends lovelace.yaml --out /tmp/gemma-sonnet \
    --agents claude-code=anthropic/claude-sonnet-5-5 --tasks serverbench-gemma4-e4b-it --attempts 4 \
    --agent-timeout 0 --agent-gpu-hours 8 --effort high    # four agents, one L40 (lovelace.yaml: one slot)
```
