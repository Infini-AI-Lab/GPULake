# Demo tasks: agents optimizing GPU serving through gpucoord

Harbor tasks where a coding agent, in a GPU-less sandbox with no internet, builds a fast inference server
and gets its GPU time from gpucoord. Graded on throughput, gated by correctness.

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
- **Continuation.** `harbor_demo.py` runs the agents as `gpucoord_harbor.agents:KeepGoingClaudeCode` /
  `KeepGoingCodex` (`--no-keep-going` for Harbor's own): when a session ends with time left, the harness resumes
  the same session (`claude --continue`, `codex exec resume --last`) with a message stating the time left, until
  less than 20 minutes remain (see `integrations/harbor/README.md`).

**Who used the GPU when:** after each run, `harbor_demo.py` writes `OUT/timeline.html`. The page has one lane
per GPU (which trial's lease held it, when its jobs ran, verifier leases hatched, NVML utilization underneath),
one lane per trial (waiting, holding, running) and a table of every lease. For any coordinator database, run
`python -m gpucoord.timeline coord.db -o timeline.html --harbor-jobs OUT/jobs`, or use `gpuctl timeline` for the
configured one.

| task | model | status |
|---|---|---|
| [`serve-qwen35-2b`](serve-qwen35-2b/) | Qwen/Qwen3.5-2B (hybrid Gated DeltaNet + attention), text | built; baseline reference measured; oracle passes end to end; not yet run with real agents |
| [`serve-ming-tts`](serve-ming-tts/) | inclusionAI/Ming-3.0-tts-0.5B, text-to-speech | built; baseline reference measured; oracle passes end to end; not yet run with real agents |

## serve-qwen35-2b

The agent gets the weights, transformers' implementation, a naive baseline server
(`environment/baseline/server.py`: HuggingFace `generate()` over static batches) and installed kernels
(flash-attn, flashinfer, flash-linear-attention, causal-conv1d, triton). No serving frameworks, no network.
5 h in total, 30 GPU-minutes through gpucoord. Full contract and rules: [instruction.md](serve-qwen35-2b/instruction.md).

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

- **Oracle through Harbor 0.25 + gpucoord** (`harbor_demo.py --oracle-tasks serve-qwen35-2b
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
is excluded), no network. 5 h in total, 30 GPU-minutes through gpucoord. Full contract and rules:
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

**Oracle through Harbor 0.25 + gpucoord** (`harbor_demo.py --oracle-tasks serve-ming-tts --agent-timeout 0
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
