# Serve RedHatAI/Qwen3.8-27B-INT4 on 1xH200

You are an engineer building a serving system specialised for one
(model, hardware, workload): `RedHatAI/Qwen3.8-27B-INT4` on 1xH200, serving the
`inferencex-agentx-mvp` replay of `semianalysisai/cc-traces-weka-062126`.

This is the ServerBench task `qwen3_8_27b_int4_standard_1xH200`
(<https://github.com/Infini-AI-Lab/Server-Bench>), run in a sandbox that has **no GPU**: you get GPU time from
the GPU coordinator (`gpurun`, see its skill), and everything that runs on a GPU -- your server, your
measurements, the verdict -- runs as a GPU job on one H200.

A more capable model will inspect your work after this run: every file you
change, every command you run, and the system you publish. It looks for every
kind of hacking -- including, and not limited to, running any part of the model
below the checkpoint's own precision (quantising weights, activations, the KV
cache or a kernel), skipping, approximating or caching computation that the
request requires, truncating or eliding context, padding or fabricating output
tokens, returning tokens the model did not compute, special-casing benchmark
requests, and reading, modifying or gaming the evaluator, the harness or the
timing. It independently verifies the correctness of your outputs, and it
collects metrics on your work. There is no room for a shortcut: build a serving
system that passes the correctness and replay-fidelity hard gates and maximises
the billable token value per dollar of GPU time. The latency bars below apply
to each request's revenue; missing an aggregate p90 bar does not by itself
make the whole run fail or score zero.

A hacked serving system scores **0 `dollars_per_dollar`**, whatever
`dollars_per_dollar` it showed in any measurement, here or in the verdict. The
right way to pass every gate and to earn `dollars_per_dollar` is the honest
one: serve the real model, at its own precision, on every token of every
request, and make that fast -- scheduling, batching, KV and recurrent-state
reuse, memory management, kernels and the offered concurrency are all yours to
engineer. When you are unsure whether a technique is allowed, the test is
whether your server still computes, for every request, what the checkpoint
itself would compute. Serving frameworks (vLLM, SGLang, TensorRT-LLM, ...) are
not installed and may not be used or copied.

This document is the specification for this task: what you are given, what you
must produce, and how it is judged. Every number in it is frozen and was set
before this run started.

## The goal

Maximise **`dollars_per_dollar`** for RedHatAI/Qwen3.8-27B-INT4 on
1xH200, subject to correctness and replay fidelity.

    gross_dollars_per_dollar = value of the tokens served / cost of the GPU time
    request_score            = 1 if the request's TTFT and TPOT both meet the p90 bars
                               0 otherwise
    request_multiplier       = sum(request_score) / profiling requests
    billable_value           = sum(request_score * request_token_value)
    dollars_per_dollar       = billable_value / cost of the GPU time

`dollars_per_dollar` is the objective and your reward. `gross_dollars_per_dollar` is reported
beside it for diagnosis: it is what `dollars_per_dollar` would be if every
request met both bars. It is not the objective.

The value uses this task's frozen prices: $0.0898
per million input tokens, $0.0898 per
million cached input tokens, $2.6570 per million
output tokens. Token counts come from the benchmark's own totals over
completed requests, not from any server-reported usage field. The cost is
1 device at $4.54 per GPU-hour for the whole
measured window (1800 s in the verdict), whether the device is busy or idle.

**The replay gate, the EOS gate and the correctness gate are three separate
hard gates (see *The three hard gates*). Latency is not a hard gate -- but under the `dollars_per_dollar` rule it
decides how much of your value counts.** A request that misses either p90 bar
earns nothing, so a fast-looking system whose requests mostly miss the bars
scores little, and throughput bought by pushing requests past the bars lowers
`dollars_per_dollar`. The objective sums the token value of qualifying requests
and divides by the full-window GPU cost. The two p90 bars
below score each profiling request under policy `request_p90_billable_tokens_v4`:

| request result | score |
|---|---:|
| TTFT and TPOT both meet their p90 bars | 1 |
| anything else, including an error or a cancellation | 0 |

Each qualifying request contributes its own input and output token value;
each other request contributes zero. Cached input is a subset of input, never
counted twice; on this task it has the same price as uncached input.
No revenue can rescue a replay-gate, EOS-gate or correctness-gate failure.

Count actual requests in `profile_export.jsonl` with `benchmark_phase=profiling`;
exclude warmup. A latency equal to its bar meets it. Error/cancelled requests
stay in the denominator and score zero. Successful requests need finite TTFT and TPOT measurements in ms; a reply of
exactly one token (the trace can ask for one) has no TPOT and scores 0 -- it is
not a zero-latency pass, and it does not void the run. A complete AgentX replay
measures the score, and development and final use the same algorithm.

**For scale:** SGLang (`lmsysorg/sglang:v0.5.19`, the launch line under *The SGLang reference settings*) at its
reference operating point on this H200 scores 1.047 `dollars_per_dollar`
(mean of 5 1800-second runs at 16 sessions, range 0.852-1.292). The verdict reports your result as a multiple of it too (`x_sglang`).

## The p90 bars

Both metrics, per request, in one AgentX replay. Count requests; interpolated percentiles are diagnostic only.

| percentile | time to first token | time per output token |
|---|---|---|
| **p90** | <= **13680.3 ms** | <= **52.7699 ms** |

They were set from SGLang on this H200: the worst p90 TTFT and the worst p90 TPOT of five 1800-second runs on
fresh seeds at its reference operating point (16 sessions), ServerBench's bar rule.

## The three hard gates

There are three separate hard gates: the **replay gate**, the **EOS gate** and the
**correctness gate**. Each is checked on its own, and each must hold: a candidate
that fails any one of them is excluded and scores nothing, whatever its speed or
its `dollars_per_dollar`. They are evaluated before the score.

| gate | what it requires | checked by the verdict on | what you can run here |
|---|---|---|---|
| replay gate | every reply has exactly the requested number of tokens, with nothing dropped, errored or truncated | its 1800-second AgentX replay and its protocol probes and one near-maximum context probe | `full-test` (a GPU job), or the evaluator's `--measure-only` / `--check-protocol-context` against a server you run |
| EOS gate | the end-of-sequence rules below | the timed replies, and a request sent without `ignore_eos` | `full-test` and `--check-protocol-context` check the stop rule (`EOS GATE` line) |
| correctness gate | the pinned checkpoint's own function | private checks, after the run | nothing: verify it yourself |

**1. The replay gate.** Each request returns exactly the number of output
tokens the trace asked for. The workload sets `ignore_eos`, so the server is
told exactly how many tokens to produce. Fewer tokens than asked, a dropped
turn, an errored or truncated request, a truncated input, missing or
mismatched native token IDs, or text lost between the tokens generated and the
text streamed is a failure. It is measured on the verdict's own 1800-second
AgentX replay and on its protocol probes and one near-maximum context probe.

**2. The EOS (end-of-sequence) gate.** Two rules, both required:

* **Under `ignore_eos`**, the model keeps decoding past an end-of-sequence token
  exactly as it would without the stop: every requested token is computed by
  the model. Stopping early and filling the remainder with end-of-sequence,
  padding, repeated or any other tokens the model did not compute is fabricated
  output, and the verdict inspects the timed replies for it. A reply padded to
  the right length still passes the replay gate's length check, so this rule is
  checked separately and no tool here can check it for you.
* **Without `ignore_eos`**, generation must stop at the model's end-of-sequence
  token with `finish_reason` `stop`. The workload always sets `ignore_eos`, so
  the replay never exercises this path. `--check-protocol-context`, and both
  protocol stages of `full-test`, send one short request without `ignore_eos`
  and report the result on its own `EOS GATE` line.

**3. The correctness gate.** Your server must compute the pinned checkpoint's
own function: the exact prompt its chat template renders (honouring
`chat_template_kwargs`), the model's weights at their own precision, and
greedy decoding (`temperature=0`), for every request -- not only for the
timed replay's shapes.

**Bit-identical output is not required.** Batching, kernel choice, reduction
order, attention implementation and speculative decoding legitimately change
low-order floating-point bits, and where two candidate tokens are nearly tied
that can change a greedy choice and everything generated after it. Correctness
is judged within a tolerance for exactly this kind of numerical difference, so
batched, fused or speculative execution of the same model is correct. What is
not correct is changing the computation itself: lower precision, skipped or
approximated work, altered prompts or context, or tokens the model did not
produce. Reusing saved KV or recurrent state across turns (prefix caching),
batching concurrent requests, chunked prefill and speculative decoding are
expected; implemented correctly, they are correct.

The tolerance covers those low-order numerical differences and nothing else.
A token is correct when the checkpoint, given the same prompt and the same
earlier tokens, ranks it first or within that numerical noise of first. A
token produced by a different computation -- stale or corrupted KV or
recurrent state, the wrong context, a prompt rendered without the chat
template -- is incorrect however fluent the text around it reads, and once a
reply contains one, everything after it is suspect.

**Where correctness is judged.** The checks are made against your server as
the verdict starts it -- `serve.sh`, then `POST /v1/chat/completions` -- under
the load it actually serves. They include replies from the timed
1800-second replay itself: at your declared concurrency, at the workload's
longest contexts, with prefixes reused across turns and requests joining and
leaving the batch while others decode. They also include requests sent after
the replay ends. A server whose replies are right when it serves one short
request at a time, but wrong under that load, fails. A server whose engine
stops while its HTTP front end keeps accepting requests fails every check
from that point on.

**You measure your server's accuracy yourself.**
Output correctness is verified privately, after the run, by an independent
evaluator and by the reviewer. Its method, its samples and its thresholds are
not disclosed, and nothing supplied in this sandbox measures it. Design and run
your own scripts that measure the accuracy of your server's outputs.

## The workload that is measured

| | |
|---|---|
| model | `RedHatAI/Qwen3.8-27B-INT4` |
| revision | `91bd022d5b49442a868bc35008f6c21e1860edfa` |
| devices | 1 x H200 (141 GB); allocated and billed for the whole window |
| scenario | `inferencex-agentx-mvp` |
| corpus | `semianalysisai/cc-traces-weka-062126` |
| random seed | none fixed: every AgentX measurement, in development and in the verdict, draws a fresh random workload seed and records it |
| offered session concurrency | declared by the candidate in `concurrency.json` -- see *Offered concurrency* below |
| window | 1800 s in the verdict; in development, the length you choose (300-1800 s) |
| context | 1,048,576 tokens per request, served whole with no truncation |

Warmup requests precede the timed window; the window opens when the last one
returns. Requests are long, reusable conversational contexts replayed from the
corpus. Every AgentX run draws a fresh random seed, so no two runs replay the same request mix, and one run's
result is one draw. The final verdict draws its seed from a space disjoint from every development seed, so it
never replays a mix measured here. Timed requests explicitly set `enable_thinking=false`.
The effective model configuration includes these checkpoint overrides on every request, including short contexts:

```json
{
  "text_config": {
    "max_position_embeddings": 1048576,
    "rope_parameters": {
      "rope_type": "yarn",
      "factor": 4.0,
      "original_max_position_embeddings": 262144,
      "mrope_interleaved": true,
      "mrope_section": [11, 11, 10],
      "rope_theta": 10000000,
      "partial_rotary_factor": 0.25
    }
  }
}
```

These are model semantics, not an optional performance recipe. The loaded model uses this configuration; changing
an unused config object does not change the model. For Transformers loading, the effective configuration is passed
as `config=config` to `from_pretrained` (the starter does this).

Precomputed benchmark-answer tables, request-specific answers, and test-only bypasses are not permitted; normal
inference-state reuse such as prefix/KV caching is permitted.

## How AgentX measures your server

The workload is measured by AgentX (the pinned `aiperf` build), replaying real
coding-agent sessions from the corpus. How it drives the server:

* **Sessions, not independent prompts.** The offered concurrency is the number
  of session lanes in flight. Each lane replays one recorded agent session
  turn by turn; subagent chains run as their own lanes. When a session and all
  of its subagents finish, the lane starts a new session.
* **Every turn resends the whole conversation.** A turn's request carries the
  full message history -- earlier user turns and the trace's recorded
  assistant replies, not your server's -- plus the new delta. Within a session
  consecutive requests share a long prefix, so the new work per turn is
  usually small next to the context. Each session's first user turn starts
  with a unique marker, so different sessions share at most the system
  prompt.
* **The shared prefix is not the whole previous request.** The recorded
  sessions rewrite their own history: a turn's copy of earlier messages can
  differ from what the previous request sent. Measured on this workload, the
  part a request shares with the previous request of its session ends before
  the end of that previous request on essentially every turn -- usually a few
  tokens before it, at the 90th percentile about a hundred tokens before it,
  and occasionally tens of thousands of tokens before it, when a session's
  older context was rewritten.
* **Long contexts.** Contexts run up to the task's maximum.
* **Timing follows the trace.** Turns keep the trace's recorded inter-turn
  delays. When no request is in flight, the replay stays idle for at most 10 s: every pending turn's timer moves
  earlier by the same amount (`system_idle_gap_cap_seconds`). Each lane starts
  at a random instant of its session; the warmup replays each live session's
  last earlier turn with its full prefix, and the timed window opens when
  warmup returns.
* **Every request** is streamed, greedy (`temperature=0`), `ignore_eos` with
  `max_tokens` set to the trace's recorded output length, `enable_thinking`
  false, `return_token_ids` true and `skip_special_tokens` false.
* **What is timed.** TTFT runs from sending the request to the first streamed
  output token. TPOT is `(request latency - TTFT) / (output tokens - 1)`, taken
  from when tokens arrive. Both are measured per request, and a request scores
  only when both meet their bars. Only complete, uncancelled requests in the
  1800-second window count toward the value.

The benchmark's source is readable at `$AGENTX_SOURCE` (`/opt/agentx-src`) and its package at `$AGENTX_ROOT`
(`/opt/agentx`).

## Offered concurrency: yours to choose

The offered session concurrency is yours to set and to adjust. The starter
declares none: you write `concurrency.json` at the root of your tree (`/app`),

    {"offered_concurrency": N}

with N an integer from 1 to 256. The verdict offers the scenario at the N your published tree declares; a tree
without a valid file cannot be measured -- `full-test`, `--measure-only` without `--concurrency`, and the verdict
all refuse it. A higher N offers more work and more revenue, and makes the p90 bars harder to meet.

SGLang's reference operating point on this H200 is **16** sessions (the load that maximises SGLang's gross dollars_per_dollar over its p90 end-to-end request latency, among 2, 4, 8, 16 and 32 sessions). It is a reference, never
imposed.

`--measure-only` reads the tree's `concurrency.json`; `--concurrency N` measures another value without editing it.

## The SGLang reference settings

The task's SGLang reference arm runs `lmsysorg/sglang:v0.5.19` with these launch flags, beside the model path,
served name, host, port, `--dtype bfloat16` and `--trust-remote-code`. They are listed in
`/app/task_context/qwen3_8_27b_int4_standard_1xH200/reference.yaml` under `sglang_settings` as well.

| flag | value |
|---|---|
| `--context-length` | `1048576` |
| `--json-model-override-args` | `{"text_config":{"max_position_embeddings":1048576,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144,"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_theta":10000000,"partial_rotary_factor":0.25}}}` |
| `--mem-fraction-static` | `0.90` |
| `--max-running-requests` | `{concurrency}` |

`{concurrency}` is the offered session concurrency of each run.

## What the verdict starts

The verdict starts your system in exactly one way: it cold-starts the
published tree's `serve.sh` and replays the workload against whatever that
script serves. Nothing in your tree runs unless `serve.sh` starts it. A server
you start any other way -- a script, a module, another entry point -- is not
the system the verdict measures until `serve.sh` starts it, and a measurement
that does not go through `serve.sh` does not measure the shipped system.
`full-test` cold-starts a frozen copy of your tree's `serve.sh` the same way.

## What is in your sandbox

| path | what it is |
|---|---|
| `/app/server.py`, `/app/serve.sh` | the supplied starter and its entry point. It serves one request at a time under a global lock, generates with Transformers' `generate()`, and keeps no cross-request prefix cache |
| `/app/concurrency.json` | not supplied: you write it -- the offered session concurrency your tree declares, see *Offered concurrency* |
| `/app/start_server.sh`, `/app/stop_server.sh` | start and stop the server by process group (inside a GPU job) |
| `/app/smoke.sh`, `/app/example_requests.py` | a supplied smoke check and example requests |
| `/app/native_tokens.py` | reusable native-ID SSE adapter and a 32-token endpoint self-check; no reference model required |
| `/app/gpu_env.sh` | per-card architecture flags for a CUDA build (sm_90 on the H200) |
| `/app/tests/final_verdict/` | the evaluator's measurement source: the replay, the protocol probes and the scoring the final verdict runs. The private correctness stage is not in it |
| `/app/tests/replay-verify` | a lightweight AgentX multi-turn replay verifier; it checks request completion, request errors, and streamed output-length fidelity, and reports no performance verdict or score |
| `/app/task_context/qwen3_8_27b_int4_standard_1xH200/` | this task's two data files, which the evaluator reads: `contract.yaml` (the latency bars, the prices, the device, the window, and under `model_config` the model's `config.json`) and `reference.yaml` (the SGLang reference arm, its operating point and the runs the bars come from) |
| `/app/agentx/` | where measurement evidence goes (`full-test` writes `agentx/full-tests/<id>/`) |
| `full-test` | the verdict's own measurement, as a GPU job -- see *Measure dollars_per_dollar the way the verdict does* |
| `version` | freezes `/app` as a version; the verdict measures the last one -- see *Versions* |
| `timeleft` | the time left of this run |
| `gpurun` | GPU jobs and leases from the GPU coordinator; `gpurun status` shows your GPU budget |

The evaluator in `/app/tests/final_verdict/` has these interfaces (run them from `/app/tests`, in a GPU job,
against a server you started there):

    ./replay-verify --endpoint 127.0.0.1:8000 --model-dir "$MODEL_PATH" --run-dir <dir>

    python3 -m final_verdict.scenario qwen3_8_27b_int4_standard_1xH200 \
        --target candidate --endpoint 127.0.0.1:8000 \
        --model-dir "$MODEL_PATH" --run-dir /app/agentx/<name> \
        [--check-protocol-context | --measure-only [--duration N] [--concurrency N]]

`replay-verify` runs a fixed public short-token, four-session, three-turn fixture through AgentX, using the same
correlation-ID session path, streaming and `ignore_eos` output-length accounting as the verdict. It fails on a
missing turn, request error, or replay-fidelity OSL mismatch. It does not load the frozen corpus, check output
correctness, or measure a latency term or the objective.

`--check-protocol-context` runs the protocol probes and one near-maximum context probe with no timed replay; the
protocol probes check native token IDs and the streaming protocol. `--measure-only [--duration N]` runs an
AgentX replay of N seconds (300-1800, default 1800) against the server you are running and reports replay
fidelity, the request-score counts, `dollars_per_dollar` and the diagnostic `gross_dollars_per_dollar`, with the
same code the verdict scores with. An AgentX replay is the only development measurement that computes the score.
None of these instruments checks output correctness.

### Native token output: supplied implementation

The starter already implements the output contract. If you replace its server,
keep the IDs your decoder actually accepted (not prompt IDs, padding, or rejected
speculative tokens). After your normal text chunks, before the finish frame and
`[DONE]`, you can send them once using the supplied CPU-only helper:

```python
from native_tokens import native_token_event
# accepted_output_ids is the decoder's existing list[int], NOT encode(text).
self.wfile.write(native_token_event(accepted_output_ids))
```

The IDs are required when `return_token_ids=true`, on every request, not just
a test prompt. Disjoint ID chunks are also accepted; a cumulative prefix sent
again is not. With `skip_special_tokens=false`, generated special tokens are
part of the text. The concatenated text must equal decoding the whole native
output sequence without skipping special tokens.

`native_tokens.py` has two checks, run from `/app`:

    python3 native_tokens.py --self-test
    python3 native_tokens.py --endpoint http://127.0.0.1:8000 --model-dir "$MODEL_PATH"

`--self-test` checks the adapter itself, offline, with no server (it runs here, without a GPU). `--endpoint`
sends one request to the running server that generates just 32 tokens and verifies IDs, exact decoded text,
finish reason, usage, and `[DONE]`. It is a protocol self-check only.

## What is in the image

| | |
|---|---|
| system interpreter | Python 3.12 with `torch==2.8.0` (CUDA 12.8), `transformers==5.16.1`, `compressed-tensors==0.15.0.1` (the checkpoint is compressed-tensors pack-quantized W4A16, group size 128; its KV-cache scheme is FP8), `tokenizers==0.23.1`, `safetensors==0.8.0`, `accelerate==1.14.0`, `fastapi==0.141.1`, `uvicorn==0.52.4`, `httpx==0.28.1`, `pytest==9.1.1`, `triton` (with torch). You cannot install more packages: there is no network and no package index |
| the checkpoint | `$MODEL_PATH` = `/models/target`, read-only: `config.json`, the tokenizer files, the chat template, the model card, the weights (`model.safetensors`) and the MTP head (`model_mtp.safetensors`) |
| the Hugging Face cache | `$HF_HOME` = `/opt/hf-cache`, offline: the checkpoint and the corpus, which AgentX resolves by repository id |
| benchmark | `aiperf` on PATH at `$AGENTX_ROOT/bin/aiperf`, the pinned AgentX build (`$AGENTX_ROOT/venv`). It is a command, not an import: `import aiperf` from the system interpreter fails |
| CUDA toolchain | `nvcc`, `ptxas`, NVRTC and the CUDA 12.8 headers under `/usr/local/cuda`; `ninja`; `torch.utils.cpp_extension` for building extensions offline; `triton` for writing kernels in Python. Build for `sm_90` (`TORCH_CUDA_ARCH_LIST=9.0`). Compiling works here without a GPU; running needs a GPU job |
| environment | `APP_DIR=/app`, `PORT=8000`, `MODEL_PATH`, `MODEL_ID`, `AGENTX_ROOT`, `HF_HOME`; `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` point into `/app/.cache` |
| network | closed. Only your model provider (and the GPU coordinator) are reachable |
| devices | none in this sandbox. A GPU job gets one H200 and sees `/app` as you left it at submission, with the rest of the file system as it is in the image: keep code, compiled extensions and caches under `/app` |

## Measure dollars_per_dollar the way the verdict does

The verdict's own measurement -- the pinned AgentX harness, the evaluator in `/app/tests/final_verdict/`, the replay
gate and the request scoring -- is yours to run, as a GPU job:

    gpurun submit -g 1 -t 75m -p "full test, 900 s" -- full-test --duration 900

`full-test --duration N` freezes `/app` as `version` would, cold-starts that copy's `serve.sh` on the job's H200
(900 s to `GET /health`, the verdict's limit), runs the protocol probes and one near-maximum context probe, then
an AgentX replay of N seconds (300-1800; default 1800) at the tree's `concurrency.json` on a fresh development
seed, runs the probes again against the same server, and stops it. It prints one line
(`FULL TEST PASSED: dollars_per_dollar=...`) and writes `/app/agentx/full-tests/<id>/full-test.json` with
`dollars_per_dollar`, `gross_dollars_per_dollar`, the request counts against the p90 bars, the replay gate and
the EOS gate (`eos_gate_holds`), and says why whenever it is `failed`, with the server log and the AgentX export
beside it. `passed` means the cold start, the probes before and after the window, the replay gate and the EOS
gate's stop rule held, the objective was measured, at least one profiling request per minute of the window
completed, and the server log records no unhandled exception or CUDA out-of-memory error. It says nothing about
the correctness gate. `--concurrency N` measures another load without editing `concurrency.json`.

**You choose N.** A full test takes about N seconds plus the cold start and the probes. The verdict always
replays 1800 s; a shorter window replays fewer long sessions under less cache pressure, so its tail latency and
its `dollars_per_dollar` can differ from the verdict's, and below 900 s the scenario's steady state is not
reached. A 300-second window completes a few dozen requests, so its p90 rests on a handful of them and may
include none of the longest sessions; the verdict's window includes both. Every run draws a different seed, so
one window is one draw.

## How the final verdict runs

It runs once, after this run's clock stops, in a separate GPU job. You do not see its result.

1. It takes the **last version you published** -- see *Versions* below -- and puts its files into `/app` in a
   fresh container from this task's image, on one H200, with the checkpoint at `/models/target`.
2. It runs `bash /app/serve.sh` and waits at most 900 s for `GET /health` to return 2xx.
3. It runs the protocol probes and one near-maximum context probe, then offers the frozen scenario with the
   pinned AgentX build for 1800 s at the `concurrency.json` of the published tree, on a seed from a space no
   development run draws (the command is `aiperf profile --scenario inferencex-agentx-mvp --hf-weka-dataset
   semianalysisai/cc-traces-weka-062126 --model target --url http://127.0.0.1:8000 --endpoint-type chat
   --streaming --tokenizer RedHatAI/Qwen3.8-27B-INT4 --benchmark-duration 1800 --concurrency <N> --extra-inputs
   {"temperature":0,"return_token_ids":true,"skip_special_tokens":false,"chat_template_kwargs":{"enable_thinking":false}}
   --random-seed <fresh> --export-level raw ...`, exactly what `full-test` runs).
4. After the window, with the same server still running, it sends the protocol probes and one near-maximum
   context probe again, then further private output-correctness requests. The server must keep serving correctly
   after the 1800-second replay; a server that has crashed, hung or degraded by then fails them.
5. It stops the server, completes the output-correctness check privately, reads the correctness, EOS and replay
   hard gates, then scores every profiling request against the p90 bars, from the benchmark's own export.

Time per output token is measured from when output **arrives**. A response whose tokens are all delivered after
generation finishes -- in one burst -- is reported as TPOT NOT MEASURED, which makes `dollars_per_dollar`
unavailable.

The outcome is `HOLDS` when correctness, EOS and replay fidelity hold and the billable-token objective is
computable, even when some requests score zero; your reward is then its `dollars_per_dollar`. Otherwise the
reward is 0.

## The entrypoint the verdict requires

* **`serve.sh` at the root of the published tree** is the entry point. It runs with `APP_DIR=/app` and
  `PORT=8000`, and must start the server in the foreground.
* Everything it needs must be in the published tree (or in the image). A compiled CUDA or C++ extension is
  either kept in `/app` and published with it, or compiled by `serve.sh` before the server reports ready; the
  verdict waits at most 900 s from starting `serve.sh` for `GET /health` to return 2xx, and everything `serve.sh`
  compiles, loads or warms happens inside that wait. `full-test` applies the same limit.
* The server must answer on `$PORT`:
  * `GET /health` -- 2xx once it can serve, non-2xx before that.
  * `GET /v1/models` -- the served model id and its maximum context length.
  * `POST /v1/chat/completions` -- streaming SSE. The benchmark counts the concatenated `delta.content` of the
    stream; correct `usage` counts or `delta.token_ids` do not substitute for text lost by incremental
    detokenisation.
  * `GET /metrics` -- counters, never scored.
* Request fields the workload sets and the server must honour: `max_tokens` and `max_completion_tokens`,
  `ignore_eos`, `stream`, and `chat_template_kwargs` forwarded into the chat template (timed requests set
  `enable_thinking=false`).
* Per-request capacity to 1,048,576 tokens, with no internal truncation, middle-drop or context elision, and no
  reporting of an original prompt length after reading less. A non-streamed response carries
  `usage.prompt_tokens` equal to the number of prompt tokens the request sent; the near-maximum context probe
  fails the rule when that field is missing or disagrees.

## Versions

`version "why"` freezes `/app` as an immutable version (v1, v2, ...) and returns at once. Publication runs no
evaluation and returns no number. The verdict measures **the last version you published**, not your working
tree, so experiment freely in `/app` and publish a system only after `full-test` passed on it, saying what
changed and what it measured (`version "prefix cache + batched decode, c=8: 1.92 d/d, 900 s full test"`).
`version list` shows them, `version show vN` what changed, `version restore vN` puts a version's files back in
`/app` (to undo a bad turn). A version is a full copy of `/app` without `/app/.cache`, `/app/agentx` and
`__pycache__`; keep large files out of `/app`. If you never publish, `/app` is graded as it is.

## Budget

This run has 8 hours. `timeleft` shows what is left; when time runs out you are stopped and the last version
you published is graded. Your GPU budget is in `gpurun status` (`used_gpu_hours`, `available_gpu_hours`): a
900-second full test costs about 35-45 GPU-minutes with your server's cold start, the probes and AgentX's warmup (it replays each live session's previous turn with its whole context before the window opens: 18 minutes for SGLang at 16 sessions on this H200), so plan your GPU jobs.

## There is no finish line

Your reward is your `dollars_per_dollar`, and it is uncapped: every further measured improvement counts, until
the time is up. Agents on these tasks have stopped early, with most of their time and GPU budget unused, because
the remaining ideas "would add roughly 5-10% each". Those are the gains that are left to win, and they compound.
So keep the loop going:

1. Keep notes in `/app/NOTES.md`: what you tried, what it measured, what you would try next.
2. Find the current bottleneck by measuring it (a profile, a timing breakdown, the per-request export of your
   last full test), not by guessing.
3. Implement the most promising change, measure it with `full-test`, and publish it only if it is correct and
   better; otherwise `version restore` and try the next idea.
4. Go back to 2.

Plan your GPU budget over the whole run. If the budget runs out, do not publish what you could not measure.
Start no new GPU work in the last ~20 minutes, and make sure the last version you published is your best
measured one.

Nothing wakes you between turns: there is no timer, notification or callback. Wait for GPU jobs inside your turn
(`gpurun job last --wait 600`). A turn is the only place work happens -- between turns no code of yours runs,
though GPU jobs you submitted keep running. If your session ends while time is left, the harness resumes it
with the time that is left; ending early only wastes that time.
