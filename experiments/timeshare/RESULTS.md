# Results: many agents, one GPU

Host: 8× H200 NVL, shared with other users. Coordinator: this repo at the commit that adds this file.
Method and scripts: [README.md](README.md).

## Summary

* **Requesting the GPU for the whole session wastes ~70% of it.** In both experiments a lease held for an
  agent's session ran jobs only ~30% of the time; the rest the agent was thinking, editing or compiling, and
  every other agent waited. With real kernels, SM utilization while such a lease held the GPU was 24–29%.
* **Short submitted jobs let N agents share one GPU** until the GPU itself is the limit: with 8 emulated
  agents running real kernels the GPU ran jobs 92% of the time at 99% SM utilization, and all 8 finished in
  10 min instead of 33 min; 8 real coding agents (Claude Code, Codex) on 8 different CUDA problems all solved
  them in 5.6 min on one GPU.
* **Pipelining CPU and GPU work** (`gpurun submit`, then prepare the next candidate while the job is queued or
  running) helps most below saturation: 1 agent finishes 20% sooner, 2 agents spend 48% less time blocked.
  Once the GPU is saturated (≥ 8 agents here) the GPU is the bottleneck either way.

## E1: emulated agents (1 GPU)

Each agent: 12 iterations of ~15 s CPU work (half of it independent of the last result) and ~5 s GPU work
(lognormal, σ = 0.5); 180 s CPU + 62 s GPU per agent on average, i.e. an agent needs the GPU ~26% of its
time, so one GPU saturates at ~4 agents. Same seed, so every policy gets the same work. Policies: see
[README.md](README.md#e1-emulated-agents).

### Real kernels (`--gpu-mode kernel`)

Each GPU step runs a spin kernel on all SMs for its duration (`gpu_work.py`). Runs with ≤ 4 agents on GPU 2,
the rest on GPU 7; hold with 4 and 8 agents was rerun on GPU 7 because another user's processes used GPU 2
during those runs (the coordinator waited for them, adding gaps). No foreign use in any run below.

| policy | agents | makespan | mean session | mean blocked | GPU busy | lease held | held idle | steps/min | overhead/step | SM util while leased |
|---|---|---|---|---|---|---|---|---|---|---|
| hold | 1 | 230 s | 230 s | 80 s | 33% | 100% | 67% | 3.1 | 0.9 s | 29% |
| batch | 1 | 229 s | 229 s | 79 s | 33% | 34% | 1% | 3.1 | 0.9 s | 84% |
| submit | 1 | 184 s | 184 s | 34 s | 41% | 41% | 0% | 3.9 | 0.9 s | 87% |
| hold | 2 | 522 s | 376 s | 195 s | 29% | 100% | 70% | 2.8 | 0.9 s | 25% |
| batch | 2 | 299 s | 276 s | 95 s | 52% | 53% | 1% | 4.8 | 0.9 s | 86% |
| submit | 2 | 253 s | 230 s | 49 s | 61% | 61% | 0% | 5.7 | 0.9 s | 92% |
| hold | 4 | 958 s | 611 s | 443 s | 29% | 100% | 71% | 3.0 | 0.8 s | 25% |
| batch | 4 | 361 s | 323 s | 155 s | 77% | 79% | 2% | 8.0 | 0.9 s | 91% |
| submit | 4 | 324 s | 299 s | 131 s | 84% | 84% | 0% | 8.9 | 0.8 s | 98% |
| hold | 8 | 1987 s | 1119 s | 943 s | 28% | 100% | 72% | 2.9 | 0.8 s | 24% |
| batch | 8 | 611 s | 564 s | 387 s | 88% | 90% | 2% | 9.4 | 0.6 s | 98% |
| submit | 8 | 598 s | 573 s | 397 s | 92% | 92% | 0% | 9.6 | 0.8 s | 99% |
| batch | 16 | 1246 s | 1198 s | 1018 s | 92% | 95% | 3% | 9.2 | 0.9 s | 93% |
| submit | 16 | 1218 s | 1171 s | 991 s | 93% | 94% | 0% | 9.5 | 0.8 s | 99% |

*blocked*: time an agent was neither thinking nor editing. *GPU busy*: a job ran on the GPU. *held idle*: a lease
held the GPU but no job ran. *overhead/step*: job run time minus the requested GPU work (container start, CUDA
init). *SM util while leased*: mean NVML utilization over 1 s samples while one of our leases held the GPU.

![summary](results/e1-kernel/summary.png)

* **hold** serializes agents: whoever holds the lease keeps the GPU through its thinking time, so GPU
  throughput stays at one agent's (~3 steps/min) however many agents there are, the k-th agent waits for all
  before it (8 agents: 33 min, mean blocked 15.7 min), and the SM is busy only a quarter of the leased time.
* **batch / submit** interleave agents; the GPU's job share rises from 33–41% (1 agent) to 92–93% (8–16), at
  93–99% SM utilization while leased, and throughput reaches ~9.5 steps/min, the GPU's limit for 5 s steps
  plus ~0.8 s job start.
* **submit vs batch:** overlapping the independent half of the CPU work with the agent's own GPU step cuts
  blocked time by 57% (1 agent), 48% (2), 15% (4). At ≥ 8 agents the queue dominates and they converge.
* **Real kernels vs sleep:** makespans are within 8% of the sleep runs below (most within 2%; submit is
  +8% with 4 agents and +7% with 16): real jobs add CUDA init to each step (overhead 0.8–0.9 s vs 0.4–1.2 s)
  and a hand-off gap between jobs (see "Found along the way").

Timelines (blue: CPU work, orange: the agent's job on the GPU, red: lease held, grey: blocked):

![4 agents](results/e1-kernel/timeline-n4.png)

### Without kernels (`--gpu-mode sleep`)

The same sweep with GPU steps that hold the leased GPU without touching it (run first, while no GPU was free
for real kernels). Scheduling metrics only; [results/e1-sleep/](results/e1-sleep/).

| policy | agents | makespan | mean blocked | GPU busy | lease held | held idle | steps/min |
|---|---|---|---|---|---|---|---|
| hold | 1 / 2 / 4 / 8 | 225 / 525 / 949 / 2003 s | 75 / 197 / 439 / 940 s | 32 / 30 / 28 / 28% | 100% | 68–72% | 3.2 / 2.7 / 3.0 / 2.9 |
| batch | 1 / 2 / 4 / 8 / 16 | 224 / 293 / 346 / 600 / 1263 s | 74 / 89 / 135 / 377 / 1030 s | 31 / 49 / 74 / 92 / 97% | 32–99% | 1–3% | 3.2 / 4.9 / 8.3 / 9.6 / 9.1 |
| submit | 1 / 2 / 4 / 8 / 16 | 181 / 247 / 299 / 599 / 1136 s | 31 / 43 / 106 / 397 / 914 s | 39 / 57 / 86 / 98 / 99% | 39–99% | 0% | 4.0 / 5.8 / 9.6 / 9.6 / 10.1 |

## E2: real coding agents (1 GPU, Harbor 0.25)

8 MLE-Bench CUDA kernel tasks (correctness + a speed bar, binary reward), 4 for Claude Code (claude-sonnet-5-5)
and 4 for Codex (gpt-6.1-sol), all trials at once, one GPU (an idle H200 lent for the demo). Same tasks,
two playbooks:

* **share** (gpulake's default instructions): compile on the CPU, submit each GPU step as a short job
  (`gpurun submit`), freeze candidates in `runs/vN/`.
* **hold**: request one GPU lease for the whole session at the start, run every GPU command on it, release at
  the end.

| same 7 agents/tasks, one GPU | share | hold |
|---|---|---|
| solved (reward 1.0) | 7 | 7 |
| all agent sessions done after | 5.6 min | 16.1 min |
| mean agent session | 2.7 min | 5.9 min |
| mean / max wait for the first GPU | 4 / 18 s | 207 / 498 s |
| GPU time held by agents' leases | 130 s | 905 s |
| GPU time agents' jobs ran | 129 s | 269 s |
| held but idle (share of held) | 0% | 70% |

With all 8: share solved 8/8 with every session done in 5.6 min. In the hold run, the 8th agent
(cuda-radix-partition) queued behind the others' session-long leases; when the GPU came free another user's job
(outside gpulake) had started on it, which the coordinator respects, so the agent timed out after 45 min without
a GPU (reward 0). That run is in [results/e2/compare.md](results/e2/compare.md) too.

Observations from the agents' actual behavior (share run): every GPU step of all 8 agents went through
`gpurun submit` (27 submissions, 26 ran, one cancelled by its agent; no plain leases), with limits of 1.2–6
min; 4 of the 8 agents first probed the GPU with a one-second `nvidia-smi` job; Codex agents followed the `runs/v1`, `v2`, `v3`, `final` layout. Some agents
still ran the task's `build.sh` (compile + run) inside the GPU job, so jobs include compile time; under hold,
agents re-ran `build.sh` on their lease freely, which is why their job time is twice as long.

share:

![share](results/e2/share-timeline.png)

hold (grey in the utilization strip from ~11 min: another user's job on the GPU):

![hold](results/e2/hold-timeline.png)

## E3: 8 coding agents build inference servers on one GPU (Harbor 0.25)

Two open-ended tasks from [demo-tasks](../demo-tasks/README.md), no internet, graded on throughput behind
quality gates and a manual audit: build an OpenAI-style server for Qwen3.5-2B (gate: MATH500 accuracy) and a
TTS server for Ming-3.0-tts-0.5B (gates: Whisper WER, CAM++ voice similarity, durations). 4 trials per task,
2 Claude Code (claude-sonnet-5-5) and 2 Codex (gpt-6.1-sol), all at once on one H200 (GPU 7). Each sandbox:
4 CPUs, no GPU, 5 h; each agent 30 GPU-minutes; leases at most 30 min; graders exempt from the budget.

| task | harness (trial) | reward (x baseline) | quality | agent time |
|---|---|---|---|---|
| Ming TTS | claude-code (CPPRaXg) | 664.8 | WER 0.016, sim 0.928 | 105 min |
| Ming TTS | claude-code (2RayShc) | 652.4 | WER 0.011, sim 0.929 | 101 min |
| Ming TTS | codex (oKapQQw) | 501.0 | WER 0.015, sim 0.925 | 62 min |
| Ming TTS | codex (RECbAW2) | 414.8 | WER 0.014, sim 0.930 | 51 min |
| Qwen3.5-2B | codex (cPH9mEW) | 23.7 | MATH 29/50 | 103 min |
| Qwen3.5-2B | codex (N9VVo9i) | 20.5 | MATH 32/50 | 113 min |
| Qwen3.5-2B | claude-code (rqv5Ry2) | 15.7 | MATH 31/50 | 28 min |
| Qwen3.5-2B | claude-code (LWrSajr) | 7.1 | MATH 33/50 | 23 min |

All 8 passed every gate, and a code audit of each served engine found no rule broken (full model on every
request, no caching or benchmark detection, nothing below bf16, no serving framework). The speedups come
from continuous batching under CUDA graphs, fused Triton kernels and, for two Qwen engines, the model's own
MTP head as a one-token draft.

| GPU sharing | |
|---|---|
| run (launch to last grade) | 1 h 54 min |
| leases / jobs | 136 / 136 |
| GPU time leased / running jobs | 91% / 91% of the run |
| queue wait, median / p95 / max | 2.0 / 5.8 / 7.5 min |
| agents waiting at the busiest | 5 |
| GPU-minutes per agent (budget 30) | 3.8 - 23.7 |
| NVML utilization while leased | 17% (much of a job is loading the model and starting the engine) |

![e3](results/e3/timeline.png)

The live monitor (`python -m gpulake.monitor RUN_DIR`) during the run, 9 minutes in:

![monitor](results/e3/monitor.png)

## Found along the way

* **GPU hand-off gap with real CUDA jobs (open).** When a job exits and the next one is already queued, the
  GPU stays unassigned for 0.38 s on average (p90 0.78 s) with real kernels, vs 0 s in sleep mode: the
  exiting process's memory is still visible to NVML at release, so the coordinator only grants the GPU on a
  later tick (1 s). With 192 five-second jobs (submit, 16 agents) that is ~73 s of 1218 s, i.e. GPU busy
  93% instead of 99%. Fix: after a release, re-check the GPU every ~100 ms until it is clear instead of
  waiting for the next tick.
* **Real agents' GPU jobs were mostly not kernel time** (E2 share run: SM utilization 8% while leased). The
  tasks' kernels run for milliseconds; 92 of 164 s of the agents' job time was in jobs that also compiled
  (the tasks' `build.sh` compiles with `-arch=native`, which needs a visible GPU, so agents ran it as a
  job; in the sandbox nvcc silently falls back to a default architecture). Since then: `gpurun gpus` /
  `gpu_info` tell agents the GPU model and `nvcc -arch` to use, and the skill and guide have a "make each GPU
  job count" section (compile in the sandbox, fail-fast one-job experiments, narrowed profilers, JIT caches
  on the workspace). Not yet re-measured with real agents.

* **False "GPU also used outside the lease" alarms.** While a CUDA process starts or exits (here: the lease's
  own job running `nvcc -arch=native`, `ncu`, `nsys`), NVML can show memory in use with no process for a
  moment; the coordinator counted that as foreign use, and a GPU with foreign use must then sit out the settle
  period (60 s) after the lease. Reproduced with the agents' commands (1 alarm in 6 jobs); with
  `pool.hidden_grace` (the state must last 10 s) there were none in 10 jobs, while a real foreign process
  (another user's) was still reported, with its PID's cgroup and command line in the log.
* **Codex skill location under Harbor 0.25:** the skill is now also installed into Harbor's per-trial
  `CODEX_HOME`, where the instructions point.
* **Harbor's egress proxy drops waiting requests after 15 s.** Every sandbox with a network policy reaches the
  coordinator through Harbor's gost sidecar, which closes a connection that has received no response byte for
  15 s (later gaps in a started response are fine; reproduced with the sidecar image). `gpurun` long-polls of
  up to 300 s were cut, and a verifier queued behind another user's job gave up after ~9 min instead of its
  4 h. Fix: waiting API calls send their headers within 5 s and a space every 5 s until the JSON body
  (`gpulake/api.py`, `tests/test_api_keepalive.py`); through the real sidecar a 37 s queue wait now succeeds.

## E4: holding vs sharing two GPUs, and a dedicated baseline (Qwen3.5-2B serving)

8 agents (4 Claude Code, 4 Codex) on serve-qwen35-2b, GPUs 6 and 7, 4 CPUs, 5 h, 1 GPU-hour budget each.
`share`: the default playbook (short jobs, leases ≤ 30 min). `hold`: the `hold` playbook (one lease per
session, leases ≤ 1 h). `dedicated`: 1 Claude Code + 1 Codex agent alone on GPUs 2 and 3, share playbook.

| | hold | share |
|---|---|---|
| first-GPU wait, median (max) | 49 min (73) | 0.4 min (1.5) |
| held GPU time with no job | 57% | 0% |
| GPU-min occupied / running jobs | 162 / 72 | 78 / 78 |
| run length | 86 min | 108 min (one Codex agent alone for its last hour) |
| Claude Code: agent time, reward | 73–85 min, 8.3–14.5 | 16–22 min, 15.6–17.8 |
| Codex: agent time, reward | 25–86 min, 19.6–21.0 | 40–110 min, 9.0–22.4 (one failed the MATH500 gate) |
| passed | 8/8 | 7/8 |

Dedicated: Claude Code 15.5 (12.6 min), Codex 8.6 (159 min). Under hold, the first two Codex agents kept both
GPUs for 24–46 min each, running jobs < 50% of it; the Claude Code agents waited 52–73 min, then used 3–8
GPU-minutes. Timelines: `blog/timeline-q8-hold.png`, `blog/timeline-q8-share.png`. No login tokens in the outputs.

## E5: real coding agents on rented GPUs (RunPod + Vast.ai)

Pool: local GPU 7 plus 2 RunPod and 2 Vast.ai slots (RTX 4090, image `nvidia/cuda:12.8.1-devel-ubuntu24.04`,
config `cloud-backends.yaml`). Agents (Claude Code claude-sonnet-5-5, Codex gpt-6.1-sol) may use only the rented
slots (`--agent-backends runpod,vast`); the graders lease local GPU 7. MLE-Bench CUDA kernel tasks, binary reward.

| run | tasks (Claude Code; Codex) | solved | agent jobs on rented GPUs | machines rented / warm reuses | wall time |
|---|---|---|---|---|---|
| 2 | topk-indices, radix-partition; histogram-atomics, blockwise-softmax | 3 / 4 | 8 | 5 / 3 | 12 min |
| 3 | fp8-cast-pack, warp-scan-segmented; linear-recurrence, relu2-aggregation | 4 / 4 | 20 | 4 / 13 | 15 min |

* Machines were reachable 32–123 s after the grant (RunPod 32–50 s; Vast.ai 51–122 s).
* Radix-partition (run 2): its first machine (Vast.ai) never came up; the job sat in "starting" until the
  lease expired. The agent resubmitted, reached 134x on the 4090, and missed the bar on the H200 grader by a hair
  (69.0x vs 70x): tuned for different hardware. Since then a machine that fails or times out
  (`boot_timeout`) puts a submitted job back in the queue (`J.. requeued`), and the lease clock starts when the
  machine is up (`L..: clock starts 47s later`), so boot time is not charged to the agent.
* Two agent jobs in run 3 exited 127: one ran a binary it had not built yet, one called `nsys` (not in the image).
* Cloud spend for all live testing after the $5 cap (preflights, a stopped first run, runs 2 and 3), from the
  providers' balances: RunPod $1.07, Vast.ai $0.54. No machines left; agents' logins never reached a machine.

Found and fixed on the way (each first seen with real agents or real providers):
* RunPod's API rate limit (HTTP 429) when four agents start jobs at once: machine addresses are cached and asked
  again only when a connection fails; 429s back off.
* `--snapshot` jobs saw the image's `/app`: the working directory is now archived from the live sandbox at
  submit time (a `docker commit` leaves out volumes).
* Binaries built in the sandbox (Ubuntu 24.04) failed on Ubuntu 22.04 machine images: use the task's base image.
  RunPod needs an sshd start command for non-RunPod images; Vast.ai's own ssh setup fails on Ubuntu 24.04 CUDA
  images (`start_sshd: true` installs and starts sshd). SSH sessions miss the image's ENV (PATH to nvcc): jobs
  load it from the container's main process.
* `gpurun gpus` listed the local H200 (graders only) to agents that may only use 4090s: it now lists the GPUs the
  asking agent may use, with the backend's declared `compute_cap` before any machine has booted.
* The agent's environment (sent by gpurun) carries its Claude / Codex tokens: variables that look like
  credentials are not sent to rented machines (`pass_env` to allow one).
* After a restart, the orphan sweep could terminate a machine the coordinator was just creating; a stopped
  coordinator left warm machines rented. Now: the sweep waits, and on stop (SIGTERM too) machines not running a
  job are given back.
* Vast.ai: an offer can be rented by someone else between search and rent: the next offer is tried.

![run 2](results/e5/timeline-run2.png)
![run 3](results/e5/timeline-run3.png)

### E5b: machines running the sandbox's own image (`image: sandbox`)

The cuda-topk-indices task image (13.1 GB, Ubuntu 24.04, CUDA 12.8, CUTLASS, flashinfer; its apt sources
stripped) pushed privately to ghcr.io (381 s the first time; the sshd layer added later: 4 s), pulled by the
providers with a `read:packages`-only token. One job each: `/etc/os-release`, the CUTLASS / flashinfer
headers, and the task's own `build.sh` on the rented 4090: all from the sandbox image.

| | ready after grant | job |
|---|---|---|
| RunPod (RTX 4090) | 80 s | exit 0, built and ran the harness |
| Vast.ai (RTX 4090) | 172 s | exit 0, built and ran the harness |

First attempt failed on both (20 min, ~$0.43): the image strips its apt sources, so installing sshd at boot
failed silently. Fix: add sshd in a layer on this host before pushing (a failure shows in seconds). Also found:
RunPod's hourly REST limit (now: GraphQL fallback; one pod was terminated through GraphQL by hand), stale
Vast.ai offers on a busy market (now: up to 10 offers, then a second search), and local snapshot images left
behind by remote `--snapshot` jobs (now dropped). Cloud spend since the $5 cap, all testing: RunPod $1.44,
Vast.ai $0.84.

### E5c: Modal and Daytona backends

Same smoke job as E5 (nvcc build + run on the GPU, env filtering, files copied back, a live log, a signal,
stop), from a local sandbox, through `PodBackend`:

| | result |
|---|---|
| Modal, `gpu_type: [L4, A10G, T4]` | no L4 within 90 s, then an A10G in 0.4 s; ready 2 s later; every check passed; $0.007 |
| Modal, `image: sandbox` (the 13 GB private ghcr task image, read-only token) | image built on Modal in 125 s, A10G; the task's `build.sh` compiled and ran with the image's CUTLASS / flashinfer |
| Daytona, RTX-4090 (2026-11-15) | refused: "Organization doesn't have GPU credits" (account setting) |
| Daytona, RTX-4090 (2026-11-19, after adding credits) | every check passed: job started 73 s after the grant; `nvidia-smi` saw the 4090, `nvcc -arch=native` build and run; `CLAUDE_CODE_OAUTH_TOKEN` filtered, `MY_SETTING` passed; exit code 3 returned; file copied back; polled live log; SIGUSR1 delivered; stop in 5 s (exit 143); sandbox deleted (asynchronously: still listed right after shutdown, gone a minute later); $0.009 |
| Daytona, same path on a CPU-only sandbox | every check passed except the GPU ones (exit code, env filtering, copy back, polled log, signal, stop, cleanup) |

Found on the way: Modal's `Sandbox.create` waits silently while no GPU of the type is free (three 7- to
15-minute hangs on L4 before this was understood; an abandoned request leaves no sandbox, checked); Daytona
GPU sandboxes must be ephemeral; Daytona deletes asynchronously (the listing now skips sandboxes being
destroyed).

## E6: agent usability, and a mixed local + RunPod + Vast.ai + Modal pool

**Where agents lost time** (mined from E2–E5: 26 trials, 303 agent GPU jobs; details in the commit log):
queued jobs never said why (one agent polled 23 times for a job blocked by another user's processes);
`run_s` included a rented machine's boot; `-t 5m` was rejected (6 of 26 trials failed their first submit);
agents guessed job ids (10 calls); jobs were submitted before their binary existed; hold-style leases sat
57% idle while others queued; Codex polled (149 status checks before jobs ended) and Claude Code blocked.
Changes: `waiting_for`, `setup_s`, durations, `last` / `-q` / `--wait-end`, fail-fast submits, limit
denials that say what is in flight, `idle_reclaim_contended`, GPU facts (SM count, clock, bandwidth,
remote tools), and docs that teach one blocking wait instead of polling.

**Hand-off gap** (8 emulated agents, `submit`, real kernels, same seed, old and new code side by side on
GPUs 7 and 6): mean 0.284 s -> 0.073 s, p90 0.653 -> 0.124 s (79 hand-offs; a rerun of the new code: 0.061 s).

**Real agents** (`mixed-backends.yaml`: local GPU 7 + one slot each on RunPod, Vast.ai, Modal; no backend
restriction, the scheduler places work; run3's four kernel tasks, Claude Code + Codex): done in 7 min,
18 jobs (16 local, 1 RunPod, 1 Vast.ai). Per trial, vs E5: 7.5 GPU-tool calls (14.5), 1.2 status / job / log
checks (7.0), and the new calls used at once: 4.5 per trial of `--wait-end`, `submit -q`, `last`; a Codex
agent added `--retry-denied -w 1800` right after a limit denial suggested it. Different setup from E5 (agents
could use the local GPU), so not a controlled comparison. 3 of 4 tasks solved; the fourth was not graded:

* **Grader on a rented GPU (fixed).** With agents unrestricted, a grader asked for a GPU while the local one
  was busy and got RunPod; its reward file under /logs never came back. Graders now ask for `--backend local`
  (Harbor plugin, `gpulake_verifier_backend`), and the demo policy pins `*.verify` to local.
* **A job waited for a Vast.ai boot while the local GPU was free** (the agent noticed, stopped it, and resubmitted
  with `--backend local`; its `gpurun stop` did nothing on a starting job and the job stayed `starting`).
  Now such a job moves to a GPU ready now, and stop / release cancel a job waiting for its machine.

Cloud spend: about $0.12 (RunPod $0.08 and Vast.ai, Modal unused); no machines left.

## E7: no local GPUs (a laptop / CPU server renting everything)

**Coordinator on a GPU-less host.** In a container without NVIDIA devices or NVML (`NVML Shared Library Not
Found`), the coordinator started with `local_gpus: auto` ("no local GPUs ... only rented GPUs are scheduled"),
pool `["modal:0"]`. Through `gpurun` from an agent sandbox: `gpurun gpus` says the server has no GPUs of its
own; `--backend local` is refused with that reason; `submit --sync /tests --sync /logs/out --wait-end` ran
on a Modal T4 (setup 10.4 s, run 6.7 s) and the file it wrote under `/logs/out` came back. On stop, the
Modal sandbox was given back. (Found: SDK providers no longer need `ssh-keygen`.)

**Real agents, `harbor_demo.py --gpu none`** (`mixed-backends.yaml`: one slot each on RunPod, Vast.ai, Modal;
run3's four kernel tasks; agents and graders all on rented GPUs, graders with `/tests` and `/logs/verifier`
synced):

| run | leases (RunPod / Vast.ai / Modal) | graded | solved | wall | spend |
|---|---|---|---|---|---|
| first | 25 (9 / 10 / 6) | 3 of 4 | 1 | 15 min | ~$0.45 |
| after the fixes | 28 (7 / 9 / 12) | 4 of 4 | 2 | 18 min | ~$0.58 |

* First run, two bugs, both fixed: remote jobs inherited the launcher's `umask 077`, so a grader's reward came
  back mode 600 and Harbor could not read it (3 trials); and a grader whose RunPod lease found "no instances
  available" failed instead of moving on (now the same lease goes back to the front of the queue for other GPUs).
* The two unsolved tasks were correct but under speed bars set on the H200 (fp8: 11.5x of 20x; warp-scan:
  4.0x of 10x on a rented 4090 / L4); the same tasks pass on the H200. Rented graders need bars calibrated for
  the GPUs they run on.
* Each machine's boot (38-113 s) moved its lease clock (`clock starts 53s later`), so agents were not charged
  for it. No machines left, no login tokens in the outputs.

## E8: fault tolerance, with machines killed under real agents

Same setup as E7 (no local GPUs; one slot each on RunPod, Vast.ai, Modal; four kernel tasks; agents and graders
on rented GPUs) plus a chaos monkey that terminated a random running machine through its provider's API every
2-2.5 min (4 kills: 2 under running jobs' leases, 2 idle). Done in 26 min, 29 jobs.

| kill | machine | detected after | outcome |
|---|---|---|---|
| 1 | Vast.ai, idle (warm) | 21 s (health check) | given back, counted against Vast.ai |
| 2 | RunPod, running J17 | 4 s | J17 rerun; it was pinned to `--backend runpod` (one slot) and the rerun could not run anywhere: the agent cancelled it after 7.5 min (fixed since, below) |
| 3 | Modal, running J18 | 3 s | J18 rerun on another backend, exit 0 |
| 4 | Vast.ai, running J19 | 29 s | J19 rerun, exit 0 |

All four tasks graded, the same results as without chaos (linear-recurrence, relu2 solved; fp8 and warp-scan
correct but under their H200-calibrated bars on the rented GPUs). Spend ~$0.64; no machines left, none unterminated.

Found and fixed: (1) a rerun avoided the slot its machine was lost on even when that was the only slot it could
use: now that is only a preference, and a machine lost while running costs a 1-min cool-down (`lost_cooldown`),
not 5. Checked live: a `--backend modal` job whose sandbox was killed ran again on a new Modal machine a minute
later, exit 0, in the agent's one `--wait-end` call. (2) A 1-min job's lease expired while Modal was still finding
it a GPU: a lease no longer expires while its job waits for its machine.

Earlier live checks (single faults): a Modal sandbox terminated under a running job (detected in 4 s, the job
rerun on RunPod, exit 0); a RunPod pod deleted under an interactive lease (detected in 10 s, the same lease id got
other GPUs); a Modal sandbox killed under a lease the agent kept using (its next command waited for the new GPUs
and ran on RunPod). Unit tests: `tests/test_faults.py` (15 cases).
