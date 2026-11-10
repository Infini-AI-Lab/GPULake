# Results: many agents, one GPU

Host: 8× H200 NVL, shared with other users. Coordinator: this repo at the commit that adds this file.
Method and scripts: [README.md](README.md).

## Summary

* **Requesting the GPU for the whole session wastes ~70% of it.** In both experiments a lease held for an
  agent's session ran jobs only ~30% of the time; the rest the agent was thinking, editing or compiling, and
  every other agent waited.
* **Short submitted jobs let N agents share one GPU** until the GPU itself is the limit: with 8 emulated
  agents the GPU ran jobs 98% of the time and all 8 finished in 10 min instead of 33 min; 8 real coding agents
  (Claude Code, Codex) on 8 different CUDA problems all solved them in 5.6 min on one GPU.
* **Pipelining CPU and GPU work** (`gpurun submit`, then prepare the next candidate while the job is queued or
  running) helps most below saturation: 1 agent finishes 19% sooner, 4 agents spend 21% less time blocked.
  Once the GPU is saturated (≥ 8 agents here) the GPU is the bottleneck either way.

## E1: emulated agents (1 GPU, `--gpu-mode sleep`)

Each agent: 12 iterations of ~15 s CPU work (half of it independent of the last result) and ~5 s GPU work
(lognormal, σ = 0.5); 180 s CPU + 62 s GPU per agent on average, i.e. an agent needs the GPU ~26% of its
time, so one GPU saturates at ~4 agents. Same seed, so every policy gets the same work.

| policy | agents | makespan | mean session | mean blocked | GPU busy | lease held | held idle | steps/min | overhead/step |
|---|---|---|---|---|---|---|---|---|---|
| hold | 1 | 225 s | 225 s | 75 s | 32% | 100% | 68% | 3.2 | 0.5 s |
| batch | 1 | 224 s | 224 s | 74 s | 31% | 32% | 1% | 3.2 | 0.4 s |
| submit | 1 | 181 s | 181 s | 31 s | 39% | 39% | 0% | 4.0 | 0.4 s |
| hold | 2 | 525 s | 378 s | 197 s | 30% | 100% | 70% | 2.7 | 1.0 s |
| batch | 2 | 293 s | 270 s | 89 s | 49% | 50% | 1% | 4.9 | 0.5 s |
| submit | 2 | 247 s | 224 s | 43 s | 57% | 57% | 0% | 5.8 | 0.4 s |
| hold | 4 | 949 s | 607 s | 439 s | 28% | 100% | 72% | 3.0 | 0.6 s |
| batch | 4 | 346 s | 303 s | 135 s | 74% | 76% | 2% | 8.3 | 0.5 s |
| submit | 4 | 299 s | 274 s | 106 s | 86% | 86% | 0% | 9.6 | 0.5 s |
| hold | 8 | 2003 s | 1117 s | 940 s | 28% | 100% | 72% | 2.9 | 1.0 s |
| batch | 8 | 600 s | 553 s | 377 s | 92% | 95% | 3% | 9.6 | 0.8 s |
| submit | 8 | 599 s | 573 s | 397 s | 98% | 98% | 0% | 9.6 | 1.2 s |
| batch | 16 | 1263 s | 1210 s | 1030 s | 97% | 99% | 3% | 9.1 | 1.2 s |
| submit | 16 | 1136 s | 1094 s | 914 s | 99% | 99% | 0% | 10.1 | 0.7 s |

*blocked*: time an agent was neither thinking nor editing. *GPU busy*: a job ran on the GPU. *held idle*: a lease
held the GPU but no job ran. *overhead/step*: job run time minus the requested GPU work (container start).

![summary](results/e1-sleep/summary.png)

* **hold** serializes agents: whoever holds the lease keeps the GPU through its thinking time, so GPU
  throughput stays at one agent's (~3 steps/min) however many agents there are, and the k-th agent waits for
  all before it (8 agents: 33 min, mean blocked 15.7 min).
* **batch / submit** interleave agents; the GPU's job share rises from 31–39% (1 agent) to 98–99% (8–16), and
  throughput reaches ~10 steps/min, the GPU's limit for 5 s steps plus ~0.7 s job start. With 16 agents
  `submit` finishes within ~2% of the lower bound (985 s of GPU work + start overheads).
* **submit vs batch:** overlapping the independent half of the CPU work with the agent's own GPU step cuts
  blocked time by 58% (1 agent), 52% (2), 21% (4). At ≥ 8 agents the queue dominates and they converge.

Timelines (blue: CPU work, orange: the agent's job on the GPU, red: lease held, grey: blocked):

![4 agents](results/e1-sleep/timeline-n4.png)

*Sleep mode:* GPU steps held the leased GPU without running kernels, because the only GPUs available to this
experiment were in use by other users' services; scheduling metrics are the same, but SM utilization was not
measured. `--gpu-mode kernel` (`gpu_work.py`, a PTX spin kernel on all SMs) is ready for a rerun on an idle GPU.

## E2: real coding agents (1 GPU, Harbor 0.25)

8 MLE-Bench CUDA kernel tasks (correctness + a speed bar, binary reward), 4 for Claude Code (claude-sonnet-5-5)
and 4 for Codex (gpt-6.1-sol), all trials at once, one GPU (an idle H200 lent for the demo). Same tasks,
two playbooks:

* **share** (gpucoord's default instructions): compile on the CPU, submit each GPU step as a short job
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
(outside gpucoord) had started on it, which the coordinator respects, so the agent timed out after 45 min without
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

## Found and fixed along the way

* **False "GPU also used outside the lease" alarms.** While a CUDA process starts or exits (here: the lease's
  own job running `nvcc -arch=native`, `ncu`, `nsys`), NVML can show memory in use with no process for a
  moment; the coordinator counted that as foreign use, and a GPU with foreign use must then sit out the settle
  period (60 s) after the lease. Reproduced with the agents' commands (1 alarm in 6 jobs); with
  `pool.hidden_grace` (the state must last 10 s) there were none in 10 jobs, while a real foreign process
  (another user's) was still reported, with its PID's cgroup and command line in the log.
* **Codex skill location under Harbor 0.25:** the skill is now also installed into Harbor's per-trial
  `CODEX_HOME`, where the instructions point.
