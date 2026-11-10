# Many agents, one GPU

Can many coding agents, each working on its own problem, share one GPU without slowing each other down?
Only if they use it efficiently: an agent iterating on GPU code (think → edit → compile → run → read the
result → …) needs the GPU only while something runs on it. Holding a lease for the whole session leaves the
GPU idle while the agent thinks and blocks every other agent.

This directory has two experiments:

| | What runs | What it shows |
|---|---|---|
| **E1: emulated agents** (`run.py`, `agent_emu.py`, `analyze.py`) | N agents alternating CPU and GPU steps with a fixed, seeded workload, through the real coordinator, job containers and `gpurun` | A controlled comparison of three ways to use the GPU, N = 1 to 16 agents per GPU |
| **E2: real agents** (`harbor_demo.py`, `analyze_harbor.py`) | Claude Code and Codex on different MLE-Bench CUDA kernel tasks in Harbor 0.25, all on one GPU | The playbook and `gpurun submit` working for real agents |

## The harness

What makes agents share well:

1. **`gpurun submit`** (MCP `gpu_submit`): queue a GPU step and return at once. The job starts by itself when
   the GPU is free and gives it back when it exits; the agent keeps working and collects the result with
   `gpurun job J --wait`. No lease is held while the agent thinks. With `--snapshot` the job runs the sandbox
   as it was at submit time, so the agent can keep editing.
2. **The playbook** in the agents' instructions and skill (`integrations/skill/gpucoord/SKILL.md`,
   `integrations/{claude-code/CLAUDE.md,codex/AGENTS.md}`): compile and check on the CPU, submit each GPU step
   as a short job with an honest time limit, freeze the candidate in its own directory, put several
   measurements in one job, keep one or two jobs in flight.
3. **Short, honest time limits** let the scheduler backfill short jobs into gaps, and are enforced.
4. **`gpuctl report`**: per GPU, the share of time held by leases, running jobs, held but idle, and SM
   utilization; per agent, GPU time held vs used and queue waits.

## E1: emulated agents

`agent_emu.py` runs inside each agent's sandbox. Every iteration has CPU work (`prep`: write and compile the
next candidate, which does not need the last result; `dep`: read the last result and decide, which does) and a
GPU step. In the runs reported in [RESULTS.md](RESULTS.md) each agent does 12 iterations of ~15 s CPU work and
~5 s GPU work. The three policies do identical work and differ only in how they get the GPU:

| policy | how the agent uses the coordinator |
|---|---|
| `hold` | request one lease for the whole session up front, run every GPU step on it, release at the end ("request all the time at once") |
| `batch` | one short lease per GPU step (`gpurun batch`); the agent blocks while queued and running |
| `submit` | `gpurun submit` per GPU step, pipelined: while step i is queued or running the agent prepares candidate i+1, then waits for result i and finishes candidate i+1 |

**`hold`: one lease for the whole session.** What an agent does when told "here is a GPU, use it". The GPU
sits idle during the agent's CPU work (~70% of the lease here), and every other agent waits until the holder's
whole session is over, so agents run one after another: total time grows linearly with the number of agents,
and the GPU stays ~28% busy however many agents there are.

**`batch`: one short blocking job per GPU step.** For each step the agent runs
`gpurun batch -t 1m -- python bench.py`: request a lease, wait in the queue, run the command, release the GPU
the moment it exits. The GPU is held only while a step runs, so other agents' steps fill the gaps (8 agents:
GPU running jobs 92% of the time instead of 28%). What is left: while its step is queued and running, the agent
does nothing.

**`submit`: short jobs in the background.** For each step the agent runs
`gpurun submit -t 1m -- python bench.py`, which returns a job id at once. The GPU sees the same short leases as
in `batch`, but the agent does not wait: while job i is queued or running it does the part of the next
iteration's CPU work that does not need job i's result (`prep`, half of it in the emulation), then
`gpurun job Ji --wait`, then the part that does (`dep`), then submits the next step. This is a real agent
writing candidate v3 while v2 benchmarks. It helps most while the GPU has spare capacity (1 agent: 19% sooner;
4 agents: 21% less time blocked); once the GPU is saturated (≥ 8 agents here) the queue dominates and
`batch` and `submit` converge.

One agent's iterations under each policy (`q`: queued):

```
hold    lease: [=================== the whole session ===================]
        agent:  CPU......GPU CPU......GPU CPU......GPU
batch   agent:  CPU......[q GPU] CPU......[q GPU] CPU......[q GPU]
submit  agent:  CPU......[submit] prep(next)....[wait] dep [submit] prep(next)....[wait] ...
        GPU:                     [q GPU]                    [q GPU]
```

In E2 the **share** playbook teaches real agents the `submit` pattern; the **hold** playbook tells them to take
one lease for the whole session.

Same seed → same workloads for every policy. GPU steps either run a real kernel that keeps every SM busy
(`--gpu-mode kernel`, `gpu_work.py`), or hold the leased GPU without touching it (`--gpu-mode sleep`); the
scheduling metrics are the same, and sleep mode is safe on a GPU someone else is using.

```bash
python3 experiments/timeshare/run.py --gpu 4 --agents 1,2,4,8 --iters 12 --cpu-mean 15 --gpu-mean 5 \
    --gpu-mode kernel --out /tmp/ts
python3 experiments/timeshare/analyze.py /tmp/ts      # metrics.md, timeline-n*.png, summary.png
```

## E2: real agents

```bash
python3 experiments/timeshare/harbor_demo.py --gpu 2 --out /tmp/demo \
    --claude-tasks cuda-topk-indices,cuda-radix-partition,cuda-linear-recurrence,cuda-warp-scan-segmented \
    --codex-tasks cuda-fp8-cast-pack,cuda-relu2-aggregation,cuda-blockwise-softmax,cuda-histogram-atomics
python3 experiments/timeshare/analyze_harbor.py /tmp/demo   # summary.md, demo-timeline.png
```

Uses the host's Claude Code and Codex logins (docs/CONTAINER_LOGINS.md) and turns off the tasks' egress
firewall (`no-firewall.yaml`, testing only).

## Results

See [RESULTS.md](RESULTS.md).
