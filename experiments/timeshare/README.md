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
GPU step. Three policies:

| policy | how the agent uses the coordinator |
|---|---|
| `hold` | request one lease for the whole session up front, run every GPU step on it, release at the end ("request all the time at once") |
| `batch` | one short lease per GPU step (`gpurun batch`); the agent blocks while queued and running |
| `submit` | `gpurun submit` per GPU step, pipelined: while step i is queued or running the agent prepares candidate i+1, then waits for result i and finishes candidate i+1 |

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
