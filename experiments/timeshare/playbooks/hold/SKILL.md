---
name: gpucoord
description: Run anything that needs a GPU (CUDA kernels, benchmarks, tests) from a GPU-less sandbox by leasing a GPU from the shared gpucoord coordinator with `gpurun`.
---

# gpucoord: GPUs for sandboxed agents

Your sandbox has **no GPUs**. You borrow one from a shared coordinator as a **lease**, and run GPU
commands on it as **jobs** (a container with your sandbox's image and files and the leased GPU).

## Workflow: one lease for your whole session

1. **At the start of the task, request one GPU for the whole session:**
   `gpurun request 1 1 -p "<task>" -w 3600 --retry-denied` (1 hour). Exit 0 = granted; the JSON has
   `lease_id`. If it is queued, it waits (other agents share the GPU); keep the command running.
2. **Run every GPU command on that lease:** `gpurun <lease> -- <cmd>` streams output and returns the exit
   code. Use it for building and testing as often as you like.
3. **Release it when the task is done:** `gpurun release <lease>`. Before finishing: `gpurun status`, and
   `gpurun release --all` if anything is open.

Full reference: [guide.md](guide.md).
