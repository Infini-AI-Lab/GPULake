---
name: gpucoord
description: Run anything that needs a GPU (CUDA kernels, PyTorch/Triton code, model training or inference, SGLang/vLLM servers, GPU benchmarks or tests) from a GPU-less sandbox by leasing GPUs from the shared gpucoord coordinator with `gpurun` or the gpu_* MCP tools. Use whenever a task needs a GPU, nvidia-smi, or CUDA, and whenever you hold or queue GPU leases.
---

# gpucoord: GPUs for sandboxed agents

Your sandbox has **no GPUs**. You borrow them from a shared coordinator as **leases** (N GPUs × T
hours), and run GPU commands as **jobs**. A job runs in a container with your sandbox's image, your
mounted workspace at the same path, your `localhost`, and only the leased GPUs.

Full reference, recipes and troubleshooting: [guide.md](guide.md). Read it for anything not covered here.

## Workflow

1. **Do the CPU work first:** edit, install, compile and prepare data. Leases are charged while held.
2. **Request:** `gpurun request <gpus> <hours> -p "<purpose>" -w 300`
   - Exit **0** granted, **3** still queued, **4** denied. The JSON has `lease_id`, `reason`, `retry_at`.
   - Queued: `gpurun wait <lease> -t 300`, or run that in the background and keep working.
   - Denied: read `reason`, fix the request, or retry at `retry_at`.
3. **Run:** `gpurun <lease> -- <cmd>` streams output and returns the exit code.
   - Anything longer than ~1 minute: `gpurun --detach <lease> -- <cmd>`, then
     `gpurun logs --tail 50 <job>` to poll and `gpurun stop <job>` to stop. Your shell tool's timeout
     must not kill a foreground `gpurun`, because that also stops the job.
   - A server started in a job is reachable at `localhost:<port>` from your sandbox.
4. **Release** as soon as you're done, even after failures: `gpurun release <lease>`.
   - Before finishing the task: `gpurun status`, then `gpurun release --all` if anything is open.
5. **One-shot shortcut:** `gpurun batch -g 1 -t 0.25 -p "<purpose>" -- <cmd>` requests, waits, runs and
   always releases.

MCP equivalents: `gpu_request` → `gpu_wait` → `gpu_run` (`gpu_logs` / `gpu_stop`) → `gpu_release`;
`gpu_status` shows everything.

## Rules that prevent most mistakes

- **Sizing:** request the fewest GPUs and a realistic `hours` with about 30% margin. It is a hard limit;
  jobs are killed after it plus a short grace.
- **Files:** plain jobs only see the **mounted workspace**. If you changed things outside it (patched an
  installed library, `pip install` into the system Python), run the job with `gpurun --snapshot …`
  (`gpu_run(snapshot=true)`): it starts from a copy of your sandbox's filesystem. Otherwise use a venv
  under the workspace or `PYTHONPATH`. Keep `TRITON_CACHE_DIR` and model weights on the workspace too.
- **Environment:** `gpurun` forwards your shell environment. Inside the job, GPUs are `cuda:0..N-1`.
- **Messages:** read `warnings` and `notices` (stderr lines `gpurun: warning:` / `gpurun: notice:`).
  A notice that a queued lease was granted means it is yours now; use it or release it.
- **Expiry:** near expiry, save work, then `gpurun extend <lease> <hours>` (refused if others are
  waiting) or release. For long runs add `--notify-signal USR1 --notify-before 10m` and handle SIGUSR1 in
  your program to checkpoint.
- **Ownership:** never use another sandbox's token or another agent's lease or job ids.
