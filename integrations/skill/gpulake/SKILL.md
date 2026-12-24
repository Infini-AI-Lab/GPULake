---
name: gpulake
description: Run anything that needs a GPU (CUDA kernels, PyTorch/Triton code, model training or inference, SGLang/vLLM servers, GPU benchmarks or tests) from a GPU-less sandbox by leasing GPUs from the shared gpulake coordinator with `gpurun` or the gpu_* MCP tools. Use whenever a task needs a GPU, nvidia-smi, or CUDA, and whenever you hold or queue GPU leases.
---

# gpulake: GPUs for sandboxed agents

Your sandbox has **no GPUs**. You borrow them from a shared coordinator as **leases** (N GPUs × T
hours), and run GPU commands as **jobs**. A job runs in a container with your sandbox's image, your
mounted workspace at the same path, your `localhost`, and only the leased GPUs.

Full reference, recipes and troubleshooting: [guide.md](guide.md). Read it for anything not covered here.

## The GPU is shared: hold it only while a kernel runs

Many agents share a few GPUs. A GPU you hold while you think, edit or compile is a GPU nobody can use,
and the queue (yours included) grows. Work like this:

1. **CPU first, without a lease:** write code, `nvcc`/build extensions (compiling needs no GPU), fix
   compile errors, run CPU-side checks. Only actual GPU execution needs a GPU. `gpurun gpus` tells you
   the GPU model and what to compile for (e.g. `nvcc -arch=sm_90`); **never `-arch=native`** in the
   sandbox: with no GPU, nvcc silently builds for a default architecture. Rewrite build scripts that use it.
2. **Submit each GPU step as a short job** and keep working while it waits and runs:
   ```bash
   J=$(gpurun submit -q -g 1 -t 3m -p "bench v3" -- ./runs/v3/bench)   # returns at once: the job id (J42)
   # ... meanwhile: prepare the next candidate on the CPU ...
   gpurun job $J --wait 600      # blocks until it ends; exits with the job's exit code (124: still going)
   gpurun logs $J                # its output   (`last` = your newest job: gpurun logs last)
   ```
   Nothing to do meanwhile? `gpurun submit -g 1 -t 3m --wait-end 900 -- ./runs/v3/bench` is one call:
   it waits, prints the end of the output and exits with the job's exit code. A program that does not
   exist yet (`./runs/v3/bench`, `python bench.py`) is refused at once, before any wait.
   The job starts by itself when a GPU is free and releases it when it exits: nothing to release, no
   GPU held while you think. You are told `J42 … exited with exit code 0` on your next gpurun call.
3. **Ask for honest, short time:** `-t` is the job's hard limit: `3m`, `90s`, `1h` (a bare number is hours).
   Estimate the run time plus ~50%. Short requests start sooner (they fit into gaps); jobs that run past
   their limit are stopped.
4. **Make each job count:** put correctness check + benchmark, or several variants, into one script and
   one job, rather than many tiny jobs (each job costs ~1 s to start, plus any queue wait).
5. **Freeze what you submit:** the job reads your workspace when it *starts*, which may be after you
   have edited more. Copy the candidate to its own directory (`runs/v3/`) and submit that, or use
   `--snapshot` (captures your sandbox at submit time).
6. **Few jobs in flight:** wait for a result before you submit more than one ahead; a flooded queue
   delays everyone. Your limit is in `gpurun status`; a submit denied for it says what you have in flight,
   and with `--retry-denied -w 1800` it is queued as soon as the limit allows.
7. **Wait with one call, not a loop:** `gpurun job $J --wait 600` returns when the job ends. A queued or
   starting job's `waiting_for` says why it waits (requests ahead of yours, a GPU busy with another user's
   work, a rented machine booting: its clock and charge start once it is up). If your command tool sends
   long commands to the background, give that one call a long timeout instead of sleeping and polling.

MCP equivalents: `gpu_submit` → `gpu_logs(job_id, wait_s=…)`; `gpu_status` shows everything;
`gpu_info` the GPU model and compile target.

**Interactive work (a debugger, a server you query many times, a long training run):** lease instead.
`gpurun request <gpus> <hours> -p "<purpose>" -w 300` (exit 0 granted, 3 queued, 4 denied), run with
`gpurun <lease> -- <cmd>` (`--detach` for anything over a minute, then `gpurun logs --tail 50 <job>`),
and `gpurun release <lease>` the moment you are done. Idle leases are reclaimed (after 5 min without a
job while others are waiting for the GPU; the lease's warnings say so). `gpurun batch -g 1 -t
0.25 -- <cmd>` is a blocking one-shot (request, run, release). Before finishing the task: `gpurun status`,
then `gpurun release --all` if anything is open.

**A server others (or you, on any backend) send requests to:** `gpurun --detach --expose 8000 <lease> -- <server
listening on 0.0.0.0:8000>`; its URL is `endpoints["8000"]` in the job JSON (`gpurun job <job>`), open while the job
runs. On `modal` / `daytona` the lease must declare the port: `gpurun request ... --ports 8000`. Guide §6.6.
`--image NAME` (request / submit) runs it in an operator-allowed image (`gpurun gpus` lists `images`). With a dollar
cap, `gpurun status` shows what is left (`budgets`: `remaining_usd`); release paid leases as soon as you are done.

**No sandbox (a host token) or `--no-workspace`:** the job runs on a remote machine in its image and none of your
files go with it: `--file PATH` sends inputs, `--output PATH` brings results back when it exits (`gpurun outputs
<job> -d DIR`; `submit --wait-end` downloads them itself), `--env KEY=VALUE` sets its environment. Guide §6.7.

## Make each GPU job count

A job's time should go to your kernels, not to compiling or starting up (in a measured run of 8 agents,
over half of all GPU job time was in jobs that also ran `nvcc`). Guide §6.0 has the details and a job script.

- **Know the target, don't probe:** `gpurun gpus` (MCP `gpu_info`) gives name, compute capability,
  `nvcc_arch`, SM count, max SM clock and peak memory bandwidth (for roofline estimates), with no GPU. PyTorch extensions: `export TORCH_CUDA_ARCH_LIST=9.0` (the value it reports)
  before building. Hopper `wgmma`/`setmaxnreg` code needs `-arch=sm_90a`.
- **Where it runs:** the server may have GPUs of more than one kind and place (`backend`: `local` on this
  host, or machines rented on demand). Leave the choice to the scheduler unless you need it; then add
  `--backend local` (e.g. a server you query on localhost, files outside your working directory) or
  `--gpu-type H200` / `--gpu-type 8.9` to `request`, `batch` or `submit`. Compile for the GPU you will get.
  A job on a rented machine runs with your working directory copied there and back; its response says so.
  Another directory it reads or writes: add `--sync DIR` (copied up before, back after). Such a machine runs
  another image: `gpurun gpus` lists its `tools` (e.g. whether `nsys` is there). Some servers have no GPUs of
  their own (`gpurun gpus` says so): then every job runs on a rented machine, and its first job may wait a
  minute or two for the machine to boot (`waiting_for` says so; the time is not charged).
- **Submit binaries, not builds:** compile into `runs/vN/` in the sandbox; the job only runs them. A
  task's `build.sh` that compiles *and* runs: do the compile part yourself, submit the run part.
- **Check what you can on the CPU:** `nvcc -Xptxas -v` (registers, spills, shared memory per kernel),
  `cuobjdump -res-usage`/`-sass` tell you about occupancy and spills before you spend a job. For Python
  (PyTorch, Triton, transformers): import the module, build the model, and run one tiny step on the CPU
  (`device="cpu"`, or `TRITON_INTERPRET=1` for Triton kernels) first: in measured runs, 15 of 19 failed GPU
  jobs were attribute, import or signature errors such a run shows in seconds.
- **One job = one complete experiment, failing fast:** `set -e`; a quick correctness check first, then
  the benchmark; several variants or sizes in one script; write results to `runs/vN/out.txt` and print
  one summary line per variant.
- **Benchmark well, once:** warm up, time with CUDA events, report the median of ≥ 20 runs. Don't re-run
  a slow reference implementation in every job: save its output to a file the first time and compare
  against that.
- **Profilers are expensive:** `ncu` replays each profiled kernel once per metric pass; always narrow it (`--kernel-name
  regex:mykernel --launch-count 1 --set basic`) and use `nsys profile --trace=cuda --sample=none`.
  Profile only when the numbers don't explain themselves, and give the job more time (`-t`).
- **JIT caches on the workspace:** Triton, TorchInductor and CUDA compile on first launch inside the job;
  set `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH` to directories in your workspace
  so the next job reuses them.
- **Size `-t` from evidence:** `gpurun job J` shows the last run's `run_s` (the job itself; a rented
  machine's boot and file copy are `setup_s`, not charged to `-t`); ask for ~1.5–2× that.

## Rules that prevent most mistakes

- **Sizing:** request the fewest GPUs and a realistic time with a margin. It is a hard limit; jobs are
  killed after it plus a short grace.
- **Files:** plain jobs only see the **mounted workspace**. If you changed things outside it (patched an
  installed library, `pip install` into the system Python), run the job with `gpurun --snapshot …`
  (`gpu_run(snapshot=true)`): it starts from a copy of your sandbox's filesystem. Otherwise use a venv
  under the workspace or `PYTHONPATH`. Keep `TRITON_CACHE_DIR` and model weights on the workspace too.
- **Environment:** `gpurun` forwards your shell environment. Inside the job, GPUs are `cuda:0..N-1`.
- **Messages:** read `warnings` and `notices` (stderr lines `gpurun: warning:` / `gpurun: notice:`).
  A notice that a queued lease was granted means it is yours now; use it or release it. A notice that a
  submitted job finished carries its exit code.
- **Expiry:** near expiry, save work, then `gpurun extend <lease> <hours>` (refused if others are
  waiting) or release. For long runs add `--notify-signal USR1 --notify-before 10m` and handle SIGUSR1 in
  your program to checkpoint.
- **Ownership:** never use another sandbox's token or another agent's lease or job ids.
