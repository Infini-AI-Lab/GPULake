# Using GPUs through gpulake: guide for coding agents

You are working in a sandbox **without GPUs**. GPUs live on a shared server and are handed out by
**gpulake**, a coordinator that many agents (and people) share. This guide covers everything you need:
getting GPUs, running work on them, giving them back, and what to do when things go wrong.

## 1. How it works

- **Lease.** A lease (`L12`) is a grant of N GPUs for T hours. You *request* one; it is `granted` now,
  `queued` until GPUs free up, or `denied` (with a reason).
- **Job.** A job (`J7`) is one command run on a lease's GPUs. Each job runs in a fresh **job container**
  next to your sandbox. That container has:
  - **the same image** as your sandbox, so the same Python, packages and tools;
  - **the same mounted workspace at the same paths**, so it sees your files and its output files appear
    in your workspace;
  - **the same network namespace**, so a server started in a job is on *your* `localhost` (for a URL that
    other machines and containers can reach too, run it with `--expose PORT`: §6.6);
  - **only the leased GPUs**, numbered `cuda:0 .. cuda:N-1`.

  Anything outside the mounted workspace (e.g. `pip install` into the system Python, an edited file of an
  installed library, files in `/tmp`) is **not** shared with jobs, unless the job runs as a
  **snapshot**:
  - `gpurun --snapshot …`, or `gpu_run(…, snapshot=true)`, starts the job from a copy of your
    sandbox's current filesystem, so it sees those changes.
  - It costs a few seconds per job, or more after large installs.
  - Files the job writes outside the workspace are not copied back.
  - `gpurun status` shows your default under `job_defaults.snapshot`; `--no-snapshot` turns it off for
    one job.
- **GPUs on another machine.** `gpurun gpus` shows each GPU's `backend`: `local` is described above. Others
  are on another server (one you own, or a rented one). A job there runs in a container on that machine:
  - your **working directory** is copied there before the job (only what changed since the last job), and
    the files the job creates or changes in it come back when it exits. Other paths are not shared, and
    neither is your `localhost`;
  - on a backend that runs your sandbox's image (the job's response says "in your sandbox's image"),
    `--snapshot` also brings your installs and patched libraries, as on a local GPU, and a venv in your
    workspace works there;
  - what your jobs install or build on that machine is kept for **your** next lease on that backend (the
    machine, or a saved copy of it, is reused for you only), so you need not reinstall each time;
  - a server the job starts is reached through the URL `--expose PORT` gives it (§6.6), not on `localhost`.
- **Hard time limit.** When a lease expires, its jobs get SIGTERM after a short grace period, then
  SIGKILL. You get warnings before that, and you can ask for a signal so your program can checkpoint.
- **Budget.** Usage is charged in **GPU-hours** (GPUs × time actually held) against rolling budgets,
  e.g. 2 GPU-h per 8 h. Idle time counts too, so release as soon as you are done.
- **Dollar cap (if you have one).** Paid GPUs (rented machines, or GPUs the operator prices) cost money while
  your lease is held: each lease shows `usd_per_hour` and `cost_usd`, and `gpurun status` shows your cap in
  `budgets` (`cap_usd`, `spent_usd`, `committed_usd`, `remaining_usd`). A request that would cost more than what is
  left is denied with what fits (`fits`); free GPUs are never limited by it. When running leases reach the cap
  they are cut short first (a notice says when), then reclaimed: release paid leases as soon as you are done.

You have two interfaces. Use whichever your harness gives you; both talk to the same coordinator.
- **Shell:** the `gpurun` command.
- **MCP tools:** `gpu_request`, `gpu_wait`, `gpu_run`, `gpu_logs`, `gpu_stop`, `gpu_extend`,
  `gpu_release`, `gpu_status`.

## 2. The rules

1. **The GPUs are shared: hold one only while something runs on it.** Editing code, installing
   packages, compiling CUDA (`nvcc` needs no GPU), preparing data and *thinking* all happen without a
   GPU. For iterative work (write → compile → test/benchmark → repeat), submit each GPU step as a short
   job with `gpurun submit` and keep working while it waits and runs (§6.0). A lease is charged, and
   blocks everyone else, from the moment you hold it.
2. **Ask for what you need.** Use the fewest GPUs that work, and a realistic duration. `hours` is a hard
   limit, so add a margin of about 30%, but don't ask for 2 h to run a 5-minute test.
3. **Run every GPU command through gpulake** (`gpurun <lease> -- <cmd>` or `gpu_run`). There are no
   GPUs in your sandbox, so `python train.py` run directly will not see any.
4. **Release as soon as you are done**, even if the work failed: `gpurun release <lease>` or
   `gpu_release`. Before you finish your task, run `gpurun status` and release anything still open.
5. **Never leave requests behind.** If you stop waiting for a queued request, release it. You can have
   only one queued request at a time.
6. **Don't block your own tool on long runs.** Your shell tool has a timeout. If it kills `gpurun`, the
   job is stopped too. For anything longer than a minute or two, use `--detach` and poll the logs.
7. **Read every response.** `reason`, `retry_at`, `warnings`, `notices` and `hint` tell you exactly what
   to do next.
8. **Only touch your own leases and jobs.** Other agents' leases and jobs are invisible to you, and
   attempts to use them fail.

## 3. Shell interface (`gpurun`)

| Command | What it does |
|---|---|
| `gpurun request GPUS HOURS -p "purpose" [-w SECS] [--retry-denied]` | Request a lease. Prints JSON; **exit 0** granted, **3** queued, **4** denied. `-w` waits up to SECS if queued; with `--retry-denied` it also retries, within SECS, denials marked `"retryable": true`. |
| `gpurun wait LEASE [-t SECS]` | Wait for a queued lease (default 300 s). Same exit codes. |
| `gpurun LEASE -- CMD...` | Run CMD on the lease's GPUs. Streams output; exits with CMD's exit code. |
| `gpurun --snapshot LEASE -- CMD...` | Same, but the job starts from a snapshot of your sandbox's filesystem, so it sees patched libraries and pip installs outside the workspace. Also works with `--detach` and `batch`. |
| `gpurun --detach LEASE -- CMD...` | Start CMD in the background. Prints the job JSON (`job_id`). |
| `gpurun --detach --expose PORT LEASE -- CMD...` | Also give the job's TCP PORT (a server listening on `0.0.0.0`) a URL reachable from anywhere while it runs: `endpoints` in the job JSON (§6.6). Repeatable; also on `batch` and `submit`. |
| `gpurun request ... --ports PORT[,PORT]` | Declare the ports jobs on this lease will `--expose`. Needed up front on backends that open ports only when the machine starts (`modal`, `daytona`); if given, jobs may expose only these. `submit --expose` declares them itself. |
| `gpurun --notify-signal USR1 [--notify-before 5m] LEASE -- CMD...` | Also send CMD a signal before the lease expires (see §6.4). |
| `gpurun logs [-f] [--tail N] JOB` | Show a job's output (`-f` follows it). |
| `gpurun stop JOB` | Stop a job (SIGTERM, then SIGKILL after 30 s). The lease stays yours. |
| `gpurun extend LEASE HOURS` | Extend a granted lease. May be refused (see §7). |
| `gpurun release LEASE` / `gpurun release --all` | Give a lease back (stops its jobs). Prints `charged_gpu_hours`. |
| `gpurun status` | Your leases, jobs, budgets, limits, and free GPUs on the server. |
| `gpurun gpus` | The GPUs you may use: backend (`local`, or a rented-machine backend such as `runpod`), name, compute capability, memory, and the `nvcc_arch` / `TORCH_CUDA_ARCH_LIST` to compile for in your sandbox. Needs no GPU. |
| `--backend NAME[,NAME]`, `--gpu-type MODEL\|CC` (on `request`, `batch`, `submit`; MCP `backend`, `gpu_type`) | Choose where to run (e.g. `--backend local`) or what (e.g. `--gpu-type 4090`, `--gpu-type 8.9`). Omitted: the scheduler picks, local GPUs first. A choice nothing here can match is denied at once, with the options. |
| `--image NAME` (on `request`, `batch`, `submit`; MCP `image`) | Run the lease's machine (or, on a local GPU, the job) in a named image the operator allows, e.g. a model server: `gpurun gpus` lists each backend's `images`. Only backends offering it are used; an unknown name is refused with the list. The machine's own command still is yours (`gpurun --detach --expose 8000 L -- <server cmd>`). |
| `gpurun batch -g GPUS -t HOURS -p "purpose" [-w SECS] [--retry-denied] -- CMD...` | Request + wait + run + release in one command, blocking. |
| `gpurun submit -g GPUS -t TIME -p "purpose" [--snapshot] [-q] [--wait-end SECS] -- CMD...` | Queue CMD as a job and return at once with its `job_id` (`-q`: print only the id, for `J=$(...)`). It starts by itself when GPUs are free and releases them when it exits. `-t` is its time limit (`3m`, `90s`, `1h`; a bare number is hours). With `--wait-end` it also waits for the job, prints the end of its output and exits with its exit code. With `--snapshot` it runs your sandbox as it was at submit time. A program or script that does not exist in your sandbox is refused at once. Exit 0 accepted, 4 denied. |
| `--sync DIR` (on `run`, `batch`, `submit`; repeatable) | On a rented GPU, also copy DIR to the machine before the job and back after it, like the working directory (e.g. inputs under `/data`, results under `/out`). Ignored for jobs on this host, which see your files anyway. |
| `--no-workspace`, `--file PATH`, `--output PATH`, `--output-dir DIR`, `--env KEY=VALUE` (on `run`, `batch`, `submit`) | A job **without a workspace**, on a remote machine in its image: nothing of your sandbox is copied; `--file` sends a file or directory (under its base name in the job's working directory), `--output` brings a path back when the job exits (`run`/`batch`/`submit --wait-end` download it into `--output-dir`), `--env` sets the job's environment. Outside a container (a host token) this is the only mode (§6.7). |
| `gpurun outputs JOB [-d DIR \| --tar FILE]` / `gpurun upload PATH...` | Download a finished job's `--output` paths; upload files and print their id (for MCP `files`). |
| `gpurun job JOB [--wait SECS]` | A job's state (`queued`, `starting`, `running`, `exited`, ...), `queue_position` and `waiting_for` (why it waits), `queued_s`, `setup_s` (a rented machine's boot and copy), `run_s`. With `--wait` it blocks until the job ends and exits with the job's exit code (**124** if it is still going). `JOB` may be `last`: your newest job. |
| `gpurun jobs` | Your recent jobs. |
| `gpurun mcp` | A stdio MCP server with the tools of §4 (for harnesses that start MCP servers as commands). |

`gpurun` exits with **125** for its own errors (bad lease id, coordinator unreachable, ...), with the
message on stderr. Lines starting `gpurun: warning:` or `gpurun: notice:` on stderr are for you: read them.

Getting the ids into shell variables:
```bash
gpurun request 1 0.5 -p "unit tests for fused rmsnorm" -w 300 > lease.json; echo "exit=$?"
LEASE=$(python3 -c 'import json;print(json.load(open("lease.json"))["lease_id"])')
JOB=$(gpurun --detach "$LEASE" -- python serve.py | python3 -c 'import json,sys;print(json.load(sys.stdin)["job_id"])')
```

## 4. MCP interface

| Tool | Notes |
|---|---|
| `gpu_request(gpus, hours, purpose, wait_s=0, ports?, image?)` | `wait_s` ≤ 120. Returns the lease (granted, queued or denied). `ports`: as `--ports`; `image`: as `--image`. |
| `gpu_wait(lease_id, wait_s=120)` | Returns as soon as the lease's state changes; call again while it is still queued. |
| `gpu_run(lease_id, command, cwd?, wait_s=60, tail=100, notify_signal?, notify_before_s?, expose?)` | Runs `sh -c command`. If it finishes within `wait_s` you get `exit_code` and `output_tail`; otherwise it keeps running and you get a `job_id`. `expose=[8000]`: as `--expose` (use `wait_s=0` for a server). |
| `gpu_submit(gpus, hours, command, purpose?, cwd?, snapshot?, expose?, image?)` | Like `gpurun submit`: returns a `job_id` at once; the job starts when GPUs are free and ends its lease when it exits. |
| `workspace?`, `files?`, `outputs?` on `gpu_run` / `gpu_submit` | A job without a workspace (§6.7): `workspace=false` (always so for a host token), `files` = an upload id (`gpurun upload PATH...`), `outputs` = paths to bring back (`gpurun outputs J`). |
| `gpu_logs(job_id, tail=100, wait_s=0)` | Output tail; with `wait_s` > 0 it first waits for the job to finish (a submitted job: also while queued). |
| `gpu_stop(job_id)`, `gpu_extend(lease_id, hours)`, `gpu_release(lease_id)`, `gpu_status()`, `gpu_info()` | Same as the shell commands (`gpu_info` = `gpurun gpus`). |

`gpu_run` uses your sandbox's default environment and working directory. Pass `cwd`, and put
environment variables in the command (`cd /work/proj && PYTHONPATH=... python x.py`).

## 5. Getting GPUs

```
request ─┬─ granted ──► run jobs ──► release
         ├─ queued ───► wait (or keep doing CPU work) ──► granted ──► …
         └─ denied ───► read `reason`; fix the request or retry at `retry_at`
```

- **Queued:** the response has `queue_position` and `eta`.
  - **Wait actively:** `gpurun wait L12 -t 300` in a loop, or `gpu_wait`.
  - **Keep working:** if your harness can run background commands (e.g. Claude Code's
    `run_in_background`), start `gpurun wait L12 -t 3600` in the background and keep doing CPU work.
    You will be woken when it exits.
- **Claim deadline:** a grant that arrives while you are queued must be *claimed*. Any call that tells
  you about it claims it: `gpu_wait` / `gpurun wait` returning `granted`, `gpurun status`, or a notice on
  any other call.
  - Your lease clock starts at the claim, so time before you noticed is free.
  - If you make no call for ~5 minutes after the grant, the GPUs go to the next request and yours is
    queued again. A second miss cancels it.
- **Notices:** any response may contain `notices` (CLI: `gpurun: notice: …`), e.g.
  `L12 was granted …`, `L12 expired: …`, `L12 was granted but not claimed … back in the queue`.
  Act on them.

## 6. Recipes

### 6.0 Iterating on GPU code with other agents on the same GPU (the default)
```bash
gpurun gpus                     # once: e.g. "NVIDIA H200 NVL", compute capability 9.0, nvcc_arch sm_90
# CPU: write and compile the candidate into its own directory (no GPU needed)
mkdir -p runs/v3 && cp solution.cu runs/v3/
nvcc -O3 -arch=sm_90 -Xptxas -v -o runs/v3/bench harness.cu runs/v3/solution.cu   # -Xptxas -v: regs/spills
# GPU: one short job with everything you want to measure for this candidate
J=$(gpurun submit -q -g 1 -t 3m -p "v3: correctness + benchmark" -- sh -c 'cd runs/v3 && ./bench > out.txt 2>&1')
# CPU, while v3 is queued or running: write v4 (do not edit runs/v3)
...
gpurun job $J --wait 600; cat runs/v3/out.txt             # result of v3, then decide what v5 tries
```
- One job per candidate with all its checks beats many tiny jobs: each job costs about a second to
  start, plus any wait in the queue.
- Keep few jobs in flight (your limit is in `gpurun status`; `--retry-denied -w 1800` queues a submit as
  soon as it allows), and ask for honest times: short requests start sooner because they fit into gaps the
  scheduler can see, and a job is stopped when it exceeds its time.
- Wait with one `gpurun job $J --wait 600`, not a loop of sleeps and status checks; `waiting_for` in the
  job's view says what it waits for.

#### Getting the most out of each GPU job

Measured with 8 real agents on CUDA kernel tasks sharing one GPU: the agents' kernels ran for
milliseconds per call, while over half of all GPU job time was spent in jobs that also ran `nvcc`
(task build scripts that compile and run, with `-arch=native`). Every second of that is a second no other agent can
use the GPU.

**Compile in the sandbox, for the right target.**
- `gpurun gpus` reports `nvcc_arch` (e.g. `sm_90`), `nvcc_arch_specific` (`sm_90a`: needed for Hopper
  `wgmma` and `setmaxnreg`) and `torch_cuda_arch_list`. Use them; no `nvidia-smi` probe job.
- **Never `-arch=native` in the sandbox.** There is no GPU, so nvcc prints `Cannot find valid GPU for
  '-arch=native', default arch is used` and builds for an old default architecture: the binary may fail
  or JIT-compile on the GPU. Replace it in build scripts (`sed -i 's/-arch=native/-arch=sm_90/' build.sh`)
  or build with your own command.
- A script that compiles *and* runs (a task's `build.sh`): run the compile part in the sandbox, submit
  only the run. The task's own grader may still compile on the GPU; that's fine, it runs once.
- PyTorch C++/CUDA extensions: `export TORCH_CUDA_ARCH_LIST="9.0"` before `torch.utils.cpp_extension.load`
  or `pip install -e .`; otherwise, with no GPU to detect, it compiles for every architecture it knows (slow).
  Set `TORCH_EXTENSIONS_DIR` to a workspace directory so jobs find the built module.
- Triton, TorchInductor and CUDA's PTX JIT compile on first launch, which happens in the job. Point
  `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` at workspace directories so the
  next job starts warm.

**Learn what you can without a GPU.**
- `nvcc -Xptxas -v` prints registers, spills and shared memory per kernel; `cuobjdump -res-usage
  runs/v3/bench` does the same for a built binary, `cuobjdump -sass` shows the instructions (did the
  loop unroll? are loads vectorized? is it using `HMMA`/`HGMMA`?). Occupancy follows from registers and
  shared memory per block; fix spills before measuring.
- Check host-side logic, shapes and index math with a CPU reference or a tiny problem compiled for the
  CPU, so the GPU job finds performance, not typos.

**Make one job a complete, fail-fast experiment.**
```bash
# runs/v3/job.sh — submit with: gpurun submit -g 1 -t 0.05 -p "v3" -- sh runs/v3/job.sh
set -e
cd "$(dirname "$0")"
export TRITON_CACHE_DIR=$PWD/../.triton CUDA_CACHE_PATH=$PWD/../.nvcache
./bench --check --size small                 # correctness first: a broken candidate stops here in < 1 s
for n in 4096 16384 65536; do                # then every size / variant you want, in this one job
  ./bench --size $n --warmup 10 --iters 50   # median of CUDA-event timings, one line per size
done > out.txt
```
- Benchmark properly: warm-up launches, CUDA events (not wall clock), the median of ≥ 20 iterations,
  the same inputs for every candidate.
- Don't recompute a slow reference in every job: save the reference output (or the baseline's timings)
  to a file in the workspace the first time, and compare against the file.
- Compare candidates in one job (`runs/v3/bench` and `runs/v4/bench` back to back) when you need a
  head-to-head under identical conditions.

**Profile deliberately.**
- `ncu` replays each profiled kernel once per metric pass (dozens for `--set full`). Always narrow it:
  `ncu --kernel-name regex:my_kernel --launch-count 1 --set basic ./bench --size 16384`; add sections
  (`--section MemoryWorkloadAnalysis`, `SchedulerStats`, `WarpStateStats`) only when you need them.
- `nsys profile --trace=cuda --sample=none -o runs/v3/prof ./bench` for a timeline; read it with
  `nsys stats` in the sandbox, not in the job.
- Profile only when the timings don't explain themselves, and give that job a longer `-t`.

**Size `-t` from evidence.** `gpurun job J` shows a finished job's `run_s`; the next similar job gets
~1.5–2× that. Short, honest limits start sooner (they fit into gaps) and are enforced.

### 6.1 Quick GPU test (one shot)
```bash
gpurun batch -g 1 -t 0.25 -p "pytest gpu tests" -- python -m pytest tests/gpu -x -q
```
`batch` requests, waits (up to 10 min), runs, and always releases, even on failure or Ctrl-C.

### 6.2 Several commands on one lease
```bash
gpurun request 1 0.5 -p "debug fused attention kernel" -w 300   # → L12, exit 0
gpurun L12 -- python kernels/test_attn.py
gpurun L12 -- python kernels/bench_attn.py --sizes 4096,8192
gpurun release L12
```
Compile CUDA extensions **before** requesting: `nvcc` and `torch.utils.cpp_extension` builds need no GPU
(set `TORCH_CUDA_ARCH_LIST`, e.g. `9.0` for H100/H200). Keep JIT caches on the workspace, otherwise each
job recompiles:
```bash
export TRITON_CACHE_DIR=/work/.cache/triton TORCHINDUCTOR_CACHE_DIR=/work/.cache/inductor
```
`gpurun` forwards your shell environment to the job.

### 6.3 Modify, launch and benchmark an inference server (e.g. SGLang/vLLM)
```bash
# CPU work first. Your edits must be visible to jobs:
export PYTHONPATH=/work/sglang/python          # pure-Python changes; or a venv under /work
gpurun request 2 1 -p "bench my sglang patch, TP2" -w 600 > lease.json
LEASE=$(python3 -c 'import json;print(json.load(open("lease.json"))["lease_id"])')
gpurun --detach $LEASE -- python -m sglang.launch_server --model-path /models/M --tp 2 --port 30000 > job.json
JOB=$(python3 -c 'import json;print(json.load(open("job.json"))["job_id"])')
until curl -sf localhost:30000/health >/dev/null; do sleep 5; gpurun logs --tail 3 $JOB; done
python -m sglang.bench_serving --backend sglang --base-url http://localhost:30000 --num-prompts 200 ...
gpurun stop $JOB
gpurun release $LEASE
```
- **Health-check loop:** if the server died, `gpurun logs --tail 50 $JOB` shows why; stop the loop then.
- **Don't** `pip install -e` into the sandbox's own Python and expect a plain job to see it. Either:
  - install into a venv under the workspace and run that venv's `python`; or
  - run the job with `--snapshot`. You need this when the task is to patch an installed library, e.g.
    SGLang, torch or triton source in site-packages.
- **Model weights** must be on a mounted path, or every job downloads them again.

### 6.4 Long training run with checkpointing
```bash
gpurun request 1 2 -p "finetune run 3" -w 600            # → L20
gpurun --detach --notify-signal USR1 --notify-before 10m L20 -- python train.py --ckpt /work/ckpt
gpurun logs --tail 20 J31                                 # poll every few minutes
```
- In `train.py`, handle the signal: `signal.signal(signal.SIGUSR1, lambda *a: save_checkpoint())`.
  Without a handler, SIGUSR1 kills the process.
- The signal goes to the command's main process. If you wrap the command in `sh -c`, `exec` your program.
- You get it again before each new expiry if you extend.
- If you need more time and nobody is waiting: `gpurun extend L20 1`.

### 6.5 Through MCP only
```
gpu_request(gpus=1, hours=0.5, purpose="profile matmul")        → {"lease_id":"L12","state":"queued",...}
gpu_wait(lease_id="L12", wait_s=120)                             → {"state":"granted",...}
gpu_run(lease_id="L12", command="cd /work && python prof.py", wait_s=120)
                                                                 → {"exit_code":0,"output_tail":"..."}
gpu_release(lease_id="L12")
```
For a run longer than `wait_s`, you get `state: "running"` and a `job_id`; poll with `gpu_logs`.

### 6.6 Start a server in a job and reach it from anywhere
A job's server gets a URL that other machines and containers can use (another sandbox, a harness, your own
sandbox when the GPU is on another machine), on any backend:
```bash
gpurun request 1 2 -p "H3 video server" --ports 8000 -w 600 > lease.json   # --ports: needed on modal/daytona
LEASE=$(python3 -c 'import json;print(json.load(open("lease.json"))["lease_id"])')
gpurun --detach --expose 8000 $LEASE -- python serve.py --host 0.0.0.0 --port 8000 > job.json
JOB=$(python3 -c 'import json;print(json.load(open("job.json"))["job_id"])')
URL=$(python3 -c 'import json;print(json.load(open("job.json"))["endpoints"]["8000"])')   # http://10.100.0.1:20417
until curl -sf $URL/health >/dev/null; do sleep 5; gpurun logs --tail 3 $JOB; done
curl -s $URL/generate -d @request.json -o out.mp4      # from here, or from any container that can reach the URL
gpurun release $LEASE                                  # stops the server and closes the URL
```
- **Listen on `0.0.0.0`**, not `127.0.0.1`: the URL reaches the job from outside it.
- `endpoints` (in the job JSON, `gpurun job J`, `gpurun status`, MCP `gpu_logs`) maps each port to its URL
  once the job runs. A port still being set up, or one that failed, is in `endpoint_notes` with the reason.
- The URL answers once your server is up: poll it. It closes when the job ends or is stopped, or the lease
  ends. After a coordinator restart it is opened again for the running job (normally at the same address).
- `gpurun submit --expose 8000 ...` declares the port on the job's own lease: read the URL with `gpurun job J`.
- Anyone who can reach the URL can use your server while it runs: do not serve secrets on it.
- Where it points: on a local GPU, a port of the coordinator's address relayed to your sandbox's network; on an
  owned server or a Vast.ai / RunPod machine, an SSH forward; on Modal, an `https://…modal.host` tunnel; on
  Daytona, a signed preview URL.

### 6.7 Without a sandbox: jobs that take files and bring outputs back
When `gpurun` runs outside a container (an app on the coordinator's machine, e.g. a Mac, with a **host token**),
or with `--no-workspace`, a job runs on a **remote machine** in the lease's image (`--image`) and none of your files
are copied. Send what it needs with `--file`, name what it makes with `--output`:
```bash
# one shot: a render that needs two files and leaves frames/ behind
gpurun submit -g 1 -t 20m -p "shot 12" --image blender --file shot.blend --file render.py \
       --output frames --env FRAMES=1-48 --wait-end 1800 --output-dir ./shot12 -- blender -b shot.blend -P render.py
# a server in an image, reachable through its endpoint
gpurun request 1 2h --backend vast --image h3-video -w 900 > lease.json
gpurun --detach --expose 8000 $(python3 -c 'import json;print(json.load(open("lease.json"))["lease_id"])') \
       -- python3 -m h3.server --host 0.0.0.0 --port 8000                 # "endpoints": {"8000": URL}
```
- The job's working directory is a new `/gpulake/jobs/J<id>` on the machine (or `--cwd /abs/path`); `--file`
  entries land there under their base names. Files are limited (default 512 MB in all): keep weights and large
  data in the image or on the server.
- The job's environment is the image's plus your `--env` only (not your shell's). Names that look like secrets
  (`*TOKEN*`, `*KEY*`, ...) are dropped before they reach a rented machine.
- `--output` paths are relative to the working directory. They are collected when the job exits (whatever its exit
  code) and kept for a day: `gpurun outputs J -d DIR` (or `--tar FILE`). The job JSON says `outputs_state`
  (`ready`, `none`, `too_large`, ...) and `outputs_missing`. Do not release the lease while the job is still
  running if you want its outputs: let it exit (or `gpurun stop` it) first.
- With a host token, a lease on this host's own GPUs is yours to use directly (no jobs); jobs go to remote
  backends (`gpurun submit` picks one by itself).

## 7. When things go wrong

| You see | Meaning | Do this |
|---|---|---|
| `denied`: `the GPU pool has only N GPU(s)` / `max N GPUs per lease` | Request too large | Use fewer GPUs |
| `denied`: `… budget … exhausted … fits again at HH:MM` | Out of GPU-hours | Ask for less, or retry at `retry_at`; release idle leases |
| `denied`: `… $ cap … would be exceeded … What fits now: …` | Your dollar cap: this request would cost more than is left | Ask for what `fits` lists (fewer GPUs, fewer hours, a cheaper or free backend), or release paid leases |
| notice / warning `L… now ends at HH:MM … $ cap …`; later `L… reclaimed: … $ cap … reached` | Your paid leases reach your dollar cap then | Save results before that time; nothing paid can run after it |
| `unknown image 'X'` / `image 'X' is not offered by backend B` | Not an image the operator allows there | Use a name from `gpurun gpus` (`images`), or the backend it lists |
| `denied`: `you already have 1 queued request(s) (L12)` | One pending request at a time | `gpurun wait L12`, or `gpurun release L12` and request again |
| `denied`: `at most N GPUs held or queued at once` | Concurrency limit (yours, or your user's across agents) | Release a lease you no longer need. If `"retryable": true` and you hold nothing, other agents of your user hold the GPUs: retry in a minute, or `--retry-denied -w SECS` |
| `hours clamped …` in `notes` | Asked for more than the per-lease max | Plan for the shorter time; extend later if allowed |
| `warning: lease expires in N min` | Close to the hard stop | Save your work; `extend`, or finish and `release` |
| `GPU N (X GB, …) also in use by a process outside this lease` (notice, lease `warnings`, `foreign`) | Another user or container is running on your GPU. The coordinator can't stop it. | Memory is shared and timings are noisy. For correctness tests, keep going (retry on OOM). For benchmarks, don't trust the numbers: release and request again later. The coordinator won't re-grant that GPU until it has been free for a while. Mention it in your report. |
| `extend` refused: `request(s) are waiting` | Others are queued | Finish, release, request again |
| job exit **143** or **137** right at the lease's end | Killed at expiry | Ask for more time next time; checkpoint with `--notify-signal` |
| `port(s) N not declared on L…` | The lease's backend (modal, daytona) opens ports only when its machine starts, or the lease declared other ports | Release it and request again with `--ports N` (MCP `ports`), or use `gpurun submit --expose N` |
| `endpoint_notes`: `failed: …` | The port could not be exposed (the reason follows) | Act on the reason; the job itself keeps running |
| `cwd … is not on a volume/bind mount` | The job can't see files there | Work under the mounted workspace (e.g. `/work`) |
| `ModuleNotFoundError` in a job but not in the sandbox | Package installed outside the workspace | Run the job with `--snapshot`, install into a venv under the workspace, or set `PYTHONPATH` |
| A job runs the **old** code of a library you edited (e.g. in site-packages) | Plain jobs use the sandbox's image, not your edits outside the workspace | Run it with `--snapshot` |
| `no lease L… for this agent` / `no job J…` | Wrong id (or someone else's) | `gpurun status` lists yours |
| `gpurun: cannot reach coordinator` | Coordinator restarting or unreachable | Wait 10–30 s and retry; your leases survive restarts |
| `token is bound to container …` / `belongs to a sandbox` | Token used from the wrong place | Only use the token your sandbox was given |
| `notice: L12 … not claimed … back in the queue` | You missed a grant | `gpurun wait L12` (and keep calling while you wait) |

## 8. Before you finish

```bash
gpurun status        # no lease should be "queued" or "granted" unless you deliberately keep it
gpurun release --all # if anything is left
```
In your final report, say what GPU work you ran, on which lease, and how many GPU-hours
`charged_gpu_hours` shows.
