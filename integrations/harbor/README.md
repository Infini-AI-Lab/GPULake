# Harbor integration

`gpulake_harbor.GpulakeDockerEnvironment` is a drop-in replacement for Harbor's `docker` environment.
Trials run in GPU-less sandboxes and lease GPUs from gpulake, so many concurrent trials share a small
GPU pool. Without it, each GPU trial has a device pinned through a compose overlay
(`override_gpus: 0` + `gpu_overlay_nvidia.yaml`).

Built for **Harbor 0.25.0** (latest release, Docker backend, Linux). Also tested with Harbor 0.21.0 and
the 0.15.0 fork in MLE-Bench. Agents: Claude Code 2.1.32x and Codex 0.164.0. See
[Verification](#verification).

## Quick start

```bash
# 1. a coordinator is running (see ../../README.md), e.g. the systemd service with ~/.gpulake.yaml
# 2. Harbor itself, e.g. in this checkout (tests/test_harbor.py uses it by default):
uv venv .venv-harbor && uv pip install --python .venv-harbor/bin/python "harbor==0.25.0"
# 3. make the package importable by Harbor: either
export PYTHONPATH=~/gpulake/integrations/harbor
#    or install it into Harbor's virtualenv (editable, so it finds client/gpurun in this checkout)
uv pip install --python /path/to/harbor/.venv/bin/python -e ~/gpulake/integrations/harbor
# 4. run (always pass the plugin, see below)
harbor run -c integrations/harbor/examples/job-oracle.yaml -y --plugin gpulake_harbor:GpulakePlugin   # no LLM
harbor run -c integrations/harbor/examples/job-agents.yaml -y --plugin gpulake_harbor:GpulakePlugin   # Claude Code + Codex
```

**Pass `--plugin gpulake_harbor:GpulakePlugin`.** Harbor's `[verifier] timeout_sec` covers the whole
verification, including any time spent waiting for GPUs. When the pool is busy, a verifier that waits
in the queue inside that budget ends in `VerifierTimeoutError`. The plugin hooks two trial events:
- **`AGENT_END`:** releases the agent's leases at once;
- **`VERIFICATION_START`:** Harbor emits it *before* starting the verifier timer, so the plugin leases
  the verifier's GPUs then, waiting as long as needed. The tests then run on the granted lease.

Harbor (0.21–0.25) only takes plugins on the command line; the `plugins:` key in job configs is ignored.

**What the environment changes relative to Harbor's `docker` environment (0.25):**
- **No GPU for the sandbox.** Harbor ≥ 0.24 reserves `[environment] gpus = N` for the main container
  with a Compose device request; the gpulake environment requests none. The agent and the verifier
  lease GPUs instead, and the task's `gpus` value sets the verifier's lease.
- **`auto_mounting` defaults to true.** Harbor 0.25 changed it to false, copying `/logs` out after each
  phase instead of bind-mounting it. GPU job containers see only the sandbox's mounts, so `/logs/verifier`
  must be a mount. If you set `--ek auto_mounting=false`, `/logs` goes on a shared volume instead.

The job config only changes the environment:

```yaml
environment:
  import_path: gpulake_harbor:GpulakeDockerEnvironment
  delete: true
  kwargs:
    gpulake_config: ~/.gpulake.yaml   # coordinator config: admin socket + public URL
    gpulake_user: harbor-eval         # gpulake user; budgets and limits apply to it
agents:
  - name: claude-code
    model_name: anthropic/claude-sonnet-5-5
    mcp_servers: [{name: gpu, transport: stdio, command: gpurun, args: [mcp]}]   # optional
```

The Harbor process must be able to open the coordinator's admin socket, so run it as the coordinator's
owner on the GPU host.

**Migrating an existing GPU job config:**
- remove `override_gpus: 0` and the `extra_docker_compose:` GPU overlay;
- replace `type: docker` with the `import_path` and `kwargs` above;
- keep `[environment] gpus = N` in the tasks; it now sets how many GPUs the verifier leases.

## What happens in each trial

| Phase | What the environment does |
|---|---|
| **Compose up** | Starts `main` with **no GPU devices**. Adds a compose override that:<br>• puts the task workdir and `/tests` on anonymous volumes, seeded from the image, so GPU job containers (`--volumes-from` the sandbox) see the agent's files and the tests;<br>• mounts `gpurun` at `/usr/local/bin/gpurun`;<br>• sets `GPULAKE_URL` and the Claude Code Bash timeouts. |
| **After start** | Mints a gpulake token bound to the container. The agent identity is the trial's session id (`<task>__<id>__env`), so every trial has its own limits and usage. Then installs:<br>• `/etc/gpulake/env` (URL + token; Codex hides `*TOKEN*` env vars);<br>• the gpulake skill + guide in `~/.claude/skills`, `~/.agents/skills` and `~/.codex/skills`;<br>• the short always-on instructions in `$CLAUDE_CONFIG_DIR/CLAUDE.md` (`/logs/agent/sessions`), `$CODEX_HOME/AGENTS.md` (`/tmp/codex-home`), `~/.claude/CLAUDE.md` and `~/.codex/AGENTS.md`. |
| **Agent** | The agent uses `gpurun` (all agents) or the `gpu_*` MCP tools (if `mcp_servers` lists the stdio bridge). |
| **Agent end** (plugin) | Releases everything the agent still holds: its leases end and its jobs are stopped. Without the plugin this happens when the verifier starts. |
| **Verifier** | If the task declares `gpus = N`, leases N GPUs under a second identity, `<session>.verify`:<br>• **with the plugin:** before Harbor's verifier timer starts (`gpurun request … --retry-denied`), then runs the test command as `gpurun LEASE -- bash -c '<test command>'` and releases;<br>• **without it:** `gpurun batch -g N … --retry-denied -- …`, so the queue wait counts against the timeout.<br>The tests run in a GPU job container with the same files, network and user. `gpurun`'s own messages go to `/logs/verifier/gpulake.log`. |
| **Stop** | Releases all leases of both identities and waits until the trial's job containers have exited (they share the sandbox's volumes and network). Writes `<trial_dir>/gpulake_usage.json` (leases, jobs, charged GPU-hours), revokes both tokens, then lets Harbor run `compose down`. |

Tasks with `allow_internet = false` or an allowlist still reach the coordinator: the environment adds the
coordinator's IP to Harbor's egress-control allowlist (initially and on every phase change). Job
containers join the sandbox's network namespace and inherit the policy, so a GPU job has no internet
either.

## Environment kwargs

| kwarg | Default | Meaning |
|---|---|---|
| `gpulake_config` | `~/.gpulake.yaml` | Coordinator config. Uses `server.admin_socket`, `server.public_url` and `runner.stop_timeout`. |
| `gpulake_user` | `harbor` | gpulake user for all trials of the job. Give each job (or each team member) its own. |
| `gpulake_verifier_gpus` | task's `gpus` | GPUs leased for the verifier. `0` runs the tests in the sandbox without a GPU. |
| `gpulake_verifier_hours` | `0.5` | Length of the verifier lease. Keep it ≥ the verifier timeout; the job is stopped when the lease expires. |
| `gpulake_verifier_wait_s` | `3600` | How long the verifier waits for GPUs, both in the queue and while retrying denials. |
| `gpulake_shared_paths` | `[workdir, /tests]` | Paths put on volumes so GPU jobs see them. Add data or package dirs, e.g. `/usr/local/lib/python3.12/site-packages`, if agents `pip install` outside the workdir. |
| `gpulake_instruction_files` | see above | `{path in container: file under integrations/}`. Set `{}` to install no always-on instructions. |
| `gpulake_token_ttl` | `2d` | Token lifetime (tokens are also revoked at stop). |
| `gpulake_snapshot` | `false` | GPU jobs start from a snapshot of the sandbox (`GPULAKE_SNAPSHOT=1` in the trial; the verifier passes `--snapshot`). **Turn it on for tasks where the agent patches installed libraries or installs packages outside the workdir** (e.g. MLE-Bench system-integration and env-setup tasks). Without it, the tests run against the image's original code. Costs one commit per GPU job. |
| `gpulake_agent_clis` | `false` | `true` (or `[claude]`, `[codex]`) mounts this host's `claude` binary and native Codex build into every trial, so Harbor's `claude-code` / `codex` agents skip their per-trial apt + npm install. **Needed for task images without apt sources or internet** (e.g. MLE-Bench kernel-generation and system-integration images strip `/etc/apt/sources.list*`), and it saves minutes of setup per trial. |
| `gpulake_repo` | this checkout | gpulake checkout providing `client/gpurun`, the skill and the guide (or `$GPULAKE_REPO`). |

## Writing GPU tasks

- **`[environment] gpus = N`** declares the need. The sandbox never gets devices; the agent leases them,
  and the verifier gets N for the tests.
- **Shared files.** GPU jobs see only the sandbox's volumes: the workdir, `/tests`, `/logs` and any
  `gpulake_shared_paths`. Tell agents to keep code, venvs and caches under the workdir (the installed
  guide already does).
- **Image.** Jobs run in the task image, with the GPU attached by the NVIDIA runtime, so it must contain
  the CUDA user-space libraries the work needs (`nvidia/cuda:*` or a PyTorch image). `nvidia-smi` is
  injected by the runtime.
- **Tests.** `tests/test.sh` runs unchanged on a GPU. Use the image's Python (`python3 -m pytest …`) or
  a venv under a shared path.
- **Instruction.** It doesn't need to mention gpulake: agents learn it from the installed skill and
  instructions. Saying "this sandbox has no GPU" helps weaker agents.

Example tasks: `examples/tasks/gpu-smoke` and `examples/tasks/gpu-offline` (with `allow_internet = false`).

## Agents that use all their time

Headless Claude Code and Codex sessions end when the model gives a final answer. On open-ended tasks (make it
faster, uncapped reward) that is usually far too early. `gpulake_harbor.agents` has both agents with a
keep-going loop (after [ServerBench](https://github.com/Infini-AI-Lab/Server-Bench)): when a session ends,
the same session is resumed in the same sandbox (Harbor's `resume`: `claude --continue`,
`codex exec resume --last`) with a continuation message that states the time left and that there is no finish
line, until less than `min_left_s` is left.

```yaml
agents:
  - import_path: gpulake_harbor.agents:KeepGoingClaudeCode    # or gpulake_harbor.agents:KeepGoingCodex
    model_name: anthropic/claude-sonnet-5-5
    kwargs: {budget_s: 18000, min_left_s: 1200, max_rounds: 50, min_gpu_h: 0.1, max_idle_rounds: 6}
    env: {TASK_TIME_LIMIT_S: "18000"}    # optional: what the task's `timeleft` counts against
```

Time left = the smaller of `timeleft --seconds` in the sandbox (if the task has it) and `budget_s` since the agent
started. A round that errors (API error, crashed CLI) is resumed too; three rounds in a row that error, or end
within a minute with no GPU budget left, stop the loop. Where the sandbox has `gpurun`, every continuation states
the GPU-hours left (`gpurun status`), and a round that ends within a minute *with* budget left (at least
`min_gpu_h`, default 0.1) counts as the agent stopping early: it is resumed with a message naming the unused time
and budget, up to `max_idle_rounds` (default 6) such rounds in a row. (In a pilot the old rule stopped a kernel
agent with 2 h 34 min and 0.65 GPU-h left, after it said its remaining idea was worth "about 1%".) Each round's
console log is kept as `claude-code.round<N>.txt` / `codex.round<N>.txt`. Set the trial's agent timeout a little
above `budget_s`.

## Agent installation on locked-down task images (e.g. MLE-Bench)

**How Harbor installs installed agents (`claude-code`, `codex`, …):** in every trial, after the
container starts, `agent.setup()` runs `install()` and then `configure()`, inside the container:
- `install()` downloads and installs the CLI; for Claude Code and Codex that means `apt-get install nodejs npm …`
  plus npm or a bootstrap script.
- `configure()` writes the per-trial config, MCP servers and skills.
- Harbor's network policies apply `[agent]` restrictions only to `agent.run()`; setup runs under the
  `[environment]` baseline.

**What MLE-Bench tasks do differently:**
- They strip apt sources at image **build** time (`rm -rf /etc/apt/sources.list*`).
- They start an iptables firewall (`restrict-network.sh`) as the container **entrypoint**, which allows
  only LLM API hosts.
- Both take effect before Harbor's install runs, so a runtime install of Claude Code or Codex fails
  (`E: Package 'nodejs' has no installation candidate`, or setup timeouts).
- The tasks pre-bake mini-swe-agent instead. Harbor itself never removes apt sources.

**Ways to run Claude Code / Codex on such images:**

| Approach | How |
|---|---|
| Mount this host's CLIs | `gpulake_agent_clis: true` (this integration). Harbor finds `claude` / `codex` on `PATH` and skips `install()`, with no image rebuild. |
| Bake them into the image | Add `nodejs` + `npm install -g @anthropic-ai/claude-code @openai/codex` to the Dockerfile (MLE-Bench `RUNNING_NATIVE_AGENTS.md`). Harbor reuses a baked CLI whose version matches; with Harbor ≥ 0.25 add `--ak skip_install=true` to skip `install()` entirely. |

**Logins and the firewall:** Codex logged in with a ChatGPT account (`CODEX_FORCE_AUTH_JSON=1`) talks to
`chatgpt.com`, which `restrict-network.sh` blocks. Either:
- set `ALLOWED_HOSTS=chatgpt.com` for the `harbor run` process (the tasks' compose file passes it in);
- use API keys (`api.openai.com` and `api.anthropic.com` are allowed);
- for test runs that don't need the anti-cheat firewall, add a compose overlay through
  `extra_docker_compose` that drops `NET_ADMIN`. The script then prints `NOT firewalled` and starts
  normally:
  ```yaml
  services:
    main:
      cap_add: !override [SYS_ADMIN]   # keep SYS_ADMIN for ncu; without NET_ADMIN there is no iptables firewall
  ```

## Policy for evaluation jobs

Each trial is its own gpulake agent, and every trial of a job is the same gpulake user. Set limits that
fit the job:

```yaml
policy:
  agents:
    "harbor-eval/*":  {max_gpus_per_lease: 2, max_hours_per_lease: 2, budgets: [{gpu_hours: 4, window: 1d}]}
  users:
    harbor-eval:      {max_concurrent_gpus: 16, budgets: [{gpu_hours: 200, window: 1d}]}
```

- **User limits.** `max_concurrent_gpus` counts GPUs **held or queued**. When `n_concurrent_trials × gpus`
  exceeds it, extra requests are *denied*, not queued, and the denial says `"retryable": true`:
  - agents see the denial and are told to retry later;
  - verifiers retry automatically (`--retry-denied`);
  - size the user limit to the job to avoid denials.
- **Budgets.** Rolling budgets apply per trial (agent pattern) and per job (user).
- **Contention.** Leases also carry `contended_s`: the seconds their GPUs were shared with a process
  outside the lease, e.g. another user's job. Treat timing-sensitive results from such trials with care.
- **Usage.** `gpulake_usage.json` in each trial directory has the charged GPU-hours, for reporting cost
  per trial.

## Verification

Run on 2026-11-09 on the 8× H200 NVL host, pool GPUs 4 and 5, Harbor 0.21.0:

| Run | Result |
|---|---|
| Oracle, `gpu-smoke` | reward 1.0 in 17 s. The agent leased via `gpurun batch`; the verifier leased GPU 4 as `….verify`; both tokens revoked; no containers left. |
| Claude Code (`claude-sonnet-5-5`) + Codex (`gpt-6.1-sol`), `gpu-smoke`, stdio MCP bridge configured | both reward 1.0, 1 min 56 s for the job. Claude Code loaded the skill and used `gpu_request` → `gpu_run` → `gpu_release` over the MCP bridge; Codex used `gpurun batch`. Both gave a purpose and released. |
| Oracle: 4 trials × 2 GPUs plus 1 trial that leaves a detached job running and never releases, `n_concurrent_trials: 5`, 2-GPU pool | 5/5 reward 1.0 in 68 s. The 2-GPU leases ran one after another. One request hit the user limit, was denied as retryable and was retried. The leaked job was stopped (exit 143) before its verifier ran. No containers, networks or volumes left. |
| Oracle, `gpu-smoke` variant with a 60 s verifier timeout, while another lease holds both GPUs for 120 s | **without** the plugin: `VerifierTimeoutError` after 60 s, with the queued lease cancelled cleanly. **With** `--plugin gpulake_harbor:GpulakePlugin`: the verifier waited 116 s in the queue, got GPU 4, reward 1.0. |
| MLE-Bench `gpu_tasks/custom-kernel` (CUDA kernel via CuPy, `nvidia/cuda:12.8.1-devel` image), oracle, plugin on, GPUs 4 and 5 busy with other users' jobs | reward 1.0: the verifier waited 2,186 s in the queue (vs the task's 600 s verifier timeout), then the 3 CuPy tests passed on GPU 4. The same run without the plugin had ended in `VerifierTimeoutError`. |
| Same task, Claude Code (`claude-sonnet-5-5`) and Codex (`gpt-6.1-sol`), plugin on, free GPUs | both reward 1.0:<br>• Claude: 3 min; `gpurun batch` twice (first test exited 2, fixed, re-ran); 0.002 GPU-h.<br>• Codex: 3.5 min; one 0.05 h lease, 3 test jobs (one exited 1, fixed); 0.016 GPU-h.<br>Codex's first attempt failed in Harbor's own `apt-get install` (archive.ubuntu.com unreachable); the retry passed. No credentials found in the job outputs. |
| Oracle, `gpu-offline` (`allow_internet = false`) | reward 1.0. The egress sidecar was active (pypi.org reachable from a normal container but not from the sandbox or its GPU job), and the coordinator was reachable. |

Automated: `tests/test_harbor.py`:
- unit checks: override contents, verifier detection, network policies;
- an opt-in end-to-end oracle job against a throwaway coordinator (`GPULAKE_HARBOR_E2E=1`).

## Limits

- **Docker environment only.** Cloud backends (Modal, Daytona, …) run elsewhere and can't reach a
  host-local coordinator or start sibling containers.
- **Linux containers only.**
- **Egress allowlist is IP-wide.** It allows the coordinator's IP on every port, because Harbor's
  allowlist has no port filter.
- **Multi-step tasks.** The agent's leases are released at every verification step.
- **Separate verifier environments** (`[verifier] environment_mode = "separate"`) are untested.
