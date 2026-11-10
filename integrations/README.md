# Agent integrations: Claude Code and Codex

These files let coding agents use gpucoord correctly from a GPU-less sandbox. They cover:
- **instructions:** a skill, the full guide, and an always-on `CLAUDE.md` / `AGENTS.md` block;
- **an MCP connection** to the coordinator;
- **harness settings:** timeouts, permissions and cleanup;
- **a launcher** that starts an agent in a gpucoord sandbox.

Verified with Claude Code 2.1.321 and Codex CLI 0.164.0 (see [Verification](#verification)).

| File | For | What it does |
|---|---|---|
| [`../docs/AGENT_GUIDE.md`](../docs/AGENT_GUIDE.md) | any model | The full guide: concepts, rules, CLI and MCP reference, recipes, troubleshooting. Installed as `guide.md` next to the skill. |
| `skill/gpucoord/SKILL.md` | Claude Code, Codex | Agent Skill (same format for both). Loads when a task needs a GPU; points to `guide.md`. |
| `claude-code/CLAUDE.md` | Claude Code | Short always-on block, appended to `~/.claude/CLAUDE.md`. |
| `claude-code/settings.json` | Claude Code | Merged into `~/.claude/settings.json`: allows `gpurun` and the `gpu` MCP tools; Bash timeout 10 min default, 60 min max; `SessionEnd` hook runs `gpurun release --all`. |
| `claude-code/mcp.json` | Claude Code | Project `.mcp.json` template (expands `${GPU_COORD_URL}`, `${GPU_COORD_TOKEN}`). |
| `codex/AGENTS.md` | Codex | Short always-on block, appended to `$CODEX_HOME/AGENTS.md`. |
| `codex/config.toml` | Codex | Merged into `$CODEX_HOME/config.toml`: `[mcp_servers.gpu]` (streamable HTTP, bearer token from `GPU_COORD_TOKEN`, `tool_timeout_sec = 360`) and the container-as-sandbox defaults. |
| `install_in_sandbox.py` | inside the sandbox | Installs everything above for `claude` and/or `codex`. Idempotent; keeps existing user config. |
| `launch_agent.py` | on the host | Creates the sandbox, installs, runs the agent, cleans up. |
| [`harbor/`](harbor/README.md) | Harbor jobs | `GpucoordDockerEnvironment`: Harbor's Docker environment with GPUs from gpucoord. Installs all of the above in every trial, leases GPUs for the verifier and cleans up. |

## Quick start (host)

```bash
# headless: run one task and exit
integrations/launch_agent.py --agent claude --name alice-t7 --workspace ~/work/t7 \
    --image my-agent-image --prompt "Profile kernels/attn.py on one GPU and report the fastest config"

integrations/launch_agent.py --agent codex --name alice-t8 --workspace ~/work/t8 \
    --image my-agent-image --prompt "..."

# interactive session
integrations/launch_agent.py --agent claude --name alice-t9 --workspace ~/work/t9 --image my-agent-image

# prepare only; attach yourself later
integrations/launch_agent.py --agent codex --name alice-t10 --workspace ~/work/t10 --image my-agent-image --setup-only
```

| Option | What it does |
|---|---|
| `--name` | Becomes the container name **and** the gpucoord agent identity. Use one name per sandbox. |
| `--user` | The gpucoord user. Budgets are per agent and per user. |
| `--network` | Puts the sandbox on that Docker network, creating it if needed. |
| `-c` | Coordinator config (default `~/.gpucoord.yaml`). |
| `--cli-from-host` | Mounts this host's `claude` binary, or the whole native Codex build, instead of requiring them in the image. |
| `--auth-from-host` | Copies this host's login into the container: `~/.claude/.credentials.json` or `~/.codex/auth.json`. It is deleted with the container. Otherwise `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` are passed through if set. All options for host logins (Harbor, plain Docker, cautions): [`../docs/CONTAINER_LOGINS.md`](../docs/CONTAINER_LOGINS.md). |
| `--keep` | Keeps the sandbox and its token after the agent exits. |
| after `--` | Extra `docker run` arguments, e.g. more volumes for model weights. |

When the agent exits, the launcher runs `gpurun release --all`, removes the container and revokes the
token. Even without that, the coordinator releases a removed sandbox's leases within about 30 s.

**Image requirements:**
- `python3`, for `gpurun` and the installer.
- The agent CLI, or `--cli-from-host`.
- Whatever your GPU jobs need (PyTorch, ...). Job containers reuse the sandbox image.

## Manual setup (your own launcher)

1. Start the sandbox with `$(gpuctl docker-args --user U --agent NAME --container NAME)`. This gives it
   the token env file and the `gpurun` client. Mount the workspace and, read-only, this repository
   (e.g. `-v ~/gpucoord:/opt/gpucoord:ro`).
2. Inside it, run `python3 /opt/gpucoord/integrations/install_in_sandbox.py claude` (or `codex`, or
   both).
3. Start the agent:
   - **Claude Code:** `claude` interactively, or `claude -p "<task>" --dangerously-skip-permissions`
     headless. The container is the sandbox; `IS_SANDBOX=1` lets this run as root.
   - **Codex:** `codex` interactively, or `codex exec --skip-git-repo-check "<task>"` headless.
4. Afterwards: `gpurun release --all`, remove the container, and run
   `gpuctl token revoke --user U --agent NAME`.

Without the installer, the minimum is the MCP server plus the guide:

```bash
# Claude Code
claude mcp add --scope user --transport http gpu "$GPU_COORD_URL/mcp" --header "Authorization: Bearer $GPU_COORD_TOKEN"
# Codex
codex mcp add gpu --url "$GPU_COORD_URL/mcp" --bearer-token-env-var GPU_COORD_TOKEN
```

For other agents, connect any MCP client to `$GPU_COORD_URL/mcp` (streamable HTTP, `Authorization:
Bearer <token>`). Give the model `docs/AGENT_GUIDE.md` as instructions.

## Why these settings

- **Env file for the token (`/etc/gpucoord/env`).** Codex removes variables matching `*KEY*` and
  `*TOKEN*` from the environment of the commands it runs (checked in the 0.164.0 binary), so
  `GPU_COORD_TOKEN` never reaches `gpurun`. `gpurun` falls back to `/etc/gpucoord/env`, then
  `~/.config/gpucoord/env`, then `$GPU_COORD_ENV_FILE`. The installer writes the first one it can (mode
  0600).
- **Codex `sandbox_mode = "danger-full-access"`, `approval_policy = "never"`.** The Docker container is
  the sandbox, and Codex's own `workspace-write` sandbox blocks the network `gpurun` needs. To keep it,
  set `sandbox_mode = "workspace-write"` and `[sandbox_workspace_write] network_access = true` yourself;
  the installer won't override a `sandbox_mode` you already set.
- **`tool_timeout_sec = 360`.** `gpu_wait` and `gpu_run` hold a call for up to 300 s.
- **Claude Code Bash timeouts (10 min default, 60 min max).** A foreground `gpurun` that the harness
  kills also stops the job. The guide still tells models to `--detach` anything long.
- **`SessionEnd` hook.** It releases leases when an interactive Claude Code session ends. The launcher
  and the coordinator's sandbox-liveness check are further safety nets.

## Verification

Run on 2026-11-09 with the `serving-env` image and the deployed coordinator (GPUs 4 and 5), or the test
instance when those GPUs were busy:

| Check | Claude Code 2.1.321 | Codex 0.164.0 |
|---|---|---|
| MCP server from inside the sandbox | `claude mcp list` → `gpu: … (HTTP) - ✔ Connected` | `codex mcp list` → `gpu … enabled  Bearer token` |
| "Run nvidia-smi on 1 GPU for 0.1 h and give it back" (gpucoord not named in the prompt) | requested with a purpose, ran via `gpurun`, released; correct GPU name and UUID; 23 s | read the skill, requested, ran, released, checked `gpurun status`; 20 s |
| Same task while both GPUs were busy, with a "give up after ~90 s" instruction | waited 90 s, cancelled its queued lease, reported accurately | waited ~70 s, cancelled its queued lease, reported accurately |
| Leftovers afterwards | none (lease cancelled or released, token revoked, container removed) | none |

Automated checks: `tests/test_integrations.py`. It checks that the templates parse, that the installer
is idempotent and preserves existing user config, and the `gpurun` env-file fallback.
