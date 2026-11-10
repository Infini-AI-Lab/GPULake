# Running Claude Code and Codex in containers with this host's login

How to run Claude Code (Claude models, e.g. `claude-sonnet-5-5`) and Codex (GPT models, e.g.
`gpt-6.1-sol`) inside Docker sandboxes, using the login that already exists on this host. No API keys
are needed. Usage is charged to the logged-in Claude subscription or ChatGPT/OpenAI account.

There are three ways to start the containers:
1. [Harbor jobs](#1-harbor-jobs)
2. [`launch_agent.py`](#2-launch_agentpy-single-sandbox)
3. [plain `docker run`](#3-plain-docker-run)

Tested on 2026-11-09 with Claude Code 2.1.321, Codex 0.164.0 and Harbor 0.21.0.

## Where the logins live

| Agent | Host file | What is in it |
|---|---|---|
| Claude Code | `~/.claude/.credentials.json` | `claudeAiOauth.accessToken` (valid for a few hours; `expiresAt` in ms), `refreshToken`, scopes and subscription type |
| Codex | `~/.codex/auth.json` | ChatGPT login tokens (access + refresh) or an `OPENAI_API_KEY` |

To check how long the Claude access token is still valid, without printing it:

```bash
python3 -c "import json,time;d=json.load(open('$HOME/.claude/.credentials.json'))['claudeAiOauth'];\
print('valid for %.1f h' % ((d['expiresAt']/1000-time.time())/3600))"
```

The host's `claude` refreshes the access token when it runs. If the token has expired, run `claude`
once on the host (any command that talks to the API), then read it again.

## 1. Harbor jobs

Harbor's installed agents read their credentials from the environment of the `harbor run` process:

| Agent | Variables | What Harbor does with them |
|---|---|---|
| `claude-code` | `CLAUDE_CODE_OAUTH_TOKEN=<access token>` and `CLAUDE_FORCE_OAUTH=1` | Passes the token to `claude` in the container. `CLAUDE_FORCE_OAUTH=1` drops any `ANTHROPIC_API_KEY`, so the subscription is used. |
| `codex` | `CODEX_FORCE_AUTH_JSON=1` (or `CODEX_AUTH_JSON_PATH=/path/auth.json`) | Uploads `~/.codex/auth.json` into the container and links it as `$CODEX_HOME/auth.json`. |

Without these variables Harbor falls back to `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`.

```bash
cd ~/gpucoord
# export only in this shell; never write the token to a file or a job config
export CLAUDE_CODE_OAUTH_TOKEN=$(python3 -c "import json;print(json.load(open('$HOME/.claude/.credentials.json'))['claudeAiOauth']['accessToken'])")
export CLAUDE_FORCE_OAUTH=1
export CODEX_FORCE_AUTH_JSON=1

PYTHONPATH=~/gpucoord/integrations/harbor ~/Quantization-Bench/.venv/bin/harbor run \
    -c integrations/harbor/examples/job-agents.yaml -y --plugin gpucoord_harbor:GpucoordPlugin
```

The agents and models are set in the job config:

```yaml
agents:
  - name: claude-code
    model_name: anthropic/claude-sonnet-5-5
  - name: codex
    model_name: openai/gpt-6.1-sol
environment:
  delete: true          # remove the trial containers (and the credentials in them) afterwards
```

Notes:
- **Only the Claude access token is passed**, not the refresh token. Trials therefore work only until
  the token's `expiresAt`. For runs longer than that, see
  [Long runs: a dedicated Claude token](#long-runs-a-dedicated-claude-token).
- **The whole Codex `auth.json` is uploaded**, refresh token included (see [Cautions](#cautions)).
- **Harbor installs the CLIs in the container** during agent setup (curl/npm). The image needs internet
  for that, unless the CLI is already in the image.

## 2. `launch_agent.py` (single sandbox)

`integrations/launch_agent.py --auth-from-host` copies the host's login file into the sandbox with
`docker cp`: `~/.claude/.credentials.json` for `--agent claude`, `~/.codex/auth.json` for
`--agent codex`. The file is deleted with the container.

```bash
integrations/launch_agent.py --agent claude --name me-t1 --workspace ~/work/t1 --image IMG \
    --cli-from-host --auth-from-host --model claude-sonnet-5-5 --prompt "..."
integrations/launch_agent.py --agent codex  --name me-t2 --workspace ~/work/t2 --image IMG \
    --cli-from-host --auth-from-host --model gpt-6.1-sol --prompt "..."
```

- **`--cli-from-host`** mounts this host's `claude` binary, or the native Codex build, so the image
  doesn't need them.
- **Root containers:** the launcher sets `IS_SANDBOX=1`, so `claude --dangerously-skip-permissions`
  runs as root inside the container.
- **Cleanup:** add `--keep` to keep the container. Otherwise the launcher removes it, along with the
  copied login file, when the agent exits.

## 3. Plain `docker run`

**Claude Code: token in the environment.** The token is short-lived, and the refresh token stays on
the host:

```bash
TOKEN=$(python3 -c "import json;print(json.load(open('$HOME/.claude/.credentials.json'))['claudeAiOauth']['accessToken'])")
docker run --rm -it -e CLAUDE_CODE_OAUTH_TOKEN="$TOKEN" -e IS_SANDBOX=1 IMG \
    claude --dangerously-skip-permissions --model claude-sonnet-5-5 -p "..."
```

**Claude Code: whole login file.** It can refresh itself, so it suits long sessions. See
[Cautions](#cautions).

```bash
docker run -d --name me-c1 -e IS_SANDBOX=1 IMG sleep infinity
docker exec me-c1 mkdir -p /root/.claude
docker cp ~/.claude/.credentials.json me-c1:/root/.claude/.credentials.json
docker exec -it me-c1 claude --dangerously-skip-permissions
docker rm -f me-c1                     # removes the copy
```

**Codex:**

```bash
docker run -d --name me-x1 IMG sleep infinity
docker exec me-x1 mkdir -p /root/.codex
docker cp ~/.codex/auth.json me-x1:/root/.codex/auth.json
docker exec -it me-x1 codex exec --skip-git-repo-check -m gpt-6.1-sol "..."
docker rm -f me-x1
```

Don't use `-v ~/.claude:/root/.claude` (or `~/.codex`). It exposes the whole host config, history and
sessions to the agent, and lets the container write back to them.

## Long runs: a dedicated Claude token

`claude setup-token` (run on the host, interactive) creates a long-lived token meant for automation.
Use it as `CLAUDE_CODE_OAUTH_TOKEN` instead of the short-lived access token above. Store it like a
password, e.g. in a mode-600 file outside the repo, and export it only in the shell that starts the run.

**Observed failure (2026-11-10, Harbor 0.25):** a Claude Code trial copied the access token from
`~/.claude/.credentials.json` at job start. About 4 minutes later it failed with
`Failed to authenticate: OAuth token revoked. Please log in again`, while 5 other trials in the same job
finished. Claude sessions running on the host refresh and replace that token, so a copied access token
can stop working at any time. For anything longer than a quick test, use a `claude setup-token` token.

## Cautions

- **Refresh tokens.** Copying a whole login file (`.credentials.json`, Codex `auth.json`) gives the
  container the refresh token too.
  - If the agent refreshes, the provider may rotate the refresh token, and the host's copy can then stop
    working. Run `claude` / `codex login` on the host again if that happens.
  - Passing only the Claude access token (Harbor path, `CLAUDE_CODE_OAUTH_TOKEN`) avoids this.
- **Treat agent containers as holding your account.** The agent, and any code it runs, can read the
  login. Use it only in your own local sandboxes, never in images you push or share.
- **Nothing on disk.** Export tokens only in the launching shell. Don't put them in job configs,
  `.env` files in the repo, Dockerfiles or image layers.
- **Clean up.** Remove containers (Harbor `delete: true`, `launch_agent.py` without `--keep`).
- **Check outputs before sharing.** Before uploading or sharing job outputs (`harbor upload`, Crosstalk,
  …), check they contain no credentials:

  ```bash
  python3 - jobs/ <<'EOF'
  import json, os, sys
  tok = json.load(open(os.path.expanduser("~/.claude/.credentials.json")))["claudeAiOauth"]["accessToken"]
  cx = [v for v in json.dumps(json.load(open(os.path.expanduser("~/.codex/auth.json")))).split('"') if len(v) > 40]
  for dp, _, fs in os.walk(sys.argv[1]):
      for f in fs:
          b = open(os.path.join(dp, f), "rb").read()
          if tok.encode() in b or any(v.encode() in b for v in cx):
              print("CREDENTIAL FOUND:", os.path.join(dp, f))
  print("scan done")
  EOF
  ```

  This only finds the current Claude access token. Tokens that were refreshed in the meantime won't
  match.
- **Usage limits.** Usage counts against the subscription's limits, shared with your interactive
  sessions. Size concurrent trials (`n_concurrent_trials`) to match.
