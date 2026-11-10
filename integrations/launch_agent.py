#!/usr/bin/env python3
"""Launch Claude Code or Codex in a Docker sandbox that can lease GPUs from gpucoord.

    integrations/launch_agent.py --agent claude --name alice-task7 --workspace ~/work/task7 \
        --image my-agent-image [--prompt "..."] [--cli-from-host] [--auth-from-host] [--keep]

Steps:
  1. `gpuctl docker-args` mints a token bound to this container. It goes in a 0600 env file, plus the
     read-only `gpurun` client.
  2. Starts the sandbox: no GPUs, workspace at /work, this repo read-only at /opt/gpucoord.
  3. Runs integrations/install_in_sandbox.py inside it: skill, guide, CLAUDE.md / AGENTS.md, MCP server
     "gpu", settings / config.toml.
  4. Runs the agent: headless with --prompt (claude -p / codex exec), otherwise interactive.
  5. On exit: `gpurun release --all` in the sandbox, removes the container (unless --keep), and revokes
     the token.

The image needs python3. The agent CLI must be in the image, or pass --cli-from-host to mount this
host's `claude` / `codex` binaries. Credentials: ANTHROPIC_API_KEY / OPENAI_API_KEY are passed
through if set. --auth-from-host copies this host's login (~/.claude/.credentials.json,
~/.codex/auth.json) into the container (it never leaves this machine; it is deleted with the
container).
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GPUCTL = os.path.join(REPO, ".venv", "bin", "gpuctl")


def run(*a, check=True, **kw):
    return subprocess.run(a, check=check, **kw)


def host_cli(name):
    p = shutil.which(name)
    if not p:
        sys.exit(f"--cli-from-host: `{name}` not found on this host")
    p = os.path.realpath(p)
    if name == "codex" and open(p, "rb").read(2) == b"#!":  # npm wrapper (bin/codex.js) -> static musl build
        pkg = os.path.dirname(os.path.dirname(p))           # .../node_modules/@openai/codex
        for dp, _, files in os.walk(pkg):
            if "codex" in files and "musl" in dp and dp.endswith("bin"):
                return os.path.dirname(dp)  # vendor dir: bin/{codex,codex-code-mode-host}, codex-path/rg, ...
        sys.exit("could not find the native codex build next to the npm wrapper")
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", choices=["claude", "codex"], required=True)
    ap.add_argument("--name", required=True, help="container name = gpucoord agent name (unique per sandbox)")
    ap.add_argument("--workspace", required=True, help="host dir mounted at /work")
    ap.add_argument("--image", required=True)
    ap.add_argument("--user", default=os.environ.get("USER", "agent"), help="gpucoord user (budgets are per user)")
    ap.add_argument("-c", "--config", default=os.path.expanduser("~/.gpucoord.yaml"))
    ap.add_argument("--network", help="docker network to put the sandbox on (created if missing)")
    ap.add_argument("--prompt", help="run headless with this prompt; otherwise start an interactive session")
    ap.add_argument("--model", help="model for the agent CLI")
    ap.add_argument("--cli-from-host", action="store_true", help="mount this host's agent CLI binary")
    ap.add_argument("--auth-from-host", action="store_true", help="copy this host's agent login into the sandbox")
    ap.add_argument("--keep", action="store_true", help="keep the sandbox (and token) after the agent exits")
    ap.add_argument("--setup-only", action="store_true",
                    help="prepare the sandbox and print how to attach; don't start the agent (implies --keep)")
    ap.add_argument("docker_args", nargs="*", help="extra `docker run` args (after --)")
    a = ap.parse_args()
    ws = os.path.abspath(os.path.expanduser(a.workspace))
    os.makedirs(ws, exist_ok=True)

    args = subprocess.run([GPUCTL, "-c", a.config, "docker-args", "--user", a.user, "--agent", a.name,
                           "--container", a.name], check=True, capture_output=True, text=True).stdout.split()
    if a.network and subprocess.run(["docker", "network", "inspect", a.network], capture_output=True).returncode:
        run("docker", "network", "create", a.network, stdout=subprocess.DEVNULL)
    extra = ["--network", a.network] if a.network else []
    if a.cli_from_host:
        src = host_cli(a.agent)
        if os.path.isdir(src):  # codex: mount the whole vendor dir; it finds its helpers next to itself
            extra += ["-v", f"{src}:/opt/codex-vendor:ro"]
        else:
            extra += ["-v", f"{src}:/usr/local/bin/{a.agent}:ro"]
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(k):
            extra += ["-e", k]
    run("docker", "run", "-d", *args, *extra, "-v", f"{ws}:/work", "-w", "/work", "-v", f"{REPO}:/opt/gpucoord:ro",
        "-e", "IS_SANDBOX=1",  # lets Claude Code skip permission prompts as root inside the container
        *a.docker_args, "--entrypoint", "sleep", a.image, "infinity", stdout=subprocess.DEVNULL)
    try:
        home = subprocess.run(["docker", "exec", a.name, "sh", "-c", "echo $HOME"], capture_output=True,
                              text=True, check=True).stdout.strip() or "/root"
        if a.cli_from_host and a.agent == "codex":
            run("docker", "exec", a.name, "sh", "-c",
                "ln -sf /opt/codex-vendor/bin/codex /usr/local/bin/codex && "
                "{ command -v rg >/dev/null || ln -sf /opt/codex-vendor/codex-path/rg /usr/local/bin/rg; }")
        if a.auth_from_host:
            src, dst = ((os.path.expanduser("~/.claude/.credentials.json"), f"{home}/.claude/.credentials.json")
                        if a.agent == "claude" else (os.path.expanduser("~/.codex/auth.json"), f"{home}/.codex/auth.json"))
            run("docker", "exec", a.name, "mkdir", "-p", os.path.dirname(dst))
            run("docker", "cp", src, f"{a.name}:{dst}", stdout=subprocess.DEVNULL)
        run("docker", "exec", a.name, "python3", "/opt/gpucoord/integrations/install_in_sandbox.py", a.agent)

        if a.agent == "claude":
            cmd = ["claude", "--dangerously-skip-permissions"]
            if a.model:
                cmd += ["--model", a.model]
            if a.prompt:
                cmd += ["-p", a.prompt]
        else:
            cmd = ["codex"]
            if a.model:
                cmd += ["-m", a.model]
            if a.prompt:
                cmd = ["codex", "exec", "--skip-git-repo-check"] + (["-m", a.model] if a.model else []) + [a.prompt]
        if a.setup_only:
            print(f"ready: docker exec -it -w /work {a.name} {shlex.join(cmd)}\n"
                  f"clean up: docker exec {a.name} gpurun release --all; docker rm -f {a.name}; "
                  f"{GPUCTL} -c {a.config} token revoke --user {a.user} --agent {a.name}")
            return
        tty = ["-it"] if not a.prompt and sys.stdin.isatty() else []
        print(f"[launch_agent] {a.name}: docker exec {' '.join(tty)} {a.name} {shlex.join(cmd)}", file=sys.stderr)
        rc = subprocess.run(["docker", "exec", *tty, "-w", "/work", a.name, *cmd]).returncode
    finally:
        if a.setup_only:
            return
        subprocess.run(["docker", "exec", a.name, "gpurun", "release", "--all"], capture_output=True)
        if not a.keep:
            subprocess.run(["docker", "rm", "-f", a.name], capture_output=True)
            subprocess.run([GPUCTL, "-c", a.config, "token", "revoke", "--user", a.user, "--agent", a.name],
                           capture_output=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
