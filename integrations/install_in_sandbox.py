#!/usr/bin/env python3
"""Install gpucoord guidance and config for Claude Code and/or Codex *inside* a sandbox container.

    python3 /opt/gpucoord/integrations/install_in_sandbox.py [claude] [codex]     (default: both)

Needs GPU_COORD_URL and GPU_COORD_TOKEN in the environment (set by `gpuctl docker-args`).
Idempotent: safe to run again. What it writes:

  /etc/gpucoord/env (or ~/.config/gpucoord/env)    URL + token for gpurun (Codex hides *TOKEN* vars)
  Claude Code: ~/.claude/skills/gpucoord/{SKILL.md,guide.md}, ~/.claude/CLAUDE.md (appended),
               ~/.claude/settings.json (merged), MCP server "gpu" (user scope, or
               ~/.claude/gpucoord-mcp.json for --mcp-config if the claude CLI is missing)
  Codex:       $CODEX_HOME/skills/gpucoord/{SKILL.md,guide.md}, $CODEX_HOME/AGENTS.md (appended),
               $CODEX_HOME/config.toml (sandbox/approval defaults + [mcp_servers.gpu])
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HOME = os.path.expanduser("~")
MARK = "<!-- gpucoord -->"


def say(msg):
    print(f"[gpucoord-install] {msg}")


def write_env_file(url, tok):
    for path in ("/etc/gpucoord/env", os.path.join(HOME, ".config/gpucoord/env")):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(f"GPU_COORD_URL={url}\nGPU_COORD_TOKEN={tok}\n")
            say(f"wrote {path}")
            return
        except OSError:
            continue
    say("WARNING: could not write an env file for gpurun")


def install_skill(dest):
    os.makedirs(dest, exist_ok=True)
    shutil.copy(os.path.join(HERE, "skill/gpucoord/SKILL.md"), os.path.join(dest, "SKILL.md"))
    shutil.copy(os.path.join(REPO, "docs/AGENT_GUIDE.md"), os.path.join(dest, "guide.md"))
    say(f"skill -> {dest}")


def append_block(path, src):
    text = open(src).read()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = open(path).read() if os.path.exists(path) else ""
    if MARK in old:
        old = old.split(MARK)[0].rstrip() + "\n" if old.split(MARK)[0].strip() else ""
    with open(path, "w") as f:
        f.write((old + "\n" if old else "") + MARK + "\n" + text)
    say(f"instructions -> {path}")


def merge(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(a[k], v) if k in a else v
        return out
    if isinstance(a, list) and isinstance(b, list):
        return a + [x for x in b if x not in a]
    return b


def install_claude(url, tok):
    d = os.path.join(HOME, ".claude")
    install_skill(os.path.join(d, "skills/gpucoord"))
    append_block(os.path.join(d, "CLAUDE.md"), os.path.join(HERE, "claude-code/CLAUDE.md"))
    sp = os.path.join(d, "settings.json")
    cur = json.load(open(sp)) if os.path.exists(sp) else {}
    new = json.load(open(os.path.join(HERE, "claude-code/settings.json")))
    if "hooks" in cur:  # don't duplicate our SessionEnd hook on re-install
        cur["hooks"]["SessionEnd"] = [h for h in cur["hooks"].get("SessionEnd", [])
                                      if "gpurun release --all" not in json.dumps(h)]
    json.dump(merge(cur, new), open(sp, "w"), indent=2)
    say(f"settings -> {sp}")
    mcp = {"mcpServers": {"gpu": {"type": "http", "url": f"{url}/mcp",
                                  "headers": {"Authorization": f"Bearer {tok}"}}}}
    mp = os.path.join(d, "gpucoord-mcp.json")
    fd = os.open(mp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(mcp, f, indent=2)
    if shutil.which("claude"):
        subprocess.run(["claude", "mcp", "remove", "--scope", "user", "gpu"], capture_output=True)
        r = subprocess.run(["claude", "mcp", "add", "--scope", "user", "--transport", "http", "gpu", f"{url}/mcp",
                            "--header", f"Authorization: Bearer {tok}"], capture_output=True, text=True)
        say("MCP server 'gpu' added (user scope)" if r.returncode == 0 else f"claude mcp add failed: {r.stderr}")
    else:
        say(f"claude CLI not found; use `claude --mcp-config {mp}`")


def install_codex(url, tok):
    home = os.environ.get("CODEX_HOME") or os.path.join(HOME, ".codex")
    install_skill(os.path.join(home, "skills/gpucoord"))
    append_block(os.path.join(home, "AGENTS.md"), os.path.join(HERE, "codex/AGENTS.md"))
    cp = os.path.join(home, "config.toml")
    cur = open(cp).read() if os.path.exists(cp) else ""
    tpl = open(os.path.join(HERE, "codex/config.toml")).read().replace("__GPU_COORD_URL__", url)
    top, table = tpl.split("[mcp_servers.gpu]", 1)
    # drop a previous gpucoord table, then put top-level keys first (TOML: before any [table])
    cur = re.sub(r"(?ms)^\[mcp_servers\.gpu\]\n.*?(?=^\[|\Z)", "", cur)
    tops = [l for l in top.splitlines() if re.match(r"^\w+\s*=", l)
            and not re.search(rf"(?m)^{l.split('=')[0].strip()}\s*=", cur)]
    parts = ["\n".join(tops), cur.strip(), "[mcp_servers.gpu]" + table.rstrip()]
    os.makedirs(home, exist_ok=True)
    open(cp, "w").write("\n\n".join(p for p in parts if p) + "\n")
    say(f"config -> {cp}")


def main():
    which = [a for a in sys.argv[1:] if a in ("claude", "codex")] or ["claude", "codex"]
    url, tok = os.environ.get("GPU_COORD_URL"), os.environ.get("GPU_COORD_TOKEN")
    if not url or not tok:
        sys.exit("GPU_COORD_URL and GPU_COORD_TOKEN must be set (see `gpuctl docker-args`)")
    write_env_file(url.rstrip("/"), tok)
    if "claude" in which:
        install_claude(url.rstrip("/"), tok)
    if "codex" in which:
        install_codex(url.rstrip("/"), tok)


if __name__ == "__main__":
    main()
