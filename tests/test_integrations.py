"""Checks for the Claude Code / Codex integration files and the in-sandbox installer (no model calls)."""
import json
import os
import re
import subprocess
import sys
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INT = os.path.join(ROOT, "integrations")


def test_skill_frontmatter():
    text = open(os.path.join(INT, "skill/gpucoord/SKILL.md")).read()
    m = re.match(r"^---\nname: (\S+)\ndescription: (.+?)\n---\n", text, re.S)
    assert m and m.group(1) == "gpucoord"
    assert 100 < len(m.group(2)) < 1024              # long enough to trigger, within the skill limit
    assert "guide.md" in text                         # points to the full guide shipped next to it


def test_templates_parse():
    mcp = json.load(open(os.path.join(INT, "claude-code/mcp.json")))
    assert mcp["mcpServers"]["gpu"]["url"] == "${GPU_COORD_URL}/mcp"
    st = json.load(open(os.path.join(INT, "claude-code/settings.json")))
    assert "mcp__gpu" in st["permissions"]["allow"]
    assert "release --all" in st["hooks"]["SessionEnd"][0]["hooks"][0]["command"]
    cfg = tomllib.loads(open(os.path.join(INT, "codex/config.toml")).read())
    assert cfg["mcp_servers"]["gpu"]["bearer_token_env_var"] == "GPU_COORD_TOKEN"
    assert cfg["mcp_servers"]["gpu"]["tool_timeout_sec"] > 300  # gpu_wait/gpu_run may take 300 s


def _install(home, *which):
    env = {"HOME": home, "PATH": "/usr/bin:/bin", "GPU_COORD_URL": "http://10.0.0.1:7070",
           "GPU_COORD_TOKEN": "gct_test"}
    r = subprocess.run([sys.executable, os.path.join(INT, "install_in_sandbox.py"), *which],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    return r.stdout


def test_installer_is_idempotent_and_keeps_user_config(tmp_path):
    home = str(tmp_path)
    os.makedirs(f"{home}/.codex")
    os.makedirs(f"{home}/.claude")
    open(f"{home}/.codex/config.toml", "w").write('model = "my-model"\n\n[projects."/x"]\ntrust_level = "trusted"\n')
    open(f"{home}/.codex/AGENTS.md", "w").write("# my rules\n")
    json.dump({"permissions": {"allow": ["Bash(ls:*)"]}, "theme": "dark"}, open(f"{home}/.claude/settings.json", "w"))
    for _ in range(2):
        _install(home)
    # gpurun env file (no /etc access as non-root -> ~/.config)
    if os.geteuid() != 0:
        assert "GPU_COORD_TOKEN=gct_test" in open(f"{home}/.config/gpucoord/env").read()
    # Claude Code
    assert os.path.exists(f"{home}/.claude/skills/gpucoord/SKILL.md")
    assert os.path.exists(f"{home}/.claude/skills/gpucoord/guide.md")
    assert open(f"{home}/.claude/CLAUDE.md").read().count("## GPUs (gpucoord)") == 1
    st = json.load(open(f"{home}/.claude/settings.json"))
    assert st["theme"] == "dark" and st["permissions"]["allow"] == ["Bash(ls:*)", "Bash(gpurun:*)", "mcp__gpu"]
    assert len(st["hooks"]["SessionEnd"]) == 1
    mcp = json.load(open(f"{home}/.claude/gpucoord-mcp.json"))
    assert mcp["mcpServers"]["gpu"]["headers"]["Authorization"] == "Bearer gct_test"
    assert oct(os.stat(f"{home}/.claude/gpucoord-mcp.json").st_mode & 0o777) == "0o600"
    # Codex
    raw = open(f"{home}/.codex/config.toml").read()
    cfg = tomllib.loads(raw)
    assert cfg["model"] == "my-model" and cfg["projects"]["/x"]["trust_level"] == "trusted"
    assert cfg["sandbox_mode"] == "danger-full-access" and raw.count("[mcp_servers.gpu]") == 1
    assert cfg["mcp_servers"]["gpu"]["url"] == "http://10.0.0.1:7070/mcp"
    agents = open(f"{home}/.codex/AGENTS.md").read()
    assert agents.startswith("# my rules") and agents.count("## GPUs (gpucoord)") == 1
    assert os.path.exists(f"{home}/.codex/skills/gpucoord/guide.md")


def test_installer_respects_existing_sandbox_mode(tmp_path):
    home = str(tmp_path)
    os.makedirs(f"{home}/.codex")
    open(f"{home}/.codex/config.toml", "w").write('sandbox_mode = "workspace-write"\n')
    _install(home, "codex")
    cfg = tomllib.loads(open(f"{home}/.codex/config.toml").read())
    assert cfg["sandbox_mode"] == "workspace-write"     # the user's choice wins
    assert not os.path.exists(f"{home}/.claude")       # only codex was requested


def test_gpurun_reads_env_file(tmp_path):
    f = tmp_path / "env"
    f.write_text("GPU_COORD_URL=http://127.0.0.1:9\nGPU_COORD_TOKEN=gct_x\n")
    r = subprocess.run([os.path.join(ROOT, "client/gpurun"), "status"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "GPU_COORD_ENV_FILE": str(f), "HOME": str(tmp_path)})
    # it found URL + token from the file and tried to connect (nothing listens on port 9)
    assert r.returncode == 125 and "cannot reach coordinator at http://127.0.0.1:9" in r.stderr
