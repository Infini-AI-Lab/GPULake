"""Real coding agents on different GPU problems, all sharing ONE GPU through gpucoord (Harbor 0.25).

    python3 experiments/timeshare/harbor_demo.py --gpu 4 --out DIR \
        --claude-tasks cuda-topk-indices,cuda-radix-partition,... --codex-tasks cuda-linear-recurrence,...

Starts its own coordinator (instance gpucoord-demo, port 17076) whose pool is just --gpu, then runs one Harbor
job per agent type concurrently (Claude Code on --claude-tasks, Codex on --codex-tasks), every trial at once.
Agents get gpucoord's sharing playbook (instruction files + skill) and the gpu_* MCP tools; their sandboxes have
no GPU, so every GPU step goes through the coordinator. Afterwards: `python3 analyze_harbor.py DIR`.

Logins: the host's Claude Code OAuth token and Codex auth.json are passed to the trials (see
docs/CONTAINER_LOGINS.md); --dry-run writes the configs without starting anything.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(ROOT, ".venv", "bin")
INSTANCE, PORT = "gpucoord-demo", 17076
MLE_DIRS = [os.path.expanduser(f"~/MLE-Bench/mle_tasks/{g}") for g in
            ("kernel-generation", "training-speedrun", "system-integration", "compilation", "mle-training")] \
    + [os.path.expanduser("~/MLE-Bench/gpu_tasks")]
TASK_DIRS = MLE_DIRS + [os.path.join(ROOT, "experiments", "demo-tasks")]
INSTRUCTION_TARGETS = {"/logs/agent/sessions/CLAUDE.md": "CLAUDE.md", "~/.claude/CLAUDE.md": "CLAUDE.md",
                       "/installed-agent/codex-home/AGENTS.md": "AGENTS.md", "/tmp/codex-home/AGENTS.md": "AGENTS.md",
                       "~/.codex/AGENTS.md": "AGENTS.md"}
MODELS = {"claude-code": "anthropic/claude-sonnet-5-5", "codex": "openai/gpt-6.1-sol", "oracle": None}


def coord_config(out, gpus, agent_gpu_hours=100, max_lease_hours=2, port=PORT, backends=None, agent_backends=None):
    # a second launcher at the same time needs its own port, admin socket and instance (job container names)
    suffix = "" if port == PORT else f"-{port}"
    sock = os.path.expanduser(f"~/.gpucoord/demo{suffix}.sock")
    cfg = {
        "server": {"listen": [f"127.0.0.1:{port}", f"10.100.0.1:{port}"], "public_url": f"http://10.100.0.1:{port}",
                   "admin_socket": sock, "db": os.path.join(out, "coord.db"), "log_dir": os.path.join(out, "logs"),
                   "tick": "1s", "sample_every": "1s", "instance": INSTANCE + suffix},
        "pool": {"initial": list(gpus), "settle": "60s", "respect_foreign": True},
        "runner": {"attach_grace": "15s", "stop_timeout": 15, "shm_size": "8g"},
        "policy": {"min_hours": 0.01, "idle_reclaim": "10m", "claim_deadline": "5m", "expiry_grace": "1m",
                   "defaults": {"max_gpus_per_lease": 1, "max_hours_per_lease": max_lease_hours, "max_concurrent_gpus": 1,
                                "max_pending_requests": 1,
                                "budgets": [{"gpu_hours": agent_gpu_hours, "window": "8h"}]},
                   # the budget is the coding agent's; verifiers (<trial>.verify) are not charged against it
                   "agents": {"*/*.verify": {"max_hours_per_lease": 2, "budgets": [{"gpu_hours": 100, "window": "8h"}]}},
                   "users": {"default": {"max_concurrent_gpus": 64, "budgets": [{"gpu_hours": 100, "window": "8h"}]}}},
    }
    if backends:   # rented GPUs (gpucoord.remote): every backend's slots join the pool after the local GPUs
        cfg["backends"] = backends
        cfg["pool"]["initial"] += [f"{name}:{i}" for name, b in backends.items() for i in range(int(b.get("slots", 1)))]
    if not gpus:   # no local GPUs: don't even look (NVML), every GPU is rented; graders go there too (--sync)
        cfg["server"]["local_gpus"] = False
        if not backends:
            raise SystemExit("--gpu none needs --backends (rented GPUs)")
    if backends and gpus:   # graders stay on this host's GPUs when it has some
        cfg["policy"]["agents"]["*/*.verify"]["backends"] = ["local"]
    if agent_backends:   # which backends the coding agents may use
        cfg["policy"]["agents"] = {"*/*": {"backends": agent_backends},
                                   "*/*.verify": dict(cfg["policy"]["agents"]["*/*.verify"],
                                                      **({"backends": ["local"]} if gpus else {}))}
    path = os.path.join(out, "coord.yaml")
    json.dump(cfg, open(path, "w"), indent=1)
    return path, sock


def task_dir(name):
    for d in TASK_DIRS:
        if os.path.isdir(os.path.join(d, name)):
            return d
    raise SystemExit(f"task {name} not found in {TASK_DIRS}")


def job_config(out, cfg, agent, tasks, a, key=None):
    key = key or agent
    by_dir = {}
    for t in tasks:
        by_dir.setdefault(task_dir(t), []).append(t)
    job = {
        "job_name": f"demo-{key}", "jobs_dir": os.path.join(out, "jobs"), "n_attempts": a.attempts,
        "n_concurrent_trials": len(tasks) * a.attempts,
        "environment": {
            "import_path": "gpucoord_harbor:GpucoordDockerEnvironment", "delete": True,
            # no-firewall.yaml drops the iptables firewall of MLE-Bench task images; demo-tasks use Harbor's own
            # egress policy (task.toml network_mode), which stays on
            "extra_docker_compose": [os.path.join(HERE, "no-firewall.yaml")]
            if a.no_firewall and any(d in MLE_DIRS for d in by_dir) else [],
            **({"override_cpus": a.cpus} if a.cpus else {}),
            "kwargs": dict({"gpucoord_config": cfg, "gpucoord_user": "demo", "gpucoord_agent_clis": True,
                            "gpucoord_snapshot": True, "gpucoord_verifier_wait_s": 14400,
                            "gpucoord_verifier_hours": 1.5}, **playbook_kwargs(a))},
        "agents": [{**agent_ref(agent, a), "model_name": MODELS[agent],
                    "override_timeout_sec": a.agent_timeout or None,
                    "mcp_servers": [] if agent == "oracle" else
                    [{"name": "gpu", "transport": "stdio", "command": "gpurun", "args": ["mcp"]}]}],
        "datasets": [{"path": d, "task_names": ts} for d, ts in by_dir.items()],
    }
    path = os.path.join(out, f"job-{key}.yaml")
    json.dump(job, open(path, "w"), indent=1)
    return path


KEEP_GOING = {"claude-code": "gpucoord_harbor.agents:KeepGoingClaudeCode", "codex": "gpucoord_harbor.agents:KeepGoingCodex"}


def agent_ref(agent, a):
    """The agent, resumed while the task has time left (--keep-going, the default), or Harbor's own (it ends when
    the model gives its final answer: on the demo tasks after 13-113 of 300 minutes)."""
    if not a.keep_going or agent not in KEEP_GOING:
        return {"name": agent}
    budget = a.agent_timeout or 18000
    ref = {"import_path": KEEP_GOING[agent],
           "kwargs": {"budget_s": budget - 120, "min_left_s": min(1200, budget / 6)}}
    if a.agent_timeout:   # a shorter run than the task's own: `timeleft` (agent and harness) counts that
        ref["env"] = {"TASK_TIME_LIMIT_S": str(int(a.agent_timeout))}
    return ref


def playbook_kwargs(a):
    """share: the integration's own instructions and skill (gpurun submit, short jobs). Any other name: the
    instruction files and skill in playbooks/<name>/ (CLAUDE.md, AGENTS.md, SKILL.md, guide.md)."""
    if a.playbook == "share":
        return {}
    d = os.path.join(HERE, "playbooks", a.playbook)
    return {"gpucoord_skill_dir": d,
            "gpucoord_instruction_files": {t: os.path.join(d, f) for t, f in INSTRUCTION_TARGETS.items()}}


def login_env(llm=True):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "integrations", "harbor"))
    if not llm:   # oracle only: no logins needed
        return env
    cred = json.load(open(os.path.expanduser("~/.claude/.credentials.json")))["claudeAiOauth"]
    env.update(CLAUDE_CODE_OAUTH_TOKEN=cred["accessToken"], CLAUDE_FORCE_OAUTH="1", CODEX_FORCE_AUTH_JSON="1")
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True,
                    type=lambda v: [] if v.lower() in ("none", "") else [int(x) for x in v.split(",")],
                    help="GPU index, or a comma-separated list (e.g. 6,7): the pool the agents share; "
                         "`none`: no local GPUs (as on a laptop or CPU server): only --backends")
    ap.add_argument("--out", required=True)
    ap.add_argument("--claude-tasks", default="")
    ap.add_argument("--codex-tasks", default="")
    ap.add_argument("--oracle-tasks", default="", help="run the tasks' solution/solve.sh (no LLM)")
    ap.add_argument("--agent-gpu-hours", type=float, default=100,
                    help="GPU-hour budget per trial (8 h window), e.g. 0.5 (30 GPU-minutes) for the demo-tasks")
    ap.add_argument("--port", type=int, default=PORT, help="coordinator port; another value for a second run at once")
    ap.add_argument("--backends", help="YAML file with a `backends:` map (RunPod, Vast.ai, ...; see README): "
                                       "their GPUs join the pool after --gpu")
    ap.add_argument("--agent-backends", help="comma-separated backends the agents may use (e.g. runpod,vast); "
                                             "graders always use the local GPUs (--gpu)")
    ap.add_argument("--attempts", type=int, default=1, help="trials per task and harness (all run at once)")
    ap.add_argument("--max-lease-hours", type=float, default=2,
                    help="longest lease (and so longest GPU job) an agent may hold, e.g. 0.5")
    ap.add_argument("--cpus", type=float, default=None,
                    help="CPUs per sandbox (Harbor override_cpus; default: each task's own)")
    ap.add_argument("--agent-timeout", type=float, default=2700, help="seconds; 0: the task's own")
    ap.add_argument("--harbor", default=os.path.join(ROOT, ".venv-harbor", "bin", "harbor"))
    ap.add_argument("--no-firewall", action="store_true", default=True,
                    help="drop the tasks' iptables egress firewall (default; testing only)")
    ap.add_argument("--playbook", default="share", help="share (default) or a directory name under playbooks/, "
                                                           "e.g. hold: one lease for the whole session")
    ap.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True,
                    help="resume an agent that ends its session early, while the task has time left (default)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    import yaml
    backends = yaml.safe_load(open(a.backends))["backends"] if a.backends else None
    cfg, sock = coord_config(out, a.gpu, a.agent_gpu_hours, a.max_lease_hours, a.port, backends,
                             a.agent_backends.split(",") if a.agent_backends else None)
    # MLE-Bench tasks and our demo tasks go in separate Harbor jobs: the extra compose file MLE-Bench images need
    # (no-firewall.yaml, with Compose's `!override` tag) is per job, and Harbor's own YAML parsing of the demo
    # tasks' egress setup rejects that tag. Both jobs of a harness run at once; names differ by a "--tasks" suffix.
    jobs = {}
    for ag, ts in (("claude-code", a.claude_tasks), ("codex", a.codex_tasks), ("oracle", a.oracle_tasks)):
        tasks = [t for t in ts.split(",") if t]
        mle = [t for t in tasks if task_dir(t) in MLE_DIRS]
        own = [t for t in tasks if task_dir(t) not in MLE_DIRS]
        for group, key in ((mle, ag), (own, ag + "--tasks" if mle else ag)):
            if group:
                jobs[key] = job_config(out, cfg, ag, group, a, key)
    if a.dry_run:
        print(json.dumps({"coordinator": cfg, "jobs": jobs}, indent=1))
        return
    if os.path.exists(sock):
        os.unlink(sock)
    daemon = subprocess.Popen([f"{BIN}/gpu-coordinatord", "-c", cfg],
                              stdout=open(os.path.join(out, "daemon.log"), "a"), stderr=subprocess.STDOUT)
    for _ in range(100):
        if os.path.exists(sock):
            break
        time.sleep(0.2)
    t0 = time.time()
    env = login_env(llm=any(not ag.startswith("oracle") for ag in jobs))
    procs = {ag: subprocess.Popen([a.harbor, "run", "-c", path, "-y", "--plugin", "gpucoord_harbor:GpucoordPlugin"],
                                  env=env, cwd=out, stdout=open(os.path.join(out, f"harbor-{ag}.log"), "w"),
                                  stderr=subprocess.STDOUT)
             for ag, path in jobs.items()}
    del env
    rcs = {ag: p.wait() for ag, p in procs.items()}
    t1 = time.time()
    time.sleep(3)
    json.dump({"t0": t0, "t1": t1, "gpu": a.gpu, "rcs": rcs, "jobs": jobs, "agent_timeout": a.agent_timeout,
               "playbook": a.playbook},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    daemon.terminate()
    daemon.wait(15)
    print(f"done in {t1 - t0:.0f}s, harbor exit codes {rcs}")
    # which agent held the GPU when: OUT/timeline.html (also: python -m gpucoord.timeline OUT/coord.db ...)
    tl = subprocess.run([sys.executable, "-m", "gpucoord.timeline", os.path.join(out, "coord.db"),
                         "-o", os.path.join(out, "timeline.html"), "--harbor-jobs", os.path.join(out, "jobs"),
                         "--title", f"GPU sharing: {', '.join(dict.fromkeys(k.split('--')[0] for k in jobs))} on GPU{'s' if len(a.gpu) > 1 else ''} {', '.join(map(str, a.gpu)) or '(none local: rented only)'}"],
                        cwd=ROOT, capture_output=True, text=True)
    print(tl.stdout.strip() or tl.stderr.strip()[-500:])


if __name__ == "__main__":
    main()
