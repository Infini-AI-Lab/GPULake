#!/usr/bin/env python3
"""Host launcher for the studio harness (v2, ~/astra-oc/DESIGN-studio.md): one sandbox per film, the studio daemon
inside it schedules renders, checks and agent tasks.

  studio_run.py start STORY -n NAME [--minutes 3] [--hours 5] [--seed-dir DIR] [--model P/M] [--critic-model P/M]
                [--takes 3] [--max-tasks 6] [--fake]        (launch with output redirected to a file)
  studio_run.py status NAME | board NAME | stop NAME | resume NAME
Layout: shows/NAME/{work/, oc/roles/<role>/opencode/, oc/critic-config/, launch.json}; snapshot in snapshots/studio-NAME.
Keys: OpenRouter key file mounted read-only (never on a command line, never in the environment).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

OC = os.path.dirname(os.path.abspath(__file__))
H = os.path.expanduser("~/astra-native/harness")
IMG = os.environ.get("FILM_IMAGE", "astra-oc:latest")
KEY = os.environ.get("FILM_OPENROUTER_KEY_FILE", os.path.expanduser("~/.openrouter_api_key"))
H3_URL = "http://10.100.0.1:8870"
MEDIA_URL = "http://10.100.0.1:8890"
ROLES = ["director", "set", "plate", "key", "shoot", "pick"]
GPUCTL = [os.path.expanduser("~/gpulake/.venv/bin/gpuctl"), "-c", os.path.expanduser("~/.gpulake/astra/coord.yaml")]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def cname(name):
    return f"studio-{name}"


def start(a):
    show = os.path.join(OC, "shows", a.name)
    if os.path.exists(show):
        sys.exit(f"{show} exists")
    if subprocess.run(["docker", "inspect", cname(a.name)], capture_output=True).returncode == 0:
        sys.exit(f"container {cname(a.name)} exists")
    work = os.path.join(show, "work")
    os.makedirs(work)
    if a.seed_dir:
        for item in ("cast", "bible", "screenplay.md", "story.md"):
            src = os.path.join(a.seed_dir, item)
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(work, item))
            elif os.path.exists(src):
                shutil.copy(src, work)
        segs = os.path.join(a.seed_dir, "segments.json")
        if os.path.exists(segs):     # the plan's lines are the master list when there is no screenplay parse
            d = json.load(open(segs))
            lines = [{"speaker": l.get("speaker", "").lower(), "text": l["text"]}
                     for s in d.get("segments", []) for l in s.get("lines", [])]
            if lines:
                json.dump(lines, open(os.path.join(work, "lines.json"), "w"), indent=1, ensure_ascii=False)
    shutil.copy(a.story, os.path.join(work, "story.md")) if not os.path.exists(os.path.join(work, "story.md")) else None
    # read-only harness snapshot
    snap = os.path.join(OC, "snapshots", f"studio-{a.name}")
    if os.path.exists(snap):
        sh(["chmod", "-R", "u+w", snap]); shutil.rmtree(snap)
    shutil.copytree(H, snap, ignore=shutil.ignore_patterns("*.pre-*", "__pycache__", "addons", "CAST.md"))
    # OpenCode configs: one per role (playbook = common + role), plus the blind critic's
    cfg = os.path.join(show, "oc")
    tmpd = os.path.join(cfg, "tmp")
    os.makedirs(tmpd)
    model = a.model
    sh([sys.executable, os.path.join(OC, "oc_config.py"), "--model", model, "--critic-model", a.critic_model or model,
        "--gpulake-url", "http://127.0.0.1:1", "--out", os.path.join(tmpd, "film.json"),
        "--critic-out", os.path.join(tmpd, "critic.json")])
    film_cfg = json.load(open(os.path.join(tmpd, "film.json")))
    film_cfg.pop("mcp", None)
    film_cfg["compaction"] = {"auto": True}
    common = open(os.path.join(H, "studio", "roles", "common.md")).read()
    for r in ROLES:
        d = os.path.join(cfg, "roles", r, "opencode")
        os.makedirs(d)
        json.dump(film_cfg, open(os.path.join(d, "opencode.json"), "w"), indent=1)
        open(os.path.join(d, "AGENTS.md"), "w").write(common + "\n" + open(os.path.join(H, "studio", "roles", r, "AGENTS.md")).read())
        # the clock: a line under every tool result with the film's and the task's time (OpenCode plugin)
        os.makedirs(os.path.join(d, "plugin"))
        shutil.copy(os.path.join(H, "studio", "roles", "clock.js"), os.path.join(d, "plugin", "clock.js"))
    os.makedirs(os.path.join(cfg, "critic-config", "opencode"))
    shutil.copy(os.path.join(tmpd, "critic.json"), os.path.join(cfg, "critic-config", "opencode", "opencode.json"))
    shutil.rmtree(tmpd)
    keyf = os.path.join(cfg, "openrouter.key")
    if os.path.exists(KEY):
        sh(["install", "-m", "600", KEY, keyf])
    else:
        open(keyf, "w").close(); os.chmod(keyf, 0o600)
    sh(["chmod", "-R", "a-w", snap])
    env = {"FILM_AGENT": "opencode", "FILM_MODEL": model, "FILM_VARIANT": a.variant, "FILM_CRITIC_MODEL": a.critic_model or model,
           "FILM_H3_URL": H3_URL, "FILM_MEDIA_URL": MEDIA_URL, "FILM_DIALOGUE": "1", "FILM_RUN": a.name, "FILM_MODE": "studio",
           "FILM_PLATE_GATE": "0", "FILM_SHOT_GATE": "0",
           "OPENCODE_ENABLE_EXA": "1", "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX": "64000", "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1", "OPENCODE_DISABLE_CLAUDE_CODE": "1",
           "OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS": "1200000",
           "STUDIO_HOURS": str(a.hours), "STUDIO_TARGET_S": str(int(round(a.minutes * 60))), "STUDIO_TAKES": str(a.takes),
           "STUDIO_MAX_TASKS": str(a.max_tasks), "STUDIO_FAKE": "1" if a.fake else "0", "STUDIO_FAKE_AGENT": "1" if a.fake else "0",
           "TZ": "America/New_York", "PATH": "/harness/studio/bin:/harness/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
    # gpulake: GPU jobs (Blender blockout renders) via gpurun; the env file carries the agent's token (never printed)
    for attempt in range(3):     # the coordinator answers a first registration of a new agent with a transient error
        r = subprocess.run(GPUCTL + ["docker-args", "--user", os.environ.get("USER", "zhuominc"), "--agent", a.name,
                                     "--container", cname(a.name)], capture_output=True, text=True)
        if r.returncode == 0:
            break
        time.sleep(3)
    else:
        sys.exit(f"gpuctl docker-args failed: {r.stderr.strip()[-300:]}")
    gl = r.stdout.split()
    cmd = ["docker", "run", "-d", "--init"] + gl + ["--cpus", str(a.cpus), "--memory", "32g",
           "--pids-limit", "4096", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "-v", f"{work}:/work", "-v", f"{snap}:/harness:ro", "-v", f"{os.path.join(cfg, 'roles')}:/home/agent/.studio",
           "-v", f"{os.path.join(cfg, 'critic-config')}:/home/agent/.critic-config",
           "-v", f"{keyf}:/home/agent/.keys/openrouter.key:ro"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [IMG, "sleep", "infinity"]
    sh(cmd, stdout=subprocess.DEVNULL)
    json.dump({"name": a.name, "story": os.path.abspath(a.story), "minutes": a.minutes, "hours": a.hours, "model": model,
               "fake": a.fake, "started": time.time()}, open(os.path.join(show, "launch.json"), "w"), indent=1)
    sh(["docker", "exec", cname(a.name), "bash", "-c", 'mkdir -p ~/.config/gpulake && umask 077 && printf "GPULAKE_URL=%s\\nGPULAKE_TOKEN=%s\\n" "$GPULAKE_URL" "$GPULAKE_TOKEN" > ~/.config/gpulake/env'])
    sh(["docker", "exec", cname(a.name), "studio", "init"])
    run_daemon(a.name)
    print(f"{cname(a.name)} started: {a.minutes} min film, {a.hours} h, {model}{' (FAKE renders + agents)' if a.fake else ''} -> {show}")


def run_daemon(name):
    sh(["docker", "exec", "-d", cname(name), "bash", "-c", "mkdir -p /work/.studio && exec studio daemon >> /work/.studio/daemon.log 2>&1"])


def status(a):
    show = os.path.join(OC, "shows", a.name)
    st = json.load(open(os.path.join(show, "work", "state.json")))
    up = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cname(a.name)], capture_output=True, text=True).stdout.strip()
    el = ((st.get("ended") or time.time()) - st.get("started", time.time())) / 3600
    tasks = st.get("tasks", {})
    print(f"{a.name}: stage {st.get('stage')} {('(' + st['result'] + ')') if st.get('result') else ''}, {el:.2f} h, "
          f"LLM ${st.get('ledger', {}).get('usd', 0):.2f} ({st.get('ledger', {}).get('tokens', 0) / 1e6:.1f} M tok), "
          f"container running={up}")
    jobs = st.get("jobs", {})
    print("renders:", {k: sum(1 for j in jobs.values() if j["status"] == k) for k in ("pending", "submitted", "done", "failed")},
          "| tasks:", len(tasks), "running:", [k for k, v in tasks.items() if v["status"] == "running"])
    if a.board:
        print(open(os.path.join(show, "work", "board.md")).read())


def stop(a):
    sh(["docker", "stop", "-t", "30", cname(a.name)], stdout=subprocess.DEVNULL)
    print("stopped", cname(a.name))


def resume(a):
    sh(["docker", "start", cname(a.name)], stdout=subprocess.DEVNULL)
    run_daemon(a.name)
    print("resumed", cname(a.name))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("start"); x.add_argument("story"); x.add_argument("-n", "--name", required=True)
    x.add_argument("--minutes", type=float, default=3); x.add_argument("--hours", type=float, default=5)
    x.add_argument("--seed-dir"); x.add_argument("--model", default="openrouter/deepseek/deepseek-v4.1-flash-1214")
    x.add_argument("--critic-model"); x.add_argument("--variant", default="high"); x.add_argument("--takes", type=int, default=3)
    x.add_argument("--max-tasks", type=int, default=3); x.add_argument("--cpus", type=int, default=2)
    x.add_argument("--fake", action="store_true"); x.set_defaults(fn=start)
    for c, f in (("status", status), ("board", status), ("stop", stop), ("resume", resume)):
        x = sp.add_parser(c); x.add_argument("name"); x.set_defaults(fn=f, board=(c == "board"))
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
