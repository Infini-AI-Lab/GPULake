#!/usr/bin/env python3
"""Host companion of a film sandbox, while it runs: keeps the Codex login in step with ~/.codex/auth.json (newer
last_refresh wins, both ways), and copies every critic review the moment it appears to RUN/critic-log/ (first copy
kept), so the record of what the critic said lives outside the sandbox; stops the sandbox if the disk is nearly full
(below FILM_MIN_FREE_GB, default 4) and resumes it, with the clock moved by the pause, once FILM_RESUME_FREE_GB (default
15) are free again; and stops any sandbox process that keeps more than FILM_CPU_MAX_CORES (2.5) cores busy for
FILM_CPU_WINDOW_S (180 s; ffmpeg FILM_CPU_FFMPEG_S, 1200 s): heavy compute belongs on GPUs, the CPUs are shared by the
whole cluster. Each stop is recorded in work/.film/cpu-killed.jsonl, which film gate reports until the agent deletes it.
   python3 host.py RUN CONTAINER"""
import glob, json, os, shutil, subprocess, sys, time
sys.path.insert(0, "/home/zhuominc/vimax-trial/director/host")
import codex_credsync  # noqa: E402

run, cname = sys.argv[1], sys.argv[2]
log = os.path.join(run, "critic-log")
os.makedirs(log, exist_ok=True)
k = 0
paused_at = None            # set while the disk guard holds the sandbox stopped
HERE = os.path.dirname(os.path.abspath(__file__))


CPU_MAX = float(os.environ.get("FILM_CPU_MAX_CORES", "2.5"))
CPU_WIN = float(os.environ.get("FILM_CPU_WINDOW_S", "180"))
CPU_WIN_FFMPEG = float(os.environ.get("FILM_CPU_FFMPEG_S", "1200"))
CPU_EXEMPT = {"opencode", "node", "bun", "codex", "tini", "docker-init", "sleep"}   # the agent and its critics: API calls
cpu_hist = {}               # pid -> [(t, cpu_seconds)], sampled every ~15 s
grp_first = {}              # process group -> first seen


def _cpu_s(t):
    """ps TIME ([[dd-]hh:]mm:ss) -> seconds"""
    d, _, t = t.rpartition("-")
    parts = [int(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return (int(d) if d else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def cpu_watch():
    """CPU per process group (a command and all its children and threads), so splitting work over processes counts"""
    r = subprocess.run(["docker", "exec", cname, "ps", "-eo", "pid=,pgid=,time=,comm=,args="], capture_output=True, text=True)
    if r.returncode:
        return
    now, procs = time.time(), {}
    for line in r.stdout.splitlines():
        f = line.split(None, 4)
        if len(f) < 4:
            continue
        pid, pgid, cpu, comm = int(f[0]), int(f[1]), _cpu_s(f[2]), f[3]
        procs[pid] = (pgid, cpu, comm, f[4] if len(f) > 4 else comm)
        cpu_hist.setdefault(pid, []).append((now, cpu))
    groups = {}
    for pid, (pgid, cpu, comm, args) in procs.items():
        if comm in CPU_EXEMPT or pid == 1:
            continue
        groups.setdefault(pgid, []).append(pid)
        grp_first.setdefault(pgid, now)
    for pgid, pids in groups.items():
        win = CPU_WIN_FFMPEG if any(procs[p][2] == "ffmpeg" for p in pids) else CPU_WIN
        if now - grp_first[pgid] < win:
            continue
        used = 0.0
        for p in pids:                       # CPU each member spent in the last `win` seconds
            h = cpu_hist[p]
            base = [c for t, c in h if now - t >= win]
            used += procs[p][1] - (base[-1] if base else 0)
        cores = used / win
        if cores <= CPU_MAX:
            continue
        lead = pgid if pgid in procs else pids[0]
        comm, args = procs[lead][2], procs[lead][3]
        subprocess.run(["docker", "exec", cname, "kill", "-TERM", "--", f"-{pgid}", *map(str, pids)], capture_output=True)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "program": comm, "processes": len(pids), "command": args[:400],
               "cores": round(cores, 1), "over_s": int(win),
               "rule": "no heavy compute on CPUs: run it on a GPU (see 'Hard rule' at the top of AGENTS.md)"}
        with open(os.path.join(run, "work", ".film", "cpu-killed.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(time.strftime("%H:%M:%S"), f"CPU WATCHDOG: stopped {comm} ({len(pids)} processes, {cores:.1f} cores for "
              f"{int(win)} s): {args[:160]}", flush=True)
        subprocess.Popen(["bash", "-c", f"sleep 10; docker exec {cname} kill -KILL -- -{pgid} {' '.join(map(str, pids))} 2>/dev/null"],
                         start_new_session=True)
        grp_first.pop(pgid, None)
    for pid in list(cpu_hist):
        if pid not in procs:
            del cpu_hist[pid]
        else:
            h = cpu_hist[pid]
            keep = [x for x in h if now - x[0] < max(CPU_WIN, CPU_WIN_FFMPEG) + 60]
            cpu_hist[pid] = keep or h[-1:]
    for g in list(grp_first):
        if g not in groups:
            del grp_first[g]


def resume_after_disk_pause():
    lost = int(time.time() - paused_at)
    st = os.path.join(run, "work", ".film", "start")
    start = float(open(st).read()) + lost
    open(st, "w").write(f"{int(start)}\n")
    env = subprocess.run(["docker", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", cname],
                         capture_output=True, text=True).stdout
    hours = float(next((l.split("=", 1)[1] for l in env.splitlines() if l.startswith("FILM_HOURS=")), "8"))
    dl = time.strftime("%b %d %H:%M %Z", time.localtime(start + hours * 3600))
    note = (f"the run was paused for {lost // 60} minutes because the shared disk was nearly full (nothing you did; your "
            f"work on disk is intact, GPU leases were released). The pause did not cost you time: your deadline is now {dl}. "
            f"The disk is shared and tight: keep /work lean, delete frame sequences once encoded and takes you rejected.")
    print(time.strftime("%H:%M:%S"), f"DISK GUARD: resuming {cname} after {lost // 60} min", flush=True)
    launcher = os.environ.get("FILM_LAUNCHER") or os.path.join(HERE, "film.sh")   # film-oc.sh for OpenCode runs
    r = subprocess.run(["bash", launcher, "-n", os.path.basename(run.rstrip("/")), "-c"],
                       env={**os.environ, "FILM_NOTE": note}, capture_output=True, text=True)
    print(time.strftime("%H:%M:%S"), "film.sh:", (r.stdout + r.stderr).strip()[-300:], flush=True)


while True:
    alive = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", cname], capture_output=True,
                           text=True).stdout.strip() == "true"
    for f in glob.glob(os.path.join(run, "work", "review", "critic-*.json")):
        dst = os.path.join(log, os.path.basename(f))
        if not os.path.exists(dst):
            try:
                json.load(open(f))
                shutil.copy(f, dst)
                print(time.strftime("%H:%M:%S"), "critic review", os.path.basename(f), flush=True)
            except Exception:
                pass
    if k % 10 == 0 or not alive:
        for auth in (os.path.join(run, "codex-home", "auth.json"), os.path.join(run, "work", ".film", "critic-home", "auth.json")):
            try:
                d = codex_credsync.sync(auth) if os.path.exists(auth) else None
                if d:
                    print(time.strftime("%H:%M:%S"), "login refreshed:", d, os.path.basename(os.path.dirname(auth)), flush=True)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "login sync error:", type(e).__name__, flush=True)
    # disk guard (the disk is shared): stop the sandbox before /home fills up; resume later with film.sh -n NAME -c
    if alive and paused_at is None and k % 20 == 0:
        free_gb = shutil.disk_usage(run).free / 1e9
        if free_gb < float(os.environ.get("FILM_MIN_FREE_GB", "4")):
            print(time.strftime("%H:%M:%S"), f"DISK GUARD: only {free_gb:.1f} GB free on {run}: stopping {cname}", flush=True)
            paused_at = time.time()
            subprocess.run(["docker", "exec", cname, "bash", "-lc", "gpurun release --all"], capture_output=True)
            subprocess.run(["docker", "stop", "-t", "30", cname], capture_output=True)
            open(os.path.join(run, "logs", "DISK_GUARD"), "w").write(f"{time.ctime()}: {free_gb:.1f} GB free; paused at {int(paused_at)}\n")
    elif paused_at is not None and k % 20 == 0:
        if shutil.disk_usage(run).free / 1e9 >= float(os.environ.get("FILM_RESUME_FREE_GB", "15")):
            resume_after_disk_pause()
            paused_at = None
            k = 0
    if alive and paused_at is None and k % 5 == 0:
        try:
            cpu_watch()
        except Exception as e:
            print(time.strftime("%H:%M:%S"), "cpu watch error:", type(e).__name__, e, flush=True)
    if not alive and paused_at is None and k > 20:
        break
    k += 1
    time.sleep(3)
