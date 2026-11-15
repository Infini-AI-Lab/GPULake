"""Time-sharing experiment: N emulated agents share one GPU through gpucoord under different usage policies.

    python3 experiments/timeshare/run.py --gpu 4 --agents 1,4,8 --policies hold,batch,submit --out DIR

Starts its own coordinator (instance gpucoord-ts, port 17075) whose pool is just --gpu, then for every
(policy, N): N sandbox containers (no GPUs) each run agent_emu.py on its own workload. The same seed gives the
same workloads to every policy, so the policies are compared on identical work. Per run it saves the agents'
events and the coordinator's usage report (gpuctl report) to DIR/<policy>-n<N>/.

--gpu-mode kernel: GPU steps run a real kernel that keeps every SM busy (needs a free GPU; the coordinator
                   waits until other users' processes have left it).
--gpu-mode sleep:  GPU steps hold the leased GPU without touching it (no CUDA context). Scheduling metrics are
                   the same; SM utilization is not measured. Safe on a GPU someone else is using.
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(ROOT, ".venv", "bin")
IMAGE = os.environ.get("TS_IMAGE", "gt-infer:1")   # any image with python3
INSTANCE = os.environ.get("TS_INSTANCE", "gpucoord-ts")   # override to run two experiments at once
PORT = int(os.environ.get("TS_PORT", "17075"))
SOCK = os.path.expanduser(os.environ.get("TS_SOCK", "~/.gpucoord/ts.sock"))


def sh(*a, check=True, **kw):
    r = subprocess.run(a, capture_output=True, text=True, **kw)
    if check and r.returncode != 0:
        raise SystemExit(f"{a[:4]} failed: {r.stderr[-1500:]}")
    return r


def lognormal(rng, mean, sigma):
    return rng.lognormvariate(math.log(mean) - sigma * sigma / 2, sigma)


def workload(seed, agent, a):
    rng = random.Random(f"{seed}-{agent}")
    its = []
    for _ in range(a.iters):
        c = min(max(lognormal(rng, a.cpu_mean, a.sigma), 1.0), 6 * a.cpu_mean)
        g = min(max(lognormal(rng, a.gpu_mean, a.sigma), 1.0), 6 * a.gpu_mean)
        its.append({"prep": round(c * (1 - a.dep_frac), 2), "dep": round(c * a.dep_frac, 2), "gpu": round(g, 2)})
    return {"iterations": its, "gpu_mode": a.gpu_mode}


def write_config(out, a):
    sock = SOCK
    cfg = {
        "server": {"listen": [f"127.0.0.1:{PORT}", f"10.100.0.1:{PORT}"], "public_url": f"http://10.100.0.1:{PORT}",
                   "admin_socket": sock, "db": os.path.join(out, "coord.db"), "log_dir": os.path.join(out, "logs"),
                   "tick": "1s", "sample_every": "1s", "instance": INSTANCE},
        "pool": {"initial": [a.gpu], "settle": "30s", "respect_foreign": a.gpu_mode == "kernel"},
        "runner": {"attach_grace": "15s", "stop_timeout": 10, "shm_size": "1g"},
        "policy": {"min_hours": 0.01, "idle_reclaim": "15m", "claim_deadline": "5m", "expiry_grace": "1m",
                   "defaults": {"max_gpus_per_lease": 1, "max_hours_per_lease": 4, "max_concurrent_gpus": 1,
                                "max_pending_requests": 1, "budgets": [{"gpu_hours": 1000, "window": "8h"}]},
                   "users": {"default": {"max_concurrent_gpus": 64, "budgets": [{"gpu_hours": 1000, "window": "8h"}]}}},
    }
    path = os.path.join(out, "coord.yaml")
    json.dump(cfg, open(path, "w"), indent=1)
    return path, sock


def start_daemon(cfg, sock, out):
    if os.path.exists(sock):
        os.unlink(sock)
    log = open(os.path.join(out, "daemon.log"), "a")
    p = subprocess.Popen([f"{BIN}/gpu-coordinatord", "-c", cfg], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(100):
        if os.path.exists(sock):
            return p
        time.sleep(0.2)
    raise SystemExit("coordinator did not start; see daemon.log")


def gpuctl(cfg, *args):
    return sh(f"{BIN}/gpuctl", "-c", cfg, *args)


def run_one(cfg, out, policy, n, a):
    user = f"{policy}-n{n}"
    d = os.path.join(out, user)
    shutil.rmtree(d, ignore_errors=True)
    names = []
    try:
        for k in range(n):
            ws = os.path.join(d, f"a{k}")
            os.makedirs(ws)
            os.chmod(ws, 0o777)
            json.dump(workload(a.seed, k, a), open(os.path.join(ws, "workload.json"), "w"), indent=1)
            name = f"ts-{INSTANCE}-{user}-a{k}"   # (two experiments may run at once)
            sh("docker", "rm", "-f", name, check=False)
            args = gpuctl(cfg, "docker-args", "--user", user, "--agent", f"a{k}", "--container", name).stdout.split()
            sh("docker", "run", "-d", *args, "-v", f"{ws}:/work", "-v", f"{HERE}:/exp:ro", "-w", "/work",
               "--label", "gpucoord-ts.run=" + user, IMAGE, "sleep", "infinity")
            names.append(name)
        t0 = time.time()
        for k, name in enumerate(names):
            sh("docker", "exec", "-d", name, "sh", "-c",
               f"python3 /exp/agent_emu.py {policy} /work/workload.json > /work/emu.log 2>&1")
        deadline = t0 + a.timeout
        while time.time() < deadline:
            if all(os.path.exists(os.path.join(d, f"a{k}", "done")) for k in range(n)):
                break
            time.sleep(1)
        t1 = time.time()
        time.sleep(2)  # let the coordinator record the last job exits
        rep = json.loads(gpuctl(cfg, "--json", "report", "--from", str(t0), "--to", str(t1), "--user", user).stdout)
        leases = json.loads(sh("curl", "-s", "--unix-socket", SOCK,
                               f"http://x/admin/leases?user={user}").stdout)
        agents = []
        for k in range(n):
            evs = [json.loads(l) for l in open(os.path.join(d, f"a{k}", "events.jsonl"))]
            agents.append({"agent": f"a{k}", "events": evs,
                           "workload": json.load(open(os.path.join(d, f"a{k}", "workload.json")))})
        res = {"policy": policy, "n": n, "t0": t0, "t1": t1, "timed_out": t1 >= deadline, "report": rep,
               "leases": leases, "agents": agents, "params": vars(a)}
        json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
        ok = all(any(e["ev"] == "end" and e.get("ok") for e in ag["events"]) for ag in agents)
        print(f"{user:12s} {t1 - t0:7.0f}s  ok={ok}  held={rep['pool']['held_pct']}%  job={rep['pool']['job_pct']}% "
              f"idle-held={rep['pool']['idle_held_pct']}%  util={rep['pool']['sm_util_mean']}  "
              f"wait mean={rep['pool']['queue_wait_s'].get('mean')}s", flush=True)
        return res
    finally:
        for name in names:
            sh("docker", "rm", "-f", name, check=False)
        gpuctl(cfg, "token", "revoke", "--user", user)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--agents", default="1,4,8")
    ap.add_argument("--policies", default="hold,batch,submit")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--cpu-mean", type=float, default=15, help="mean CPU seconds per iteration")
    ap.add_argument("--gpu-mean", type=float, default=5, help="mean GPU seconds per iteration")
    ap.add_argument("--dep-frac", type=float, default=0.5, help="share of CPU work that needs the last result")
    ap.add_argument("--sigma", type=float, default=0.5, help="lognormal spread of step durations")
    ap.add_argument("--gpu-mode", choices=["kernel", "sleep"], default="kernel")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    cfg, sock = write_config(out, a)
    daemon = start_daemon(cfg, sock, out)
    try:
        for n in [int(x) for x in a.agents.split(",")]:
            for policy in a.policies.split(","):
                run_one(cfg, out, policy, n, a)
    finally:
        daemon.terminate()
        daemon.wait(15)
        for c in sh("docker", "ps", "-aq", "--filter", f"label=gpucoord.instance={INSTANCE}").stdout.split():
            sh("docker", "rm", "-f", c, check=False)


if __name__ == "__main__":
    main()
