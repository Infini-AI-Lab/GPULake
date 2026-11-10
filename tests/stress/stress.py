"""Stress test against a *deployed* gpucoord service.

    .venv/bin/python tests/stress/stress.py -c ~/.gpucoord.yaml --out <dir> \
        [--sandboxes 16 --networks 4 --duration 900 --load-agents 100 --load-iters 30]

Phase A  API load: N host-token agents hammer request/status/release concurrently.
Phase B  N Docker sandboxes (several per bridge network) run tests/stress/agent.py: real PyTorch jobs,
         2-GPU jobs, detached servers, Ctrl-C/SIGKILL, batch, MCP, intrusion attempts, SIGTERM-ignoring
         jobs, and the pre-expiry signal path.
Faults   cross-agent job access, token theft, service restart, daemon SIGKILL (systemd restarts it),
         sandbox killed while holding GPUs.
Monitor  every second: no GPU in two leases; each job container only has its lease's GPUs; no job
         container outlives its lease beyond stop_timeout; no GPU handed over while an old job is alive;
         every process on a pool GPU belongs to the job of the lease holding it (or is foreign).
Final    no leaked leases/containers; per-GPU lease intervals in the ledger never overlap.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import glob
import http.client
import json
import os
import re
import shutil
import socket
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from gpucoord.config import load_config  # noqa: E402

GPUCTL = os.path.join(ROOT, ".venv", "bin", "gpuctl")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sh(*a, check=False, timeout=120):
    return subprocess.run(a, capture_output=True, text=True, check=check, timeout=timeout)


class Admin:
    def __init__(self, sock):
        self.sock = sock

    def call(self, method, path, body=None):
        c = http.client.HTTPConnection("localhost", timeout=30)
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(30)
        s.connect(self.sock)
        c.sock = s
        c.request(method, path, body=json.dumps(body) if body is not None else None,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"null")

    def status(self):
        return self.call("GET", "/admin/status")[1]

    def wait_up(self, timeout=60):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                self.status()
                return time.time() - t0
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("coordinator did not come back")


# ============================================================================ monitor
class Monitor(threading.Thread):
    def __init__(self, admin, pool, stop_timeout, instance):
        super().__init__(daemon=True)
        self.instance = instance
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.handles = {u: pynvml.nvmlDeviceGetHandleByUUID(u) for u in pool}
        self.admin, self.stop_timeout = admin, stop_timeout
        self.stop = threading.Event()
        self.violations, self._vkeys = [], set()
        self.samples, self.down, self.foreign = 0, 0, collections.Counter()
        self.ts = []
        self.linger_first, self.devs = {}, {}
        self.max_linger = 0.0

    def viol(self, kind, key, **kw):
        if (kind, key) not in self._vkeys:
            self._vkeys.add((kind, key))
            self.violations.append(dict(t=time.time(), kind=kind, **kw))
            log(f"VIOLATION {kind} {kw}")

    def run(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except (OSError, RuntimeError, json.JSONDecodeError):
                self.down += 1
            self.stop.wait(1)

    @staticmethod
    def container_of(pid):
        try:
            cg = open(f"/proc/{pid}/cgroup").read()
        except OSError:
            return None
        m = re.search(r"docker-([0-9a-f]{64})\.scope", cg) or re.search(r"/docker/([0-9a-f]{64})", cg)
        return m.group(1) if m else None

    def sample(self):
        st = self.admin.status()
        now = time.time()
        granted = {l["lease_id"]: l for l in st["leases"] if l["state"] == "granted"}
        owner = {}
        for lid, l in granted.items():
            for u in l["gpu_uuids"]:
                if u in owner:
                    self.viol("gpu_in_two_leases", (u, owner[u], lid), gpu=u, leases=[owner[u], lid])
                owner[u] = lid
        ps = sh("docker", "ps", "--no-trunc", "--filter", f"label=gpucoord.instance={self.instance}", "--format",
                '{{.ID}}\t{{.Label "gpucoord.job"}}\t{{.Label "gpucoord.lease"}}').stdout
        jobs = {}
        for line in ps.splitlines():
            cid, jid, lid = line.split("\t")
            lid = "L" + lid
            jobs[cid] = lid
            if cid not in self.devs:
                out = sh("docker", "inspect", "-f", "{{json .HostConfig.DeviceRequests}}", cid).stdout
                try:
                    self.devs[cid] = {d for r in (json.loads(out) or []) for d in (r.get("DeviceIDs") or [])}
                except ValueError:
                    continue
            devs = self.devs[cid]
            if lid in granted:
                if not devs <= set(granted[lid]["gpu_uuids"]):
                    self.viol("job_has_foreign_gpus", cid, job=jid, lease=lid, devs=sorted(devs))
            else:
                first = self.linger_first.setdefault(cid, now)
                self.max_linger = max(self.max_linger, now - first)
                if now - first > self.stop_timeout + 30:
                    self.viol("job_outlived_lease", cid, job=jid, lease=lid, secs=round(now - first))
                for u in devs:
                    if u in owner:
                        self.viol("gpu_handed_over_while_old_job_alive", (cid, u), gpu=u, old=lid, new=owner[u])
        for u, h in self.handles.items():
            try:
                procs = self.nv.nvmlDeviceGetComputeRunningProcesses(h)
            except self.nv.NVMLError:
                continue
            for p in procs:
                cid = self.container_of(p.pid)
                lid = jobs.get(cid) if cid else None
                if lid is None:
                    self.foreign[u] += 1
                    continue
                if owner.get(u) != lid and cid not in self.linger_first:
                    self.viol("process_on_gpu_not_leased_to_it", (cid, u), gpu=u, lease=lid, holder=owner.get(u))
        self.samples += 1
        self.ts.append((now, len(granted), sum(1 for l in st["leases"] if l["state"] == "queued"), len(jobs),
                        len(owner)))


# ============================================================================ phase A: API load
async def load_phase(admin, url, n, iters):
    import aiohttp
    toks = []
    for i in range(n):
        code, r = admin.call("POST", "/admin/tokens", {"user": f"load-{i:03d}", "agent": "load", "host": True})
        assert code == 200, r
        toks.append(r["token"])
    lat, codes, states, errors = collections.defaultdict(list), collections.Counter(), collections.Counter(), []

    async def timed(op, coro):
        t = time.perf_counter()
        r = await coro
        body = await r.json()
        lat[op].append(time.perf_counter() - t)
        codes[(op, r.status)] += 1
        return r.status, body

    async def worker(tok):
        async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {tok}"},
                                         timeout=aiohttp.ClientTimeout(total=120)) as s:
            for _ in range(iters):
                try:
                    code, v = await timed("request", s.post(url + "/v1/leases", json={
                        "gpus": 1, "hours": 0.05, "purpose": "load"}))
                    states[v.get("state")] += 1
                    if code != 200 or "lease_id" not in v:
                        errors.append(v)
                        continue
                    await timed("status", s.get(url + "/v1/status"))
                    await timed("lease", s.get(url + f"/v1/leases/{v['lease_id']}"))
                    code, r = await timed("release", s.post(url + f"/v1/leases/{v['lease_id']}/release"))
                    if code != 200 or r.get("state") not in ("released", "cancelled"):
                        errors.append(r)
                except Exception as e:  # noqa
                    errors.append(repr(e))

    t0 = time.time()
    await asyncio.gather(*[worker(t) for t in toks])
    wall = time.time() - t0
    st = admin.status()
    leaked = [l for l in st["leases"] if l["agent"].startswith("load-")]
    for i in range(n):
        admin.call("POST", "/admin/tokens/revoke", {"user": f"load-{i:03d}"})
    total = sum(len(v) for v in lat.values())
    pct = {op: {"n": len(v), "p50_ms": round(1000 * statistics.median(v), 1),
                "p95_ms": round(1000 * sorted(v)[int(0.95 * len(v)) - 1], 1),
                "p99_ms": round(1000 * sorted(v)[int(0.99 * len(v)) - 1], 1),
                "max_ms": round(1000 * max(v), 1)} for op, v in lat.items()}
    return {"agents": n, "iters": iters, "requests": total, "wall_s": round(wall, 1),
            "rps": round(total / wall, 1), "latency": pct,
            "http_codes": {f"{op} {c}": k for (op, c), k in codes.items()}, "lease_states": dict(states),
            "errors": errors[:10], "n_errors": len(errors), "leaked_leases": len(leaked)}


# ============================================================================ phase B helpers
def start_sandboxes(cfg_path, n, nets, image, base, duration, prefix, light):
    names = []
    for k in range(nets):
        sh("docker", "network", "rm", f"{prefix}-net-{k}")
        sh("docker", "network", "create", f"{prefix}-net-{k}", check=True)
    for i in range(n):
        name, user, agent = f"{prefix}-sb-{i:02d}", f"{prefix}-{i:02d}", f"sb-{i:02d}"
        ws = os.path.join(base, name)
        os.makedirs(ws, exist_ok=True)
        os.chmod(ws, 0o777)
        for f in ("agent.py", "gpu_job.py", "sig_job.py"):
            shutil.copy(os.path.join(HERE, f), ws)
        sh("docker", "rm", "-f", name)
        args = sh(GPUCTL, "-c", cfg_path, "docker-args", "--user", user, "--agent", agent, "--container", name,
                  check=True).stdout.split()
        sh("docker", "run", "-d", *args, "--network", f"{prefix}-net-{i % nets}", "-v", f"{ws}:/work", "-w", "/work",
           "-e", f"STRESS_LIGHT={int(light)}", "-e", f"STRESS_AGENT={agent}", "-e", f"STRESS_PORT={18000 + i}", "-e", f"STRESS_SIG={int(i < 2)}",
           "--entrypoint", "sleep", image, "infinity", check=True)
        names.append(name)
    for i, name in enumerate(names):
        sh("docker", "exec", "-d", name, "python3", "/work/agent.py", str(duration), str(1000 + i), check=True)
    return names


def cleanup(cfg_path, names, nets, prefix):
    for name in names:
        sh("docker", "rm", "-f", name)
    for k in range(nets):
        sh("docker", "network", "rm", f"{prefix}-net-{k}")
    for i in range(len(names)):
        sh(GPUCTL, "-c", cfg_path, "token", "revoke", "--user", f"{prefix}-{i:02d}")


def ex(name, *cmd, env=None, timeout=120):
    e = [x for k, v in (env or {}).items() for x in ("-e", f"{k}={v}")]
    return sh("docker", "exec", *e, name, *cmd, timeout=timeout)


# ============================================================================ faults
def fault_cross_agent_jobs(admin, names, prefix):
    st = admin.status()
    agent_of = {l["lease_id"]: l["agent"] for l in st["leases"]}
    for j in st["jobs"]:
        a = agent_of.get(j["lease_id"], "")
        m = re.match(prefix + r"-(\d+)/", a)
        if not m:
            continue
        thief = names[(int(m.group(1)) + 1) % len(names)]
        res = {}
        for args in (("stop", j["job_id"]), ("logs", j["job_id"]), ("release", j["lease_id"])):
            r = ex(thief, "gpurun", *args)
            res[" ".join(args)] = (r.returncode, r.stderr.strip()[-80:])
        ok = all(rc == 125 and re.search(r"no (job|lease)", e) for rc, e in res.values())
        return {"victim_job": j["job_id"], "victim": a, "thief": thief, "ok": ok, "results": res}
    return {"skipped": "no running job at the time"}


def fault_token_theft(cfg, names, prefix, url):
    env_dir = os.path.join(os.path.dirname(cfg["server"]["db"]), "env")
    tok = re.search(r"GPU_COORD_TOKEN=(\S+)", open(os.path.join(env_dir, f"{prefix}-00--sb-00.env")).read()).group(1)
    r = ex(names[1], "gpurun", "status", env={"GPU_COORD_TOKEN": tok})
    other_sandbox = r.returncode == 125 and "bound to container" in r.stderr
    req = urllib.request.Request(url + "/v1/status", headers={"Authorization": f"Bearer {tok}"})
    try:
        urllib.request.urlopen(req, timeout=10)
        host = False
    except urllib.error.HTTPError as e:
        host = e.code == 403 and "belongs to a sandbox" in e.read().decode()
    return {"from_other_sandbox_rejected": other_sandbox, "from_host_rejected": host, "ok": other_sandbox and host,
            "detail": r.stderr.strip()[-120:]}


def fault_restart(admin, service, kill9=False):
    t0 = time.time()
    if kill9:
        sh("systemctl", "--user", "kill", "-s", "SIGKILL", service)
        time.sleep(1)
    else:
        sh("systemctl", "--user", "restart", service, check=True)
    up = admin.wait_up(60)
    active = sh("systemctl", "--user", "is-active", service).stdout.strip()
    return {"kind": "SIGKILL (systemd restart)" if kill9 else "systemctl restart", "back_after_s": round(
        time.time() - t0, 1), "active": active, "ok": active == "active"}


def fault_kill_sandbox(admin, names, prefix, instance):
    st = admin.status()
    holders = [l for l in st["leases"] if l["state"] == "granted" and l["agent"].startswith(prefix + "-")]
    with_jobs = {j["lease_id"] for j in st["jobs"]}
    holders.sort(key=lambda l: l["lease_id"] not in with_jobs)
    if not holders:
        return {"skipped": "no sandbox held a lease"}
    l = holders[0]
    idx = int(re.match(prefix + r"-(\d+)/", l["agent"]).group(1))
    name = names[idx]
    t0 = time.time()
    sh("docker", "rm", "-f", name)
    cleared = None
    while time.time() - t0 < 120:
        st = admin.status()
        open_ = [x for x in st["leases"] if x["agent"] == l["agent"]]
        jobs = sh("docker", "ps", "-q", "--filter", f"label=gpucoord.lease={l['lease_id'][1:]}",
                  "--filter", f"label=gpucoord.instance={instance}").stdout.split()
        if not open_ and not jobs:
            cleared = time.time() - t0
            break
        time.sleep(1)
    return {"sandbox": name, "lease": l["lease_id"], "had_job": l["lease_id"] in with_jobs,
            "cleared_after_s": cleared and round(cleared, 1), "ok": cleared is not None}


# ============================================================================ final checks
def ledger_check(db, since, pool):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT id,user,agent,gpus,gpu_uuids,assigned,granted,ended,state,end_reason FROM leases "
        "WHERE created >= ? AND assigned IS NOT NULL", (since,))]
    now = time.time()
    per = collections.defaultdict(list)
    for r in rows:
        for u in json.loads(r["gpu_uuids"]):
            per[u].append((r["assigned"], r["ended"] or now, r["id"]))
    overlaps = []
    for u, iv in per.items():
        iv.sort()
        for a, b in zip(iv, iv[1:]):
            if b[0] < a[1] - 1e-6:
                overlaps.append({"gpu": u, "a": f"L{a[2]}", "b": f"L{b[2]}", "overlap_s": round(a[1] - b[0], 3)})
    charged = sum(r["gpus"] * ((r["ended"] or now) - r["granted"]) for r in rows if r["granted"]) / 3600
    held = sum(e - s for iv in per.values() for s, e, _ in iv) / 3600
    states = collections.Counter(r["state"] for r in rows)
    reasons = collections.Counter(r["end_reason"] for r in rows)
    return {"leases_with_gpus": len(rows), "states": dict(states), "end_reasons": dict(reasons.most_common(8)),
            "interval_overlaps": overlaps[:10], "n_overlaps": len(overlaps),
            "charged_gpu_h": round(charged, 3), "held_gpu_h": round(held, 3),
            "wall_gpu_h_capacity": round(len(pool) * (now - since) / 3600, 3)}


def summarize_events(base):
    evs = []
    for f in glob.glob(os.path.join(base, "*", "events.jsonl")):
        evs += [json.loads(line) for line in open(f) if line.strip()]
    by = collections.defaultdict(collections.Counter)
    for e in evs:
        by[e["scenario"]][e["outcome"]] += 1
    waits = sorted(e["waited"] for e in evs if "waited" in e and e["outcome"] == "ok")
    fails = [e for e in evs if e["outcome"] in ("fail", "error")]
    q = (lambda p: round(waits[min(len(waits) - 1, int(p * len(waits)))], 1)) if waits else (lambda p: None)
    return {"events": len(evs), "by_scenario": {k: dict(v) for k, v in sorted(by.items())},
            "queue_wait_s": {"n": len(waits), "p50": q(0.5), "p90": q(0.9), "max": waits[-1] if waits else None},
            "failures": fails}


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default=os.path.expanduser("~/.gpucoord.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--image", default="serving-env/task:074b8f6eb9286f23")
    ap.add_argument("--sandboxes", type=int, default=16)
    ap.add_argument("--networks", type=int, default=4)
    ap.add_argument("--duration", type=int, default=900)
    ap.add_argument("--load-agents", type=int, default=100)
    ap.add_argument("--load-iters", type=int, default=30)
    ap.add_argument("--no-faults", action="store_true")
    ap.add_argument("--prefix", default="stress", help="names of sandboxes/networks/users")
    ap.add_argument("--service", default="gpucoord", help="systemd --user unit to restart/kill")
    ap.add_argument("--daemon-log", default=os.path.expanduser("~/.gpucoord/daemon.log"))
    ap.add_argument("--light", action="store_true", help="jobs only run nvidia-smi + sleep (no CUDA)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = load_config(a.config)
    admin = Admin(cfg["server"]["admin_socket"])
    url = "http://" + cfg["server"]["listen"][0]
    P = a.prefix
    st = admin.status()
    pool = [g["uuid"] for g in st["gpus"] if g["pool"] == "active"]
    log(f"pool: {[g['index'] for g in st['gpus'] if g['pool'] == 'active']}")
    report = {"started": time.strftime("%F %T"), "args": vars(a)}
    t_start = time.time()
    daemon_log = a.daemon_log
    log_off = os.path.getsize(daemon_log) if os.path.exists(daemon_log) else 0

    mon = Monitor(admin, pool, float(cfg["runner"]["stop_timeout"]), cfg["server"]["instance"])
    mon.start()

    log(f"phase A: {a.load_agents} host agents x {a.load_iters} cycles")
    report["load"] = asyncio.run(load_phase(admin, url, a.load_agents, a.load_iters))
    log(f"phase A: {json.dumps({k: report['load'][k] for k in ('requests', 'rps', 'n_errors', 'leaked_leases')})}")

    base = os.path.join(a.out, "ws")
    log(f"phase B: {a.sandboxes} sandboxes on {a.networks} networks for {a.duration}s")
    t_b = time.time()
    names = start_sandboxes(a.config, a.sandboxes, a.networks, a.image, base, a.duration, P, a.light)
    faults, killed = [], set()
    schedule = [(120, "cross_agent_jobs"), (180, "token_theft"), (300, "restart"), (480, "kill_sandbox"),
                (660, "kill9_daemon"), (720, "cross_agent_jobs")]
    if a.no_faults:
        schedule = []
    try:
        for at, kind in schedule:
            while time.time() - t_b < at:
                time.sleep(1)
            log(f"fault: {kind}")
            if kind == "cross_agent_jobs":
                r = fault_cross_agent_jobs(admin, [n for n in names if n not in killed], P)
            elif kind == "token_theft":
                r = fault_token_theft(cfg, names, P, url)
            elif kind == "restart":
                r = fault_restart(admin, a.service)
            elif kind == "kill9_daemon":
                r = fault_restart(admin, a.service, kill9=True)
            else:
                r = fault_kill_sandbox(admin, names, P, cfg["server"]["instance"])
                if r.get("sandbox"):
                    killed.add(r["sandbox"])
            r["fault"], r["at_s"] = kind, round(time.time() - t_b)
            log(f"  -> {r}")
            faults.append(r)
        deadline = t_b + a.duration + 900
        while time.time() < deadline:
            done = [n for n in names if n in killed or os.path.exists(os.path.join(base, n, "done"))]
            if len(done) == len(names):
                break
            time.sleep(10)
        report["agents_unfinished"] = [n for n in names if n not in killed
                                       and not os.path.exists(os.path.join(base, n, "done"))]
        time.sleep(40)  # let stop_timeout-bound containers die
    finally:
        mon.stop.set()
        mon.join(10)
        report["faults"] = faults
        report["agents"] = summarize_events(base)
        st = admin.status()
        report["after"] = {"open_stress_leases": [l for l in st["leases"] if l["agent"].startswith(P + "-")],
                           "job_containers": sh("docker", "ps", "-aq", "--filter",
                                                f"label=gpucoord.instance={cfg['server']['instance']}").stdout.split(),
                           "summary": st["summary"]}
        report["ledger"] = ledger_check(cfg["server"]["db"], t_start, pool)
        report["monitor"] = {"samples": mon.samples, "down_samples": mon.down, "violations": mon.violations,
                             "max_job_linger_s": round(mon.max_linger, 1), "foreign_samples": dict(mon.foreign),
                             "both_gpus_busy_frac": round(sum(1 for *_, h in mon.ts if h == len(pool))
                                                          / max(1, len(mon.ts)), 3),
                             "peak_queued": max((q for _, _, q, _, _ in mon.ts), default=0),
                             "peak_running_jobs": max((j for _, _, _, j, _ in mon.ts), default=0)}
        with open(daemon_log) as f:
            f.seek(log_off)
            lines = f.read().splitlines()
        report["daemon_log"] = {"lines": len(lines),
                                "errors": [l for l in lines if " ERROR " in l or "Traceback" in l][:20]}
        cleanup(a.config, names, a.networks, P)
        report["wall_s"] = round(time.time() - t_start)
        json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1, default=str)
        log(f"report: {os.path.join(a.out, 'report.json')}")


if __name__ == "__main__":
    main()
