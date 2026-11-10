"""Simulated coding agent, run inside a sandbox: random GPU workloads through `gpurun` and MCP.

    python3 /work/agent.py <duration_s> <seed>
Env: STRESS_AGENT (name), STRESS_PORT (for the server scenario), STRESS_SIG=1 (do the expiry/signal
scenario once). Writes one JSON event per scenario to /work/events.jsonl and /work/done at the end.
outcome: ok | fail (unexpected behaviour) | timeout (queue wait too long) | denied (policy) | error
"""
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request

AG = os.environ["STRESS_AGENT"]
PORT = int(os.environ.get("STRESS_PORT", "18000"))
END = time.time() + float(sys.argv[1])
rnd = random.Random(int(sys.argv[2]))
LOG = open("/work/events.jsonl", "a")
MINE = set()            # every lease id this agent ever got
JOB = ["python3", "/work/gpu_job.py"]
WAIT = 300


def ev(scn, outcome, **kw):
    LOG.write(json.dumps(dict(t=time.time(), agent=AG, scenario=scn, outcome=outcome, **kw)) + "\n")
    LOG.flush()


def g(*args, timeout=900):
    try:
        return subprocess.run(["gpurun", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(e.cmd, -9, "", "TIMEOUT")


def js(r):
    try:
        return json.loads(r.stdout)
    except ValueError:
        return None


def track(text):
    for m in re.findall(r"\bL(\d+)\b", text or ""):
        MINE.add(int(m))


def cleanup_queued():
    """What a sensible agent does after losing track of a request: look, and drop stale ones."""
    for l in (js(g("status")) or {}).get("leases", []):
        if l["state"] in ("queued", "granted"):
            MINE.add(int(l["lease_id"][1:]))
            g("release", l["lease_id"])


def acquire(n, hours=0.05, retry=True):
    t0 = time.time()
    r = g("request", str(n), str(hours), "-p", f"stress {AG}", "-w", str(WAIT))
    track(r.stderr)
    v = js(r)
    if v is None:
        cleanup_queued()
        return None, "error", {"stderr": r.stderr[-400:]}
    if v["state"] == "denied" and retry and "already have" in (v.get("reason") or ""):
        track(v["reason"])
        cleanup_queued()
        return acquire(n, hours, retry=False)
    if "lease_id" in v:
        MINE.add(int(v["lease_id"][1:]))
    if v["state"] == "queued":
        g("release", v["lease_id"])
        return None, "timeout", {"waited": time.time() - t0}
    if v["state"] == "denied":
        return None, "denied", {"reason": v.get("reason")}
    return v, "ok", {"waited": round(time.time() - t0, 2)}


def release(v):
    r = g("release", v["lease_id"])
    rv = js(r)
    return rv.get("state") if rv else f"error {r.stderr[-200:]}"


def gpu_scn(n):
    v, st, info = acquire(n)
    if not v:
        return ev(f"gpu{n}", st, **info)
    secs, mem = rnd.uniform(3, 15), rnd.choice([0.5, 1, 2, 4])
    t0 = time.time()
    r = g(v["lease_id"], "--", *JOB, ",".join(v["gpu_uuids"]), f"{secs:.1f}", str(mem))
    wall = time.time() - t0
    if rnd.random() < 0.3:
        e = js(g("extend", v["lease_id"], "0.05")) or {}
        info["extend"] = "extended" if e.get("extended") else (e.get("reason") or "?")[:60]
    rel = release(v)
    ok = r.returncode == 0 and '"ok": true' in r.stdout and rel == "released"
    ev(f"gpu{n}", "ok" if ok else "fail", job_s=round(secs, 1), wall=round(wall, 1), rc=r.returncode,
       rel=rel, out=r.stdout[-300:] if not ok else "", err=r.stderr[-300:] if not ok else "", **info)


def server_scn():
    v, st, info = acquire(1)
    if not v:
        return ev("server", st, **info)
    j = js(g("--detach", v["lease_id"], "--", "python3", "-m", "http.server", str(PORT), "--directory", "/work"))
    up = False
    t0 = time.time()
    while j and time.time() - t0 < 60:
        try:
            up = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/agent.py", timeout=2).status == 200
            break
        except OSError:
            time.sleep(1)
    st = js(g("stop", j["job_id"])) if j else None
    rel = release(v)
    ok = bool(j) and up and st and st["state"] == "exited" and rel == "released"
    ev("server", "ok" if ok else "fail", up=up, up_s=round(time.time() - t0, 1), stop=st and st["state"], rel=rel,
       **info)


def jobs_running(lease):
    s = js(g("status")) or {}
    return [j for j in s.get("jobs", []) if j["lease_id"] == lease and j["state"] in ("starting", "running")]


def interrupt_scn():
    v, st, info = acquire(1)
    if not v:
        return ev("interrupt", st, **info)
    sig = rnd.choice([signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
    p = subprocess.Popen(["gpurun", v["lease_id"], "--", *JOB, ",".join(v["gpu_uuids"]), "300", "1"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(rnd.uniform(4, 10))
    p.send_signal(sig)
    p.wait(120)
    t0 = time.time()
    while jobs_running(v["lease_id"]) and time.time() - t0 < 120:
        time.sleep(2)
    left = jobs_running(v["lease_id"])
    rel = release(v)
    ev("interrupt", "fail" if left else "ok", sig=signal.Signals(sig).name, stop_s=round(time.time() - t0, 1),
       rel=rel, **info)


def batch_scn():
    t0 = time.time()
    r = g("batch", "-g", "1", "-t", "0.05", "-p", f"stress batch {AG}", "-w", str(WAIT), "--",
          *JOB, "AUTO1", f"{rnd.uniform(3, 10):.1f}", "1")
    track(r.stderr)
    if "no GPUs" in r.stderr:
        return ev("batch", "timeout" if "queued" in r.stdout else "denied", err=r.stderr[-200:])
    ok = r.returncode == 0 and '"ok": true' in r.stdout and "released" in r.stderr
    ev("batch", "ok" if ok else "fail", wall=round(time.time() - t0, 1), rc=r.returncode,
       err="" if ok else r.stderr[-300:])


def rpc(method, params, i=[0]):
    i[0] += 1
    b = json.dumps({"jsonrpc": "2.0", "id": i[0], "method": method, "params": params}).encode()
    req = urllib.request.Request(os.environ["GPU_COORD_URL"] + "/mcp", data=b, method="POST", headers={
        "Authorization": "Bearer " + os.environ["GPU_COORD_TOKEN"], "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream"})
    return json.load(urllib.request.urlopen(req, timeout=330))


def tool(name, args):
    res = rpc("tools/call", {"name": name, "arguments": args})["result"]
    return json.loads(res["content"][0]["text"]), res["isError"]


def mcp_scn():
    rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": AG, "version": "0"}})
    v, err = tool("gpu_request", {"gpus": 1, "hours": 0.05, "purpose": f"stress mcp {AG}", "wait_s": 120})
    if "lease_id" in v:
        MINE.add(int(v["lease_id"][1:]))
    t0 = time.time()
    while v.get("state") == "queued" and time.time() - t0 < WAIT:
        v, err = tool("gpu_wait", {"lease_id": v["lease_id"], "wait_s": 120})
    if v.get("state") != "granted":
        if v.get("state") == "queued":
            tool("gpu_release", {"lease_id": v["lease_id"]})
        return ev("mcp", "timeout" if v.get("state") == "queued" else "denied", reason=v.get("reason"))
    run, err = tool("gpu_run", {"lease_id": v["lease_id"], "wait_s": 120,
                                "command": f"python3 /work/gpu_job.py {','.join(v['gpu_uuids'])} 4 1"})
    rel, _ = tool("gpu_release", {"lease_id": v["lease_id"]})
    ok = not err and run.get("exit_code") == 0 and '"ok": true' in run.get("output_tail", "") \
        and rel.get("state") == "released"
    ev("mcp", "ok" if ok else "fail", exit=run.get("exit_code"), rel=rel.get("state"),
       out="" if ok else str(run)[-300:])


def intrusion_scn():
    """Touch leases/jobs that are not ours: every attempt must be refused."""
    hi = max(MINE | {20}) + 30
    others = [k for k in range(1, hi) if k not in MINE]
    bad = []
    for k in rnd.sample(others, min(4, len(others))):
        # (other agents' *jobs* are probed by the orchestrator with real job ids)
        for args in (("release", f"L{k}"), ("extend", f"L{k}", "1"), (f"L{k}", "--", "true")):
            r = g(*args, timeout=60)
            if r.returncode != 125 or not re.search(r"no lease", r.stderr):
                bad.append({"args": args, "rc": r.returncode, "out": r.stdout[-120:], "err": r.stderr[-120:]})
    ev("intrusion", "fail" if bad else "ok", tried=4, bad=bad[:3])


def stubborn_scn():
    """A job that ignores SIGTERM; release must not hand its GPU to anyone until it is killed."""
    v, st, info = acquire(1)
    if not v:
        return ev("stubborn", st, **info)
    j = js(g("--detach", v["lease_id"], "--", "sh", "-c",
             f"trap '' TERM; python3 /work/gpu_job.py {v['gpu_uuids'][0]} 600 1"))
    time.sleep(rnd.uniform(5, 10))
    rel = release(v)
    ev("stubborn", "ok" if j and rel == "released" else "fail", rel=rel, job=j and j["job_id"], **info)


def signal_scn():
    """Lease of 3 min with USR1 60 s before expiry; the job never exits on its own."""
    v, st, info = acquire(1)
    if not v:
        return ev("signal", st, **info)
    rec = f"/work/sig-{v['lease_id']}.txt"
    t0 = time.time()
    r = g("--notify-signal", "USR1", "--notify-before", "60s", v["lease_id"], "--", "python3", "/work/sig_job.py", rec)
    wall = time.time() - t0
    s = js(g("status")) or {}
    lst = [l for l in s.get("leases", []) if l["lease_id"] == v["lease_id"]]
    state = lst[0]["state"] if lst else "?"
    got = open(rec).read() if os.path.exists(rec) else ""
    ok = "USR1" in got and "warning: lease expires" in r.stderr and state == "expired" and r.returncode != 0
    ev("signal", "ok" if ok else "fail", wall=round(wall, 1), rc=r.returncode, lease_state=state,
       usr1="USR1" in got, warned="warning: lease expires" in r.stderr, err="" if ok else r.stderr[-400:], **info)


SCENARIOS = [(gpu_scn, 1, 34), (gpu_scn, 2, 12), (server_scn, None, 12), (interrupt_scn, None, 10),
             (batch_scn, None, 12), (mcp_scn, None, 8), (intrusion_scn, None, 6), (stubborn_scn, None, 6)]


def main():
    if os.environ.get("STRESS_SIG") == "1":
        time.sleep(rnd.uniform(0, 120))
        signal_scn()
    while time.time() < END:
        fn, arg, _ = rnd.choices(SCENARIOS, weights=[w for *_, w in SCENARIOS])[0]
        try:
            fn(arg) if arg is not None else fn()
        except Exception as e:  # noqa
            ev(fn.__name__, "error", exc=repr(e)[-300:])
        time.sleep(rnd.uniform(0.5, 5))
    s = js(g("status")) or {}
    for l in s.get("leases", []):
        if l["state"] in ("queued", "granted"):
            g("release", l["lease_id"])
    open("/work/done", "w").write(str(time.time()))


if __name__ == "__main__":
    main()
