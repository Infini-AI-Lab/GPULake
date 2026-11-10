"""Emulated coding agent: alternates CPU work (thinking, editing, compiling) with GPU work (benchmarks, tests),
using gpucoord through `gpurun` exactly as a real agent in a sandbox would. Runs inside the agent's sandbox.

    python3 agent_emu.py POLICY /work/workload.json

Workload: {"iterations": [{"prep": s, "dep": s, "gpu": s}, ...], "gpu_mode": "kernel"|"sleep"}
  prep: CPU work that does not need the previous GPU result (write/compile the next candidate)
  dep:  CPU work that does (read the benchmark result, decide what to change)
  gpu:  GPU work of the iteration's job

Policies (how the agent uses the coordinator):
  hold    request one lease for the whole session up front, run every GPU step on it, release at the end
  batch   one short lease per GPU step (`gpurun batch`), blocking: the agent waits while queued and running
  submit  `gpurun submit` per GPU step, pipelined: while step i is queued/running the agent prepares
          candidate i+1 (prep), then waits for result i and does the dependent work (dep)

Events go to /work/events.jsonl: {"ev": ..., "t": unix time, ...}; /work/done marks the end.
"""
import json
import os
import subprocess
import sys
import time

EV = open("/work/events.jsonl", "a", buffering=1)


def ev(name, **kw):
    EV.write(json.dumps(dict(ev=name, t=time.time(), **kw)) + "\n")


def cpu(seconds, what):
    t0 = time.time()
    time.sleep(seconds)  # the model thinking / editing / compiling: no GPU needed
    ev("cpu", t0=t0, t1=time.time(), what=what)


def gpu_cmd(w, seconds):
    if w["gpu_mode"] == "kernel":
        return ["python3", "/exp/gpu_work.py", "%.3f" % seconds]
    return ["sleep", "%.3f" % seconds]


def gpurun(*args, check=True):
    r = subprocess.run(["gpurun", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        ev("error", args=list(args), rc=r.returncode, err=r.stderr[-2000:], out=r.stdout[-2000:])
        raise SystemExit("gpurun %s failed (%d): %s" % (args[0], r.returncode, r.stderr[-500:]))
    return r


def hours_for(seconds, slack=2.0, floor=60.0):
    return max(seconds * slack, floor) / 3600


def run_hold(w):
    its = w["iterations"]
    est = sum(i["prep"] + i["dep"] + i["gpu"] for i in its)
    t0 = time.time()
    r = gpurun("request", "1", "%.4f" % hours_for(est, slack=1.5), "-p", "whole session", "-w", "86400",
               "--retry-denied")
    lease = json.loads(r.stdout)["lease_id"]
    ev("wait", t0=t0, t1=time.time(), step=-1, kind="lease")
    for k, it in enumerate(its):
        cpu(it["prep"] + it["dep"], "think+edit")
        t0 = time.time()
        gpurun(lease, "--", *gpu_cmd(w, it["gpu"]))
        ev("gpu_step", t0=t0, t1=time.time(), step=k)
    gpurun("release", lease)


def run_batch(w):
    for k, it in enumerate(w["iterations"]):
        cpu(it["prep"] + it["dep"], "think+edit")
        t0 = time.time()
        gpurun("batch", "-g", "1", "-t", "%.4f" % hours_for(it["gpu"]), "-p", "step %d" % k, "-w", "86400",
               "--retry-denied", "--", *gpu_cmd(w, it["gpu"]))
        ev("gpu_step", t0=t0, t1=time.time(), step=k)


def submit(w, k, it):
    t0 = time.time()
    r = gpurun("submit", "-g", "1", "-t", "%.4f" % hours_for(it["gpu"]), "-p", "step %d" % k, "-w", "86400",
               "--retry-denied", "--", *gpu_cmd(w, it["gpu"]))
    j = json.loads(r.stdout)["job_id"]
    ev("submit", t0=t0, t1=time.time(), step=k, job=j)
    return j


def wait(j, k):
    t0 = time.time()
    r = gpurun("job", j, "--wait", "86400", check=False)
    v = json.loads(r.stdout)
    if v.get("exit_code") != 0:
        ev("error", job=j, view=v)
        raise SystemExit("job %s failed: %s" % (j, v))
    ev("wait", t0=t0, t1=time.time(), step=k, job=j)
    return v


def run_submit(w):
    its = w["iterations"]
    cpu(its[0]["prep"] + its[0]["dep"], "think+edit")
    j = submit(w, 0, its[0])
    for k in range(1, len(its)):
        cpu(its[k]["prep"], "prepare next candidate (overlaps the GPU step)")
        wait(j, k - 1)
        cpu(its[k]["dep"], "read result, finish candidate")
        j = submit(w, k, its[k])
    wait(j, len(its) - 1)


def main():
    policy, path = sys.argv[1], sys.argv[2]
    w = json.load(open(path))
    ev("start", policy=policy, iterations=len(w["iterations"]))
    try:
        {"hold": run_hold, "batch": run_batch, "submit": run_submit}[policy](w)
        ev("end", ok=True)
    except SystemExit as e:
        ev("end", ok=False, error=str(e))
        raise
    finally:
        open("/work/done", "w").write("1")


if __name__ == "__main__":
    main()
