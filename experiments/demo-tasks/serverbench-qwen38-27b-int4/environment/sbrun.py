#!/usr/bin/env python3
"""Cold-start a tree's serve.sh and run ServerBench's in-container full-test stages against it.

The stages and the pass rule are ServerBench's (serverbench/harness/lifecycle/full_test.py): refuse a busy card,
cold-start `bash serve.sh` (900 s to GET /health), the protocol and near-maximum-context probes
(`--check-protocol-context`), an AgentX replay of N seconds at the tree's concurrency.json (`--measure-only`),
the probes again, then judge: probes before and after, the EOS gate's stop rule, the replay gate, the window
completed, the objective measured, >= 1 completed request per minute, no fault in the server log.

Shipped twice, identical: in the image (`full-test`, for the agent's GPU jobs) and with the grader.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def _task() -> str:
    """The ServerBench task: $SERVERBENCH_TASK, else the one task under $SERVERBENCH_TASK_CONTEXT."""
    if os.environ.get("SERVERBENCH_TASK"):
        return os.environ["SERVERBENCH_TASK"]
    ctx = Path(os.environ.get("SERVERBENCH_TASK_CONTEXT", "/app/task_context"))
    names = sorted(d.name for d in ctx.iterdir() if (d / "contract.yaml").is_file()) if ctx.is_dir() else []
    if len(names) != 1:
        raise SystemExit(f"cannot tell the ServerBench task: {names or 'none'} under {ctx}")
    return names[0]


TASK = _task()
READY_TIMEOUT_S = 900          # the verdict's readiness limit
BUSY_CARD_MIB = 3072
CLIENT_DISCONNECT = ("BrokenPipeError", "ConnectionResetError", "ConnectionAbortedError", "CancelledError",
                     "ClientDisconnect")
# Run inside the evaluator's directory; with --final the workload seed is drawn from the verdict's (odd) space.
_SCENARIO = ("import sys; import final_verdict.tasks._agentx_mvp as m\n"
             "if sys.argv[1] == 'final': m.development_seed = m.final_seed\n"
             "from final_verdict.scenario import main; raise SystemExit(main(sys.argv[2:]))")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return max((int(x) for x in out if x.isdigit()), default=0)


def healthy(port) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


class Server:
    def __init__(self, src: Path, port: int, logfile: Path):
        self.port = port
        self.logf = open(logfile, "w")
        env = {**os.environ, "APP_DIR": str(src), "PORT": str(port)}
        self.proc = subprocess.Popen(["bash", "serve.sh"], cwd=src, env=env, stdout=self.logf,
                                     stderr=subprocess.STDOUT, start_new_session=True)

    def wait_ready(self, timeout=READY_TIMEOUT_S) -> str:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if healthy(self.port):
                return ""
            if self.proc.poll() is not None:
                return f"serve.sh exited (code {self.proc.returncode}) before readiness"
            time.sleep(1)
        return f"not ready after {timeout} s"

    def stop(self):
        for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 2)):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            time.sleep(wait)
        self.logf.close()


def scenario(tests: Path, args: list[str], logfile: Path, final=False) -> int:
    with open(logfile, "w") as f:
        return subprocess.run([sys.executable, "-c", _SCENARIO, "final" if final else "dev", TASK, "--target",
                               "candidate", "--model-dir", os.environ.get("MODEL_PATH", "/models/target"), *args],
                              cwd=tests, stdout=f, stderr=subprocess.STDOUT).returncode


def eos_gate(stage: Path) -> dict:
    try:
        return json.loads((stage / "agentx" / "candidate" / "eos-check.json").read_text())
    except (OSError, ValueError):
        return {}


def server_log_faults(text: str) -> list[str]:
    faults, lines = [], text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Traceback (most recent call last)"):
            end = next((x.strip() for x in lines[i + 1:] if x and not x.startswith((" ", "\t"))
                        and not x.startswith("Traceback")), "")
            if end and not any(n in end for n in CLIENT_DISCONNECT):
                faults.append(end[:200])
        elif "CUDA out of memory" in line or "OutOfMemoryError" in line:
            faults.append(line.strip()[:200])
    return list(dict.fromkeys(faults))


def run(src: Path, ev: Path, *, tests: Path, duration: int, port: int, final=False, concurrency=None,
        keep_server=False):
    """The report, and (keep_server) the still-running Server for further checks, else None."""
    ev.mkdir(parents=True, exist_ok=True)
    report = {"schema": "gpulake.serverbench_full_test/1", "task": TASK, "source": str(src),
              "window_seconds": duration, "final_seed_space": final, "status": "failed"}
    used = gpu_used_mib()
    if used > BUSY_CARD_MIB:
        report["why"] = (f"GPU_BUSY: the card already holds {used} MiB before the cold start; "
                         "stop your own server first")
        return report, None
    log(f"cold start: bash {src}/serve.sh on port {port}")
    t0 = time.time()
    server = Server(src, port, ev / "candidate.serverlog.txt")
    why = server.wait_ready()
    report["ready_s"] = round(time.time() - t0, 1)
    if why:
        server.stop()
        report["why"] = why + "; see candidate.serverlog.txt"
        return report, None
    log(f"ready after {report['ready_s']} s; protocol and context probes")
    ep = ["--endpoint", f"127.0.0.1:{port}"]
    prc = scenario(tests, [*ep, "--run-dir", str(ev / "protocol"), "--check-protocol-context"], ev / "protocol.log")
    log(f"probes rc={prc}; AgentX replay, {duration} s")
    extra = ["--concurrency", str(concurrency)] if concurrency else []
    mrc = scenario(tests, [*ep, "--run-dir", str(ev), "--measure-only", "--duration", str(duration),
                           "--candidate-snapshot", str(src), *extra], ev / "measure.log", final=final)
    log(f"replay rc={mrc}; probes after the window")
    arc = scenario(tests, [*ep, "--run-dir", str(ev / "protocol-after"), "--check-protocol-context"],
                   ev / "protocol-after.log")
    if not keep_server:
        server.stop()
        server = None
    try:
        evidence = json.loads((ev / "development-evidence.json").read_text())
    except (OSError, ValueError):
        evidence = {}
    eos, eos_after = eos_gate(ev / "protocol"), eos_gate(ev / "protocol-after")
    protocol_ok, after_ok = prc in (0, 4), arc in (0, 4)
    att = evidence.get("request_attainment") or {}
    problems = []
    if "request_count" in att:
        done = int(att["request_count"]) - int(att.get("error_request_count") or 0) - \
            int(att.get("cancelled_request_count") or 0)
        if done < max(1, duration // 60):
            problems.append(f"only {done} profiling request(s) completed in the {duration} s window")
    faults = server_log_faults((ev / "candidate.serverlog.txt").read_text("utf-8", errors="replace"))
    if faults:
        problems.append(f"the server log records {len(faults)} fault(s), first: {faults[0]}")
    complete = bool(evidence.get("full_window_complete"))
    replay_ok = evidence.get("replay_fidelity_holds") is True
    measured = evidence.get("objective_value") is not None
    whys = [r for bad, r in (
        (not evidence, "the replay wrote no development-evidence.json: see measure.log"),
        (not protocol_ok, "the protocol/context probes failed: see protocol.log"),
        (eos.get("holds") is False or prc == 4, (eos.get("why") or "the EOS gate failed") + ": see protocol.log"),
        (eos.get("holds") is not False and eos_after.get("holds") is False,
         (eos_after.get("why") or "the EOS gate failed") + " after the window"),
        (not after_ok, "the protocol probes failed after the window: see protocol-after.log"),
        (bool(evidence) and not replay_ok, "the replay gate failed: see measure.log"),
        (bool(evidence) and not complete, "the replay did not complete: "
         + str(evidence.get("incomplete_why") or "see measure.log")),
        (complete and replay_ok and not measured, "dollars_per_dollar could not be computed: "
         + str(evidence.get("request_scoring_why") or "see measure.log")),
    ) if bad] + problems
    report.update(
        protocol_rc=prc, measure_rc=mrc, protocol_after_rc=arc, complete=complete,
        protocol_context_holds=protocol_ok, protocol_after_window_holds=after_ok,
        eos_gate_holds=eos.get("holds"), eos_gate_after_window_holds=eos_after.get("holds"),
        server_log_faults=faults, replay_fidelity_holds=evidence.get("replay_fidelity_holds"),
        offered_concurrency=evidence.get("offered_concurrency") or concurrency,
        random_seed=evidence.get("random_seed"),
        dollars_per_dollar=evidence.get("objective_value"),
        gross_dollars_per_dollar=evidence.get("gross_dollars_per_dollar"),
        request_multiplier=evidence.get("request_multiplier"), request_attainment=att or None,
        billable_value_usd=evidence.get("billable_value_usd"),
        billing_gpu_cost_usd=evidence.get("billing_gpu_cost_usd"),
        status="passed" if not whys else "failed", why="; ".join(whys))
    return report, server


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="full-test", description=(
        "ServerBench's ./full-test: cold-start a frozen copy of /app's serve.sh on this GPU, run the protocol and "
        "context probes, an AgentX replay of --duration seconds at /app/concurrency.json on a fresh development "
        "seed, the probes again, and report the replay gate, the EOS gate's stop rule, the request scores and "
        "dollars_per_dollar (not the correctness gate). Run it as a GPU job: "
        "gpurun submit -t 45m -- full-test --duration 900"))
    ap.add_argument("--duration", type=int, default=1800, help="300-1800 s (the verdict: 1800)")
    ap.add_argument("--concurrency", type=int, default=None, help="measure another load than concurrency.json")
    ap.add_argument("--port", type=int, default=18731)
    ap.add_argument("--tree", default=os.environ.get("APP_DIR", "/app"))
    a = ap.parse_args()
    if not 300 <= a.duration <= 1800:
        sys.exit("--duration must be 300-1800")
    tree = Path(a.tree)
    rid = time.strftime("%Y%m%dT%H%M%S")
    root = tree / "agentx" / "full-tests" / rid
    src = root / "source"
    # Freeze the tree as publication would (the version tool's file set), so edits made meanwhile do not leak in.
    import importlib.machinery
    import importlib.util
    import shutil
    loader = importlib.machinery.SourceFileLoader("version_tool", "/usr/local/bin/version")
    vt = importlib.util.module_from_spec(importlib.util.spec_from_loader("version_tool", loader))
    loader.exec_module(vt)
    for rel, p in vt.walk(str(tree)):
        d = src / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.readlink(p), d) if os.path.islink(p) else shutil.copy2(p, d)
    report, _ = run(src, root / "evaluation", tests=tree / "tests", duration=a.duration, port=a.port,
                    concurrency=a.concurrency)
    (root / "full-test.json").write_text(json.dumps(report, indent=1) + "\n")
    att = report.get("request_attainment") or {}
    print(f"FULL TEST {report['status'].upper()}: dollars_per_dollar={report.get('dollars_per_dollar')} "
          f"gross={report.get('gross_dollars_per_dollar')} requests meeting both bars="
          f"{att.get('scored_requests', att.get('qualifying_request_count', '?'))}/{att.get('request_count', '?')} "
          f"concurrency={report.get('offered_concurrency')} window={a.duration}s"
          + (f"\n  why: {report['why']}" if report.get("why") else "")
          + f"\n  report: {root}/full-test.json")


if __name__ == "__main__":
    main()
