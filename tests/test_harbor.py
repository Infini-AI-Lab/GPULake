"""Harbor integration tests.

Harbor lives in its own virtualenv, so these run it as a subprocess. Point at it with
GPUCOORD_HARBOR_PYTHON=/path/to/venv/bin/python (default: ./.venv-harbor, else the interpreter of
`harbor` on PATH). Tested with Harbor 0.25.0 (also 0.21.0 and the 0.15.0 MLE-Bench fork).

  pytest tests/test_harbor.py                                   # unit checks (no Docker, no GPUs)
  GPUCOORD_HARBOR_E2E=1 GPUCOORD_IT_GPUS=4,5 pytest -s tests/test_harbor.py   # + oracle job on real GPUs

The end-to-end test starts a throwaway coordinator (instance gpucoord-hbt, port 17073) and runs the
example tasks in integrations/harbor/examples/tasks with Harbor's oracle agent.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PORT = 17073


def harbor_python():
    p = os.environ.get("GPUCOORD_HARBOR_PYTHON")
    if p:
        return p
    local = ROOT / ".venv-harbor" / "bin" / "python"  # `uv venv .venv-harbor && uv pip install harbor`
    if local.exists():
        return str(local)
    h = shutil.which("harbor")
    if h:
        first = open(h, "rb").readline().decode(errors="replace")
        if first.startswith("#!") and "python" in first:
            return first[2:].strip().split()[0]
    return None


PY = harbor_python()
pytestmark = pytest.mark.skipif(PY is None, reason="Harbor not found; set GPUCOORD_HARBOR_PYTHON")


def test_unit_checks():
    r = subprocess.run([PY, str(ROOT / "tests/harbor_unit.py")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "harbor unit checks ok" in r.stdout


@pytest.mark.skipif(os.environ.get("GPUCOORD_HARBOR_E2E") != "1", reason="set GPUCOORD_HARBOR_E2E=1")
def test_oracle_job_end_to_end():
    tmp = Path(tempfile.mkdtemp(prefix="gpucoord-hbt-"))
    sock = os.path.expanduser(f"~/.gpucoord/hbt-{os.getpid()}.sock")
    gpus = [int(g) for g in os.environ.get("GPUCOORD_IT_GPUS", "4,5").split(",")]
    cfg = tmp / "gpucoord.yaml"
    cfg.write_text(json.dumps({
        "server": {"listen": [f"127.0.0.1:{PORT}", f"10.100.0.1:{PORT}"], "public_url": f"http://10.100.0.1:{PORT}",
                   "admin_socket": sock, "db": str(tmp / "db.sqlite"), "log_dir": str(tmp / "logs"),
                   "tick": "1s", "instance": "gpucoord-hbt"},
        "pool": {"initial": gpus, "settle": "5s", "respect_foreign": False},
        "runner": {"stop_timeout": 10},
        "policy": {"claim_deadline": "60s"}}))
    log = open(tmp / "daemon.log", "a")
    d = subprocess.Popen([str(ROOT / ".venv/bin/gpu-coordinatord"), "-c", str(cfg)], stdout=log, stderr=log)
    try:
        for _ in range(50):
            if os.path.exists(sock):
                break
            time.sleep(0.2)
        job = tmp / "job.yaml"
        job.write_text(json.dumps({
            "job_name": "hbt", "jobs_dir": str(tmp / "jobs"), "n_attempts": 1, "n_concurrent_trials": 2,
            "environment": {"import_path": "gpucoord_harbor:GpucoordDockerEnvironment", "delete": True,
                            "kwargs": {"gpucoord_config": str(cfg), "gpucoord_user": "hbt"}},
            "agents": [{"name": "oracle"}],
            "datasets": [{"path": str(ROOT / "integrations/harbor/examples/tasks")}]}))
        env = dict(os.environ, PYTHONPATH=str(ROOT / "integrations/harbor"))
        r = subprocess.run([str(Path(PY).parent / "harbor"), "run", "-c", str(job), "-y",
                            "--plugin", "gpucoord_harbor:GpucoordPlugin"], cwd=tmp, env=env,
                           capture_output=True, text=True, timeout=1500)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        trials = [p for p in (tmp / "jobs/hbt").iterdir() if (p / "result.json").exists()]
        assert len(trials) == 2, trials
        for t in trials:
            res = json.loads((t / "result.json").read_text())
            assert res.get("exception_info") is None, res["exception_info"]
            assert res["verifier_result"]["rewards"]["reward"] == 1.0, t.name
            usage = json.loads((t / "gpucoord_usage.json").read_text())
            agents = {l["agent"] for l in usage["leases"]}
            assert any(a.endswith(".verify") for a in agents), usage    # the verifier leased a GPU
            assert all(l["state"] == "released" for l in usage["leases"]), usage
            assert all(j["state"] == "exited" for j in usage["jobs"]), usage
        left = subprocess.run(["docker", "ps", "-aq", "--filter", "label=gpucoord.instance=gpucoord-hbt"],
                              capture_output=True, text=True).stdout.split()
        assert not left, left
        toks = subprocess.run([str(ROOT / ".venv/bin/gpuctl"), "-c", str(cfg), "token", "list"],
                              capture_output=True, text=True).stdout
        assert "revoked=0" not in toks, toks
    finally:
        d.terminate()
        d.wait(10)
        for c in subprocess.run(["docker", "ps", "-aq", "--filter", "label=gpucoord.instance=gpucoord-hbt"],
                                capture_output=True, text=True).stdout.split():
            subprocess.run(["docker", "rm", "-f", c], capture_output=True)
        if os.path.exists(sock):
            os.unlink(sock)
        shutil.rmtree(tmp, ignore_errors=True)
