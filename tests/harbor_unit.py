"""Checks of gpucoord_harbor that need Harbor installed but no Docker/GPUs. Run by tests/test_harbor.py
with the Python that has Harbor:  <harbor-python> tests/harbor_unit.py"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integrations/harbor"))

from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402
from harbor.utils.scripts import build_execution_command  # noqa: E402

from gpucoord_harbor import GpucoordDockerEnvironment as Env  # noqa: E402


def make(policy=None, **kw):
    tmp = Path(tempfile.mkdtemp())
    (tmp / "environment").mkdir()
    (tmp / "environment/Dockerfile").write_text("FROM python:3.12-slim\n")
    cfg = tmp / "gpucoord.yaml"
    cfg.write_text(json.dumps({"server": {"public_url": "http://10.9.8.7:7070", "admin_socket": str(tmp / "a.sock")}}))
    tp = TrialPaths(tmp / "trial")
    tp.mkdir()
    return Env(environment_dir=tmp / "environment", environment_name="t", session_id="task__abc__env",
               trial_paths=tp, task_env_config=EnvironmentConfig(gpus=2), network_policy=policy,
               gpucoord_config=str(cfg), **kw)


def main():
    e = make()
    assert e.capabilities.gpus is True                           # tasks with gpus = N are accepted
    assert e._gc_verifier_gpus == 2 and make(gpucoord_verifier_gpus=0)._gc_verifier_gpus == 0
    assert e._docker_compose_paths[-1] == e._gc_override         # our override is applied last
    assert e._effective_gpus == 0                                 # the sandbox itself never reserves GPUs
    if hasattr(e, "auto_mounting"):                               # Harbor >= 0.25: /logs must be bind-mounted
        assert e.auto_mounting is True
        assert any(str(m.get("target")) == "/logs/verifier" for m in e._host_mounts), e._host_mounts
        nm = make(auto_mounting=False)                            # explicit opt-out: /logs on a shared volume
        nm._gc_image_workdir = lambda: "/work"
        nm._gc_write_override()
        assert "/logs" in json.loads(nm._gc_override.read_text())["services"]["main"]["volumes"]
    if hasattr(e, "_write_resources_compose_file"):              # Harbor >= 0.24 writes a GPU device request
        import asyncio, inspect
        w = e._write_resources_compose_file()
        path = asyncio.run(w) if inspect.iscoroutine(w) else w
        assert path is None or "nvidia" not in Path(path).read_text(), Path(path).read_text()
    # the verifier command Harbor builds is recognised; agent commands are not
    vcmd = build_execution_command("/tests/test.sh", stdout_path="/logs/verifier/test-stdout.txt")
    assert e._gc_is_verifier_command(vcmd), vcmd
    assert not e._gc_is_verifier_command("claude -p 'fix /tests/test.sh' > /logs/agent/claude.txt")
    # override: shared paths become anonymous volumes; gpurun + URL injected; no GPU devices
    e._gc_image_workdir = lambda: "/work"
    e._gc_write_override()
    main_svc = json.loads(e._gc_override.read_text())["services"]["main"]
    assert main_svc["volumes"][:2] == ["/work", "/tests"]
    assert main_svc["volumes"][2].endswith("client/gpurun:/usr/local/bin/gpurun:ro")
    assert main_svc["environment"]["GPU_COORD_URL"] == "http://10.9.8.7:7070"
    assert "deploy" not in main_svc and "devices" not in main_svc
    assert main_svc["environment"]["GPU_COORD_SNAPSHOT"] == "0"
    import shutil as _sh
    if _sh.which("claude"):                                       # host CLI mounts (optional kwarg)
        cl = make(gpucoord_agent_clis=["claude"])
        cl._gc_image_workdir = lambda: "/work"
        cl._gc_write_override()
        vols = json.loads(cl._gc_override.read_text())["services"]["main"]["volumes"]
        assert any(v.endswith(":/usr/local/bin/claude:ro") for v in vols), vols
        sn = make(gpucoord_snapshot=True)
    sn._gc_image_workdir = lambda: "/work"
    sn._gc_write_override()
    assert json.loads(sn._gc_override.read_text())["services"]["main"]["environment"]["GPU_COORD_SNAPSHOT"] == "1"
    # network policies always let the coordinator through
    host = "10.9.8.7"
    assert e._gc_policy(NetworkPolicy()).network_mode == NetworkMode.PUBLIC
    p = e._gc_policy(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    assert p.network_mode == NetworkMode.ALLOWLIST and p.allowed_hosts == [host]
    p = e._gc_policy(NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["pypi.org"]))
    assert p.allowed_hosts == ["pypi.org", host]
    off = make(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    if getattr(off, "_enable_egress_control", False):          # Harbor >= 0.2x: egress sidecar
        assert off._env_vars.egress_control_initial_network_mode == "allowlist"
        assert off._env_vars.egress_control_initial_allowed_hosts == host
    from gpucoord_harbor import GpucoordPlugin
    from gpucoord_harbor.environment import ENVIRONMENTS
    last = make()
    assert ENVIRONMENTS[last._gc_trial] is last                   # plugin hooks find the trial's env
    assert callable(GpucoordPlugin().on_job_start)
    print("harbor unit checks ok")


if __name__ == "__main__":
    main()
