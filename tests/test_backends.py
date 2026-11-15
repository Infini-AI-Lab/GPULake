"""Backends: local GPUs and rented machines behind one inventory/runner (gpucoord.backends, gpucoord.remote).

The unit tests use a fake provider. test_remote_job_end_to_end runs the real remote path with the docker
provider (a local container stands in for the rented machine): copy the working directory up, run, stream the
log, copy changed files back, stop, signal. It needs Docker and python:3.12-slim-bookworm.
"""
import asyncio
import os
import shutil
import subprocess
import time

import pytest

from gpucoord import remote
from gpucoord.backends import Backends
from gpucoord.coordinator import Coordinator
from gpucoord.inventory import FakeInventory
from gpucoord.runner import RunnerError, Sandbox
from gpucoord.store import Store
from gpucoord.config import DEFAULTS, deep_merge


class OkTransport(remote.Transport):
    async def run(self, cmd, **kw):
        return 0, "", ""


class FakeProvider:
    def __init__(self, cost=2.0, fail=None):
        self.created, self.terminated, self.cost, self.fail = [], [], cost, fail
        self.n = 0

    async def create(self, name, gpus, image, pubkey, pull_auth=None):
        if self.fail:
            raise RunnerError(self.fail)
        self.n += 1
        self.created.append((name, gpus))
        return f"m{self.n}", self.cost

    async def status(self, mid):
        if mid in self.terminated:
            return {"state": "gone", "transport": None, "detail": ""}
        return {"state": "running", "transport": OkTransport(), "detail": ""}

    async def terminate(self, mid):
        self.terminated.append(mid)

    async def list(self, prefix):
        return []


def backend(tmp_path, provider, **cfg):
    c = {"slots": 2, "keep_warm": "10m", "provider": "fake"} | cfg
    return remote.PodBackend("cloud", c, 1000, str(tmp_path), str(tmp_path), "gc", on_exit=lambda *a: None,
                             provider=provider)


def lease(lid, uuids, agent="a1"):
    return {"id": lid, "user": "u", "agent": agent, "gpu_uuids": uuids}


async def settle(b):
    for t in list(b._ready.values()):
        try:
            await t
        except RunnerError:
            pass
    await asyncio.sleep(0)


async def test_machine_rented_on_grant_kept_warm_and_reused_by_same_agent_only(tmp_path):
    p = FakeProvider()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["cloud:0"]))
    await settle(b)
    assert p.created == [("gc-cloud-L1", 1)] and b.machines["m1"].state == "ready"
    b.lease_ended(lease(1, ["cloud:0"]))
    assert b.machines["m1"].state == "warm"
    b.lease_granted(lease(2, ["cloud:0"]))           # same agent, same slots: reuse, no new machine
    await settle(b)
    assert p.n == 1 and b.machines["m1"].lease == 2
    b.lease_ended(lease(2, ["cloud:0"]))
    b.lease_granted(lease(3, ["cloud:0"], agent="a2"))   # another agent never gets a used machine
    await settle(b)
    await asyncio.sleep(0)
    assert p.terminated == ["m1"] and p.n == 2 and b.machines["m2"].owner == "u/a2"


async def test_warm_machine_terminated_after_keep_warm(tmp_path):
    p = FakeProvider()
    b = backend(tmp_path, p, keep_warm="10m")
    b.lease_granted(lease(1, ["cloud:0", "cloud:1"]))
    await settle(b)
    assert p.created == [("gc-cloud-L1", 2)]          # a 2-GPU lease gets one 2-GPU machine
    b.lease_ended(lease(1, ["cloud:0", "cloud:1"]))
    b._reconciled = True
    await b.tick()
    assert p.terminated == []
    b.machines["m1"].idle_since -= 601
    b._last_tick = 0
    await b.tick()
    await asyncio.sleep(0)
    assert p.terminated == ["m1"] and not b.machines


async def test_spend_limit_and_failure_cooldown_make_slots_unavailable(tmp_path):
    p = FakeProvider(cost=3600.0)                    # $1 per second
    b = backend(tmp_path, p, spend_limit_usd=5)
    assert b.allocatable()
    b.lease_granted(lease(1, ["cloud:0"]))
    await settle(b)
    b.machines["m1"].created -= 10                   # 10 s at $1/s: over the limit
    assert not b.allocatable()
    b.lease_granted(lease(2, ["cloud:1"]))
    await settle(b)
    assert p.n == 1 and "spend limit" in next(m for m in b.machines.values() if m.lease == 2).error

    f = backend(tmp_path / "f", FakeProvider(fail="no H100 available"))
    os.makedirs(tmp_path / "f", exist_ok=True)
    f.lease_granted(lease(1, ["cloud:0"]))
    await settle(f)
    assert not f.allocatable()
    with pytest.raises(RunnerError, match="no H100"):
        await f.transport(next(iter(f.machines.values())))


async def test_lease_ended_while_machine_is_being_created(tmp_path):
    gate = asyncio.Event()

    class Slow(FakeProvider):
        async def create(self, *a):
            await gate.wait()
            return await super().create(*a)
    p = Slow()
    b = backend(tmp_path, p, keep_warm=0)
    b.lease_granted(lease(1, ["cloud:0"]))
    await asyncio.sleep(0)
    b.lease_ended(lease(1, ["cloud:0"]))             # keep_warm 0: not wanted any more
    gate.set()
    await settle(b)
    assert p.terminated == ["m1"] and not b.machines


def coordinator(tmp_path, remotes):
    cfg = deep_merge(DEFAULTS, {"pool": {"initial": [0, 1, "cloud:0", "cloud:1"], "settle": "0s"},
                                "policy": {"claim_deadline": 0,
                                           "defaults": {"max_gpus_per_lease": 2, "max_concurrent_gpus": 4,
                                                        "max_pending_requests": 4}},
                                "server": {"db": str(tmp_path / "c.db"), "log_dir": str(tmp_path)}})
    cfg["policy"]["users"] = {"default": {"max_concurrent_gpus": 8, "budgets": [{"gpu_hours": 100, "window": "8h"}]}}

    class Local:
        attach_grace = 15

        async def stop(self, name):
            pass
    inv = FakeInventory(2)
    be = Backends(inv, Local(), remotes)
    return Coordinator(cfg, Store(cfg["server"]["db"]), be, be)


async def test_scheduler_keeps_a_lease_on_one_backend_and_prefers_local(tmp_path):
    from gpucoord.coordinator import Principal
    P = lambda a: Principal("u", a, "t-" + a, None)  # noqa: E731
    p = FakeProvider()
    c = coordinator(tmp_path, [backend(tmp_path, p)])
    a = c.request(P("a"), 1, 1)
    b = c.request(P("b"), 2, 1)          # 1 local GPU left: a 2-GPU lease goes to one 2-GPU cloud machine
    assert a["gpu_uuids"] == ["GPU-fake-0"]
    assert sorted(b["gpu_uuids"]) == ["cloud:0", "cloud:1"]
    await asyncio.sleep(0.05)
    assert p.created == [("gc-cloud-L2", 2)]
    c.release(P("b"), b["lease_id"])
    assert c.runner.remotes[0].machines["m1"].state == "warm"
    q = c.request(P("c"), 2, 1)          # GPU-fake-1 + a cloud slot would be 2 free GPUs, but not on one machine
    assert q["state"] == "granted" and sorted(q["gpu_uuids"]) == ["cloud:0", "cloud:1"]
    c.release(P("a"), a["lease_id"])
    c.release(P("c"), q["lease_id"])
    d, e, g = c.request(P("d"), 1, 1), c.request(P("e"), 1, 1), c.request(P("g"), 1, 1)
    assert [d["gpu_uuids"], e["gpu_uuids"], g["gpu_uuids"]] == [["GPU-fake-0"], ["GPU-fake-1"], ["cloud:0"]]
    c.release(P("e"), e["lease_id"])
    mixed = c.request(P("f"), 2, 1)      # GPU-fake-1 and cloud:1 are free, but on different backends: it waits
    assert mixed["state"] == "queued"


# ---------------------------------------------------------------------------- end to end (docker provider)
IMG = "python:3.12-slim-bookworm"
needs_docker = pytest.mark.skipif(
    shutil.which("docker") is None or subprocess.run(["docker", "image", "inspect", IMG],
                                                     capture_output=True).returncode != 0,
    reason=f"needs docker and {IMG}")


@needs_docker
@pytest.mark.parametrize("streams", [True, False], ids=["followed-log", "polled-log"])
async def test_remote_job_end_to_end(tmp_path, monkeypatch, streams):
    """polled-log: a transport that cannot follow a growing log (Daytona's SDK) gets it in polled pieces."""
    from gpucoord.runner import DockerRunner
    monkeypatch.setattr(remote.DockerExec, "streams", streams)
    name = f"gctest-sb-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    exits = {}
    b = None
    try:
        subprocess.run(["docker", "exec", name, "sh", "-c", "mkdir -p /app/sub && echo hello > /app/in.txt && "
                        "echo x > /app/sub/keep.txt"], check=True)
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": IMG, "keep_warm": "1m"},
                              1000, str(tmp_path), str(tmp_path), f"gctest{os.getpid()}",
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local)
        sb = await local.inspect(name)
        l = lease(7, ["sim:0"])
        b.lease_granted(l)
        job = await b.start(1, 7, ["sim:0"], sb,
                            ["sh", "-c", "cat in.txt; echo $MY_SETTING; echo T=$CLAUDE_CODE_OAUTH_TOKEN; "
                                         "echo K=$OPENAI_API_KEY; echo out > made.txt; echo more >> sub/keep.txt; exit 3"],
                            "/app", {"MY_SETTING": "s3", "PATH": "/nonsense", "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-x",
                                     "OPENAI_API_KEY": "sk-y"}, "")
        assert job == "sim/j1"
        for _ in range(100):
            if 1 in exits:
                break
            await asyncio.sleep(0.2)
        assert exits[1] == (3, None)
        assert open(b.log_path(1)).read() == "hello\ns3\nT=\nK=\n"   # logins never reach a rented machine
        out = subprocess.run(["docker", "exec", name, "sh", "-c", "cat /app/made.txt /app/sub/keep.txt"],
                             capture_output=True, text=True).stdout
        assert out == "out\nx\nmore\n"                 # created and changed files came back

        # a long job: signal, then stop
        await b.start(2, 7, ["sim:0"], sb, ["sh", "-c", "trap 'echo got-usr1' USR1; while true; do sleep 0.2; done"],
                      "/app", {}, "")
        await asyncio.sleep(1.5)
        await b.signal("sim/j2", "SIGUSR1")
        await asyncio.sleep(1.5)
        t0 = time.time()
        await b.stop("sim/j2")
        for _ in range(50):
            if 2 in exits:
                break
            await asyncio.sleep(0.2)
        assert exits[2][0] is not None and exits[2][0] != 0 and time.time() - t0 < 20
        assert "got-usr1" in open(b.log_path(2)).read()

        # the lease ends: the machine stays warm, and goes once keep_warm is over
        b.lease_ended(l)
        mid = next(iter(b.machines))
        assert b.machines[mid].state == "warm"
        b.machines[mid].idle_since -= 61
        b._reconciled = True
        await b.tick()
        await asyncio.sleep(3)
        assert subprocess.run(["docker", "inspect", mid], capture_output=True).returncode != 0
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if b:
            for m in list(b.machines):
                subprocess.run(["docker", "rm", "-f", m], capture_output=True)


def test_remote_env_drops_logins_and_host_paths():
    env = {"MY_SETTING": "1", "CLAUDE_CODE_OAUTH_TOKEN": "x", "ANTHROPIC_API_KEY": "x", "OPENAI_API_KEY": "x",
           "CODEX_HOME": "x", "GPU_COORD_TOKEN": "x", "HF_TOKEN": "x", "AWS_SECRET_ACCESS_KEY": "x", "PATH": "/x",
           "TASK_TIME_LIMIT_S": "60", "GITHUB_TOKEN": "x"}
    assert remote.remote_env(env) == {"MY_SETTING": "1", "TASK_TIME_LIMIT_S": "60"}
    assert remote.remote_env(env, allow=["HF_TOKEN"])["HF_TOKEN"] == "x"


async def test_backends_allowed_per_agent_and_warm_machines_preferred(tmp_path):
    from gpucoord.coordinator import Principal
    P = lambda a: Principal("u", a, "t-" + a, None)  # noqa: E731
    p = FakeProvider()
    c = coordinator(tmp_path, [backend(tmp_path, p)])
    c.policy.cfg["agents"] = {"u/cloud*": {"backends": ["cloud"]}, "u/*.verify": {"backends": ["local"]}}
    a = c.request(P("cloud-a"), 1, 1)            # local GPUs are free, but this agent may only use the cloud
    assert a["gpu_uuids"] == ["cloud:0"]
    v = c.request(P("x.verify"), 1, 1)
    assert v["gpu_uuids"] == ["GPU-fake-0"]
    await asyncio.sleep(0.05)
    c.release(P("cloud-a"), a["lease_id"])       # cloud:0 now holds a's warm machine
    bb = c.request(P("cloud-b"), 1, 1)           # another agent: takes cloud:1, leaving a's machine alone
    assert bb["gpu_uuids"] == ["cloud:1"]
    c.release(P("cloud-b"), bb["lease_id"])
    a2 = c.request(P("cloud-a"), 1, 1)           # a comes back: its own warm machine
    assert a2["gpu_uuids"] == ["cloud:0"]
    await asyncio.sleep(0.05)
    assert p.n == 2 and p.terminated == []


async def test_orphan_sweep_spares_a_machine_being_created(tmp_path):
    """After a restart the sweep terminates machines the coordinator doesn't know, never one it is creating."""
    gate = asyncio.Event()

    class P(FakeProvider):
        async def create(self, *a):
            mid, cost = await super().create(*a)
            await gate.wait()            # created on the provider, not recorded yet
            return mid, cost

        async def list(self, prefix):
            return [f"m{i}" for i in range(1, self.n + 1) if f"m{i}" not in self.terminated] + ["stray"]
    p = P()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["cloud:0"]))
    await asyncio.sleep(0)
    await b.tick()                       # a machine is being created: no sweep yet
    assert p.terminated == []
    gate.set()
    await settle(b)
    b._last_tick = 0
    await b.tick()
    await asyncio.sleep(0)
    assert p.terminated == ["stray"] and "m1" in b.machines


@needs_docker
async def test_remote_snapshot_is_the_live_directory_at_submit_time(tmp_path):
    from gpucoord.backends import Backends
    from gpucoord.runner import DockerRunner
    name = f"gctest-sb2-{os.getpid()}"
    vol = f"gctest-vol-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "-v", f"{vol}:/app", "--entrypoint", "sleep", IMG,
                    "infinity"], check=True, capture_output=True)
    exits, b = {}, None
    try:
        subprocess.run(["docker", "exec", name, "sh", "-c", "echo v1 > /app/a.txt"], check=True)   # on a volume
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": IMG, "keep_warm": 0},
                              1000, str(tmp_path), str(tmp_path), f"gctest{os.getpid()}",
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local)
        be = Backends(None, local, [b])
        sb = await local.inspect(name)
        await be.presnapshot(5, sb, cwd="/app")                    # submit time
        subprocess.run(["docker", "exec", name, "sh", "-c", "echo v2 > /app/a.txt"], check=True)   # agent keeps editing
        b.lease_granted(lease(9, ["sim:0"]))
        await b.start(5, 9, ["sim:0"], sb, ["cat", "a.txt"], "/app", {}, "", snapshot=True, pretaken=True)
        for _ in range(100):
            if 5 in exits:
                break
            await asyncio.sleep(0.2)
        assert exits[5] == (0, None) and open(b.log_path(5)).read() == "v1\n"
        assert not await local._image_exists(local.snapshot_image(5))   # the unused local snapshot is gone
        b.lease_ended(lease(9, ["sim:0"]))
        await asyncio.sleep(2)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        subprocess.run(["docker", "volume", "rm", "-f", vol], capture_output=True)
        if b:
            for m in list(b.machines):
                subprocess.run(["docker", "rm", "-f", m], capture_output=True)


async def test_submitted_job_requeued_when_its_machine_fails(tmp_path):
    """A rented machine that fails to start does not fail the job: it waits in the queue, in its place."""
    from gpucoord.coordinator import Principal
    from gpucoord.runner import FakeRunner
    p = FakeProvider(fail="no RTX 4090 available")
    cloud = backend(tmp_path, p)
    c = coordinator(tmp_path, [cloud])
    local = FakeRunner(on_exit=c.on_job_exit)
    local.sandboxes["sb1"] = Sandbox("sb1id", "sb1", "img", "/app", "", [], mounts=["/app"])
    c.runner.local = local
    c.policy.cfg["agents"] = {"u/*": {"backends": ["cloud"]}}
    a = Principal("u", "a", "t-a", "sb1")
    v = c.submit(a, 1, 0.5, ["python", "bench.py"])
    v = await v
    jid = int(v["job_id"][1:])
    for _ in range(50):
        await asyncio.sleep(0.02)
    j = c.store.job(jid)
    assert j["state"] == "queued" and c._requeues[jid] == 1
    old = [l for l in c.store.leases("agent='a'") if l["state"] != "queued"]
    assert old and old[0]["end_reason"].startswith(f"J{jid}: its machine is unavailable")
    new = c.store.lease(j["lease_id"])
    assert new["state"] == "queued" and new["autorun_job"] == jid      # the cloud backend is cooling down
    assert not cloud.allocatable()


async def test_shutdown_gives_back_machines_without_jobs(tmp_path):
    p = FakeProvider()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["cloud:0"]))
    b.lease_granted(lease(2, ["cloud:1"], agent="a2"))
    await settle(b)
    b.lease_ended(lease(1, ["cloud:0"]))
    b.jobs[7] = remote.RJob(7, "m2", 2, "/app", "sb", "")     # m2 runs a job: kept for a restarted coordinator
    await b.shutdown()
    assert p.terminated == ["m1"] and list(b.machines) == ["m2"]


async def test_agents_choose_backend_and_gpu_type_or_let_the_scheduler_pick(tmp_path):
    from gpucoord.coordinator import Principal
    from gpucoord.coordinator import ApiError
    P = lambda a: Principal("u", a, "t-" + a, None)  # noqa: E731
    p = FakeProvider()
    cloud = backend(tmp_path, p, gpu_name="NVIDIA GeForce RTX 4090", compute_cap="8.9", memory_gib=24)
    c = coordinator(tmp_path, [cloud])
    c.refresh_inventory()
    a = c.request(P("a"), 1, 1)                                    # no choice: local first
    assert a["backend"] == "local" and a["gpu_uuids"] == ["GPU-fake-0"]
    b = c.request(P("b"), 1, 1, backend="cloud")                   # by backend
    assert b["backend"] == "cloud" and b["asked_for"] == {"backend": ["cloud"]}
    d = c.request(P("d"), 1, 1, gpu_type="4090")                   # by model: local GPU-fake-1 is free, but no 4090
    assert d["gpu_uuids"] == ["cloud:1"] and d["gpu_names"] == ["NVIDIA GeForce RTX 4090"]
    e = c.request(P("e"), 1, 1, gpu_type="sm_90")                  # by compute capability (FakeGPU is 9.0)
    assert e["gpu_uuids"] == ["GPU-fake-1"]
    f = c.request(P("f"), 1, 1, backend="local")                   # local is busy: waits rather than going elsewhere
    assert f["state"] == "queued"
    g = c.request(P("g"), 1, 1, gpu_type="H100")                   # nothing here can ever match: denied at once
    assert g["state"] == "denied" and "H100" in g["reason"] and not g["retryable"] and g["options"]
    h = c.request(P("h"), 3, 1, backend="cloud")
    assert h["state"] == "denied" and "most: 2" in h["reason"]
    with pytest.raises(ApiError, match="unknown backend aws"):
        c.request(P("i"), 1, 1, backend="aws")
    info = c.gpu_info(P("z"))
    assert {m["backend"] for m in info["gpus"]} == {"local", "cloud"} and "--backend" in info["choose"]
    c.release(P("e"), e["lease_id"])                               # GPU-fake-1 frees up: f (local only) gets it
    assert c.store.lease(int(f["lease_id"][1:]))["gpu_uuids"] == ["GPU-fake-1"]


@needs_docker
async def test_machine_runs_the_sandbox_image_pushed_through_a_registry(tmp_path):
    """image: sandbox -> the sandbox's own image is pushed to the registry and the machine runs it."""
    from gpucoord.runner import DockerRunner
    if subprocess.run(["docker", "image", "inspect", "registry:2"], capture_output=True).returncode != 0:
        pytest.skip("needs registry:2")
    tag, reg, name = f"gctest-sbimg:{os.getpid()}", f"gctest-reg-{os.getpid()}", f"gctest-sb3-{os.getpid()}"
    port = 15000 + os.getpid() % 1000
    (tmp_path / "Dockerfile").write_text(f"FROM {IMG}\nRUN echo from-the-sandbox-image > /opt/marker\n")
    subprocess.run(["docker", "build", "-q", "-t", tag, str(tmp_path)], check=True, capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", reg, "-p", f"127.0.0.1:{port}:5000", "registry:2"], check=True,
                   capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", tag, "infinity"], check=True,
                   capture_output=True)
    exits, b = {}, None
    try:
        subprocess.run(["docker", "exec", name, "mkdir", "-p", "/app"], check=True)
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": "sandbox", "keep_warm": 0,
                                      "registry": {"repo": f"127.0.0.1:{port}/gcsb"}},
                              1000, str(tmp_path), str(tmp_path), f"gctest{os.getpid()}",
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local)
        sb = await local.inspect(name)
        l = dict(lease(3, ["sim:0"]), sandbox=name)
        b.lease_granted(l)
        await b.start(1, 3, ["sim:0"], sb, ["cat", "/opt/marker"], "/app", {}, "")
        for _ in range(150):
            if 1 in exits:
                break
            await asyncio.sleep(0.2)
        assert exits[1] == (0, None) and open(b.log_path(1)).read() == "from-the-sandbox-image\n"
        m = next(iter(b.machines.values()))
        assert m.image.startswith(f"127.0.0.1:{port}/gcsb:")      # pulled from the registry, not the local tag
        ran = subprocess.run(["docker", "inspect", "-f", "{{.Config.Image}}", m.id], capture_output=True, text=True)
        assert ran.stdout.strip() == m.image
        b.lease_ended(l)
        await asyncio.sleep(2)
    finally:
        for c in (name, reg):
            subprocess.run(["docker", "rm", "-f", c], capture_output=True)
        if b:
            for mid in list(b.machines):
                subprocess.run(["docker", "rm", "-f", mid], capture_output=True)
        subprocess.run(["sh", "-c", f"docker images -q '127.0.0.1:{port}/gcsb' | xargs -r docker rmi -f; "
                                    f"docker rmi -f {tag}"], capture_output=True)


async def test_runpod_falls_back_to_graphql_when_rest_is_rate_limited():
    """Terminating a machine must not depend on one rate-limited API."""
    calls = []
    rp = remote.RunPod.__new__(remote.RunPod)
    rp.cfg = {"_name": "runpod", "_key": "/k"}

    async def req(method, url, body=None, ok=None):
        calls.append((method, url.split("/")[-1] if "graphql" not in url else "graphql", body))
        if "graphql" not in url:
            raise RunnerError(f'{method} {url}: HTTP 429: {{"error":"rate limit exceeded for the hour window"}}')
        q = body["query"]
        if "podTerminate" in q:
            return 200, {"data": {"podTerminate": None}}
        return 200, {"data": {"pod": {"desiredStatus": "RUNNING", "runtime": {"ports": [
            {"ip": "1.2.3.4", "isIpPublic": True, "privatePort": 22, "publicPort": 4022}]}}}}
    rp.req = req
    await rp.terminate("abc")
    s = await rp.status("abc")
    assert [c[1] for c in calls] == ["abc", "graphql", "abc", "graphql"]
    assert 'podTerminate(input: {podId: "abc"})' in calls[1][2]["query"]
    assert s["state"] == "running" and (s["transport"].host, s["transport"].port) == ("1.2.3.4", 4022)



class _LocalDaytonaSandbox:
    """Daytona's SDK surface used by DaytonaTransport, run on this host: exec without stdin, files up / down."""
    id = "local"

    class process:
        @staticmethod
        async def exec(command, timeout=None, cwd=None, env=None):
            p = await asyncio.create_subprocess_shell(command, stdout=asyncio.subprocess.PIPE,
                                                      stderr=asyncio.subprocess.STDOUT)
            out, _ = await p.communicate()
            return type("R", (), {"exit_code": p.returncode, "result": out.decode()})()

    class fs:
        @staticmethod
        async def upload_file(src, dst, timeout=1800):
            data = open(src, "rb").read() if isinstance(src, str) else src
            open(dst, "wb").write(data)

        @staticmethod
        async def download_file(path):
            return open(path, "rb").read()


async def test_daytona_transport_moves_stdin_and_stdout_through_files(tmp_path):
    t = remote.DaytonaTransport(_LocalDaytonaSandbox())
    assert not t.streams
    big = tmp_path / "in.bin"
    big.write_bytes(os.urandom(300_000))
    out = tmp_path / "out.bin"
    rc, _, _ = await t.run("cat", stdin_file=str(big), stdout_file=str(out))
    assert rc == 0 and out.read_bytes() == big.read_bytes()   # binary-safe both ways
    rc, o, _ = await t.run("read x; echo got-$x; exit 4", stdin="abc\n")
    assert (rc, o.strip()) == (4, "got-abc")
    assert not [f for f in os.listdir("/tmp") if f.startswith(".gpucoord-in-") or f.startswith(".gpucoord-out-")]


async def test_modal_waits_a_bounded_time_per_gpu_type_then_falls_back():
    """Modal queues a request for a busy GPU type silently: the provider moves on to the next type."""
    made = []

    class Image:
        @staticmethod
        def from_registry(ref, secret=None, add_python=None):
            return Image()

        class build:
            @staticmethod
            async def aio(app):
                return Image()

    class Sandbox:
        class create:
            @staticmethod
            async def aio(*cmd, gpu=None, **kw):
                if gpu.startswith("L4"):
                    await asyncio.sleep(3600)   # no L4 free: Modal never answers
                made.append((gpu, kw["tags"]))
                return type("SB", (), {"object_id": "sb-1"})()

    fake = type("modal", (), {"Image": Image, "Sandbox": Sandbox,
                              "Secret": type("Secret", (), {"from_dict": staticmethod(lambda d: d)})})
    p = remote.Modal.__new__(remote.Modal)
    p.cfg = {"gpu_type": ["L4", "A10G"], "create_wait": "0.2s", "_name": "modal"}

    async def _c():
        return fake, None, None
    p._c = _c
    t0 = time.monotonic()
    mid, cost = await p.create("gc-modal-L1", 1, "img", "", None)
    assert (mid, made) == ("sb-1", [("A10G", {"gpucoord": "gc-modal-L1"})]) and time.monotonic() - t0 < 5
    assert cost == remote.MODAL_PRICES["A10G"]
    p.cfg["gpu_type"] = ["L4"]
    with pytest.raises(RunnerError, match="no free L4"):
        await p.create("gc-modal-L2", 1, "img", "", None)


class SlowBootProvider(FakeProvider):
    """Machines that never finish booting (a slow Vast.ai host)."""
    async def status(self, mid):
        if mid in self.terminated:
            return {"state": "gone", "transport": None, "detail": ""}
        return {"state": "booting", "transport": None, "detail": "loading image"}


def _two_locals_held(c):
    from gpucoord.coordinator import Principal
    other = Principal("u", "other", "t-o", None)
    return [c.request(other, 1, 1, "") for _ in range(2)], other


async def _cloud_job(tmp_path):
    from gpucoord.coordinator import Principal
    from gpucoord.runner import FakeRunner
    p = SlowBootProvider()
    cloud = backend(tmp_path, p, keep_warm=0)
    c = coordinator(tmp_path, [cloud])
    local = FakeRunner(on_exit=c.on_job_exit)
    local.sandboxes["sb1"] = Sandbox("sb1id", "sb1", "img", "/app", "", [], mounts=["/app"])
    local.prune_logs = lambda *a, **kw: None

    async def _noop(*a, **kw):
        return None
    local.prune_snapshots = _noop
    c.runner.local = local
    held, other = _two_locals_held(c)
    a = Principal("u", "a", "t-a", "sb1")
    v = await c.submit(a, 1, 0.5, ["python", "-c", "print(1)"])
    jid = int(v["job_id"][1:])
    for _ in range(20):
        await asyncio.sleep(0.02)
    j = c.store.job(jid)
    assert j["state"] == "starting" and c.store.lease(j["lease_id"])["gpu_uuids"][0].startswith("cloud:")
    assert "machine is starting" in c.job_view(j)["waiting_for"][0]
    return c, local, held, other, a, jid


async def test_job_waiting_for_a_booting_machine_moves_to_a_gpu_free_now(tmp_path):
    c, local, held, other, a, jid = await _cloud_job(tmp_path)
    c.MOVE_AFTER_S = 0
    await c.tick()                                   # nothing free yet: it keeps waiting
    assert c.store.job(jid)["state"] == "starting"
    c.release(other, held[0]["lease_id"])           # a local GPU frees up
    for _ in range(10):
        await c.tick()
        await asyncio.sleep(0.02)
    j = c.store.job(jid)
    l = c.store.lease(j["lease_id"])
    assert l["gpu_uuids"][0].startswith("GPU-") and j["state"] in ("running", "exited")
    moved = [x for x in c.store.leases("agent='a'") if x["end_reason"] and "moved to GPU" in x["end_reason"]]
    assert moved and jid not in c._requeues          # a move is not counted as a failed attempt


async def test_stopping_a_job_while_its_machine_boots_cancels_it(tmp_path):
    c, local, held, other, a, jid = await _cloud_job(tmp_path)
    v = await c.stop_job(a, f"J{jid}")
    assert v["state"] == "cancelled" and "stopped before it started" in v["error"]
    assert c.store.lease(c.store.job(jid)["lease_id"])["state"] == "released"


# ---------------------------------------------------------------- no local GPUs (a laptop / CPU server)
def cloud_only_coordinator(tmp_path, remotes):
    from gpucoord.inventory import NoGpuInventory
    cfg = deep_merge(DEFAULTS, {"pool": {"initial": ["cloud:0", "cloud:1"], "settle": "0s"},
                                "server": {"db": str(tmp_path / "c.db"), "log_dir": str(tmp_path), "local_gpus": False},
                                "policy": {"claim_deadline": 0}})

    class Local:
        attach_grace = 15

        async def stop(self, name):
            pass
    be = Backends(NoGpuInventory(), Local(), remotes)
    return Coordinator(cfg, Store(cfg["server"]["db"]), be, be)


async def test_a_server_without_local_gpus_schedules_rented_ones(tmp_path):
    from gpucoord.coordinator import Principal
    a = Principal("u", "a", "t-a", None)
    c = cloud_only_coordinator(tmp_path, [backend(tmp_path, FakeProvider())])
    assert not c.has_local_gpus()
    info = c.gpu_info(a)
    assert [m["backend"] for m in info["gpus"]] == ["cloud"] and "no GPUs of its own" in info["choose"]
    assert "--backend local" not in info["gpus"][0]["where"] and "--sync" in info["gpus"][0]["where"]
    v = c.request(a, 1, 1)
    assert v["state"] == "granted" and v["gpu_uuids"] == ["cloud:0"] and v["backend"] == "cloud"
    d = c.request(Principal("u", "b", "t-b", None), 1, 1, backend="local")
    assert d["state"] == "denied" and "no GPUs of its own" in d["reason"]


def test_no_nvml_means_no_local_gpus(monkeypatch):
    from gpucoord import inventory

    def broken():
        raise RuntimeError("NVML Shared Library Not Found")
    monkeypatch.setattr(inventory, "NvmlInventory", broken)
    assert inventory.local_inventory("auto").gpus() == []
    assert isinstance(inventory.local_inventory(False), inventory.NoGpuInventory)
    with pytest.raises(SystemExit):
        inventory.local_inventory(True)


async def test_remote_job_syncs_extra_directories_up_and_back(tmp_path):
    """A grader on a rented machine: its /tests go up, the reward it writes under /logs/verifier comes back."""
    from gpucoord.runner import DockerRunner
    name = f"gctest-sync-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    exits, b = {}, None
    try:
        subprocess.run(["docker", "exec", name, "sh", "-c", "mkdir -p /app /tests && echo 'echo 1 > /logs/verifier/"
                        "reward.txt; echo graded' > /tests/test.sh && echo sol > /app/solution.cu"], check=True)
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": IMG, "keep_warm": 0},
                              1000, str(tmp_path), str(tmp_path), f"gctests{os.getpid()}",
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local)
        sb = await local.inspect(name)
        b.lease_granted(lease(9, ["sim:0"]))
        await b.start(1, 9, ["sim:0"], sb, ["sh", "-c", "cat solution.cu && sh /tests/test.sh"], "/app", {}, "",
                      sync=["/tests", "/logs/verifier"])
        for _ in range(150):
            if 1 in exits:
                break
            await asyncio.sleep(0.2)
        assert exits[1] == (0, None) and open(b.log_path(1)).read() == "sol\ngraded\n"
        out = subprocess.run(["docker", "exec", name, "cat", "/logs/verifier/reward.txt"], capture_output=True,
                             text=True)
        assert out.stdout == "1\n"      # /logs/verifier did not exist in the sandbox: created, filled, copied back
        mode = subprocess.run(["docker", "exec", name, "stat", "-c", "%a", "/logs/verifier/reward.txt"],
                              capture_output=True, text=True).stdout.strip()
        assert mode == "644"            # readable by the harness, as a job on this host would write it
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if b:
            await b.shutdown()
            for m in list(b.machines):
                subprocess.run(["docker", "rm", "-f", m], capture_output=True)


async def test_job_on_a_lease_whose_machine_fails_runs_on_other_gpus_same_lease(tmp_path):
    """Seen live: a grader's lease got RunPod, which had no instances; the job failed instead of moving on."""
    from gpucoord.coordinator import Principal
    from gpucoord.runner import FakeRunner
    cloud = backend(tmp_path, FakeProvider(fail="There are no longer any instances available"))
    c = coordinator(tmp_path, [cloud])
    local = FakeRunner(on_exit=c.on_job_exit)
    local.sandboxes["sb1"] = Sandbox("sb1id", "sb1", "img", "/app", "", [], mounts=["/app"])
    local.prune_logs = lambda *a, **kw: None
    c.runner.local = local
    held, other = _two_locals_held(c)
    a = Principal("u", "a", "t-a", "sb1")
    v = c.request(a, 1, 0.5, "grader")
    assert v["state"] == "granted" and v["gpu_uuids"][0].startswith("cloud:")
    run = asyncio.ensure_future(c.submit_job(a, v["lease_id"], ["sh", "/tests/test.sh"], detach=True))
    for _ in range(20):
        await asyncio.sleep(0.02)
    l = c.store.lease(int(v["lease_id"][1:]))
    assert l["state"] == "queued" and not run.done()        # waiting, at the front, for other GPUs
    c.release(other, held[0]["lease_id"])
    j = await asyncio.wait_for(run, 10)
    l = c.store.lease(int(v["lease_id"][1:]))
    assert j["state"] == "running" and j["lease_id"] == v["lease_id"] and l["gpu_uuids"][0].startswith("GPU-")
    assert any("moved to GPU" in w for w in j["warnings"])
