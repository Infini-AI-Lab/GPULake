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

    async def create(self, name, gpus, image, pubkey):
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
async def test_remote_job_end_to_end(tmp_path):
    from gpucoord.runner import DockerRunner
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
        job = await b.start(1, 7, ["sim:0"], sb, ["sh", "-c", "cat in.txt; echo $SECRET; echo out > made.txt; "
                                                              "echo more >> sub/keep.txt; exit 3"],
                            "/app", {"SECRET": "s3", "PATH": "/nonsense"}, "")
        assert job == "sim/j1"
        for _ in range(100):
            if 1 in exits:
                break
            await asyncio.sleep(0.2)
        assert exits[1] == (3, None)
        assert open(b.log_path(1)).read() == "hello\ns3\n"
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
