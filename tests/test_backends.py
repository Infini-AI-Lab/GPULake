"""Backends: local GPUs and rented machines behind one inventory/runner (gpulake.backends, gpulake.remote).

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

from gpulake import remote
from gpulake.backends import Backends
from gpulake.coordinator import Coordinator
from gpulake.inventory import FakeInventory
from gpulake.runner import RunnerError, Sandbox
from gpulake.store import Store
from gpulake.config import DEFAULTS, deep_merge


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
    from gpulake.coordinator import Principal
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
    from gpulake.runner import DockerRunner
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
           "CODEX_HOME": "x", "GPULAKE_TOKEN": "x", "HF_TOKEN": "x", "AWS_SECRET_ACCESS_KEY": "x", "PATH": "/x",
           "TASK_TIME_LIMIT_S": "60", "GITHUB_TOKEN": "x"}
    assert remote.remote_env(env) == {"MY_SETTING": "1", "TASK_TIME_LIMIT_S": "60"}
    assert remote.remote_env(env, allow=["HF_TOKEN"])["HF_TOKEN"] == "x"


async def test_backends_allowed_per_agent_and_warm_machines_preferred(tmp_path):
    from gpulake.coordinator import Principal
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
    from gpulake.backends import Backends
    from gpulake.runner import DockerRunner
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


async def test_sandbox_image_machine_gets_the_sandboxs_changes_like_a_local_snapshot(tmp_path, monkeypatch):
    """A machine on the sandbox's own image (an owned server's default) gives a --snapshot job what a local one
    gets: the agent's installs and edits outside the workspace, its workspace venv. Each job copies only what
    changed since the machine last got it, and what the agent removed is removed there."""
    from gpulake.runner import DockerRunner
    sent = []
    real_tar = remote.tar_paths

    async def spy(container, base, paths, out_path):
        sent.append((base, sorted(paths)))
        await real_tar(container, base, paths, out_path)
    monkeypatch.setattr(remote, "tar_paths", spy)
    name, vol = f"gctest-sb3-{os.getpid()}", f"gctest-vol3-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "-v", f"{vol}:/app", "--entrypoint", "sleep", IMG,
                    "infinity"], check=True, capture_output=True)
    exits, b = {}, None
    site = "/usr/local/lib/python3.12/site-packages"
    try:
        subprocess.run(["docker", "exec", name, "sh", "-c",
                        f"echo X=1 > {site}/mypkg.py && echo gone > {site}/old.py && echo patched >> /etc/issue && "
                        "rm /etc/debian_version && mkdir -p /app/.venv && echo venv > /app/.venv/marker && "
                        "echo a > /app/a.txt"], check=True)
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": "sandbox", "keep_warm": "1m"},
                              1000, str(tmp_path), str(tmp_path), f"gctest{os.getpid()}",
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local)
        assert ".venv" not in b.excludes
        sb = await local.inspect(name)
        l = dict(lease(11, ["sim:0"]), sandbox=name)
        b.lease_granted(l)

        async def run(jid, cmd, snapshot=True):
            await b.start(jid, 11, ["sim:0"], sb, ["sh", "-c", cmd], "/app", {}, "", snapshot=snapshot)
            for _ in range(150):
                if jid in exits:
                    break
                await asyncio.sleep(0.2)
            return exits[jid], open(b.log_path(jid)).read()

        check = ("python3 -c 'import mypkg; print(mypkg.X)'; ls {s}/old.py 2>/dev/null; tail -1 /etc/issue; "
                 "test -e /etc/debian_version && echo still-there; cat .venv/marker; cat a.txt").format(s=site)
        assert await run(1, check) == ((0, None), "1\n" + site + "/old.py\npatched\nvenv\na\n")
        assert "--snapshot" in b.notes.pop(1)
        first = [p for base, ps in sent if base == "/" for p in ps]
        assert "usr/local/lib/python3.12/site-packages/mypkg.py" in first

        # the agent changes one file, removes one, and edits one in the workspace: only those are sent
        sent.clear()
        subprocess.run(["docker", "exec", name, "sh", "-c", f"echo X=2 > {site}/mypkg.py && rm {site}/old.py && "
                        "echo b > /app/a.txt"], check=True)
        assert await run(2, check) == ((0, None), "2\npatched\nvenv\nb\n")
        root_sent = [p for base, ps in sent if base == "/" for p in ps]
        app_sent = [p for base, ps in sent if base == "/app" for p in ps]
        assert "usr/local/lib/python3.12/site-packages/mypkg.py" in root_sent and len(root_sent) <= 3, root_sent
        assert app_sent == ["a.txt"], app_sent

        # a job's output comes back to the sandbox, and is not sent again; nothing changed: nothing is sent
        assert (await run(3, "echo o > out.txt", snapshot=False))[0] == (0, None)
        sent.clear()
        assert await run(4, "cat out.txt") == ((0, None), "o\n")
        assert all(not ps for _, ps in sent), sent
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        subprocess.run(["docker", "volume", "rm", "-f", vol], capture_output=True)
        if b:
            for m in list(b.machines):
                subprocess.run(["docker", "rm", "-f", m], capture_output=True)


@pytest.fixture(autouse=True)
def _no_saved_envs_left():
    yield
    out = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}", "gpulake-env"],
                         capture_output=True, text=True).stdout.split()
    mine = [r for r in out if r.startswith(f"gpulake-env:gctest{os.getpid()}")]
    if mine:
        subprocess.run(["docker", "rmi", *mine], capture_output=True)


async def test_agents_next_machine_starts_from_its_saved_environment(tmp_path, monkeypatch):
    """A machine given back is saved (here: docker commit, as on an owned server; Modal and Daytona use their
    snapshots); the same agent's next machine starts from it, with what its jobs installed there and its
    working directory already in place. Another agent gets the plain image. Saved environments expire."""
    from gpulake.runner import DockerRunner
    sent = []
    real_tar = remote.tar_paths

    async def spy(container, base, paths, out_path):
        sent.append((base, sorted(paths)))
        await real_tar(container, base, paths, out_path)
    monkeypatch.setattr(remote, "tar_paths", spy)
    name = f"gctest-sb4-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    subprocess.run(["docker", "exec", name, "sh", "-c", "mkdir -p /app && echo data > /app/in.txt"], check=True)
    exits, b = {}, None
    try:
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": IMG, "keep_warm": 0},
                              1000, str(tmp_path), str(tmp_path), f"gctest{os.getpid()}",
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local)
        sb = await local.inspect(name)

        async def job(jid, lid, agent, cmd):
            l = dict(lease(lid, ["sim:0"], agent=agent), sandbox=name)
            b.lease_granted(l)
            await b.start(jid, lid, ["sim:0"], sb, ["sh", "-c", cmd], "/app", {}, "")
            for _ in range(150):
                if jid in exits:
                    break
                await asyncio.sleep(0.2)
            m = next(m for m in b.machines.values() if m.lease == lid)
            b.lease_ended(l)
            await asyncio.gather(*b._terminating, return_exceptions=True)
            return exits[jid], open(b.log_path(jid)).read(), m

        # the agent builds something on the machine itself (outside its working directory)
        (code, out, m1) = await job(1, 21, "a1", "mkdir -p /opt/tool && echo built > /opt/tool/v && cat in.txt")
        assert code == (0, None) and out == "data\n" and not m1.env
        e = b.envs["u/a1"]
        assert e["kind"] == "machine" and e["ref"].startswith("gpulake-env:") and e["base"] == IMG
        assert subprocess.run(["docker", "image", "inspect", e["ref"]], capture_output=True).returncode == 0

        sent.clear()
        (code, out, m2) = await job(2, 22, "a1", "cat /opt/tool/v in.txt")
        assert code == (0, None) and out == "built\ndata\n" and m2.env == e["ref"]
        assert all(not ps for _, ps in sent), sent              # its working directory was already there
        e2 = b.envs["u/a1"]
        assert e2["ref"] != e["ref"]                            # saved again; the older one is gone
        assert subprocess.run(["docker", "image", "inspect", e["ref"]], capture_output=True).returncode != 0

        (code, out, m3) = await job(3, 23, "a2", "cat /opt/tool/v 2>&1; true")
        assert "No such file" in out and not m3.env             # another agent: the plain image

        b.envs["u/a1"]["created"] -= 2 * b.env_ttl              # expired: dropped, image removed
        b._last_tick = 0
        b._reconciled = True
        await b.tick()
        assert "u/a1" not in b.envs
        assert subprocess.run(["docker", "image", "inspect", e2["ref"]], capture_output=True).returncode != 0
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if b:
            for m in list(b.machines):
                subprocess.run(["docker", "rm", "-f", m], capture_output=True)


async def test_large_sandbox_changes_go_to_the_registry_for_providers_without_snapshots(tmp_path):
    """RunPod / Vast can't save a machine. A large set of sandbox changes (--snapshot) is baked into an image in
    the registry instead (secrets left out); the agent's next machine pulls it and only later changes are sent."""
    from gpulake.runner import DockerRunner
    if subprocess.run(["docker", "image", "inspect", "registry:2"], capture_output=True).returncode != 0:
        pytest.skip("needs registry:2")

    class NoSnapshots(remote.DockerMachines):
        snapshot = None
    reg, name = f"gctest-reg5-{os.getpid()}", f"gctest-sb5-{os.getpid()}"
    port = 16000 + os.getpid() % 1000
    subprocess.run(["docker", "run", "-d", "--name", reg, "-p", f"127.0.0.1:{port}:5000", "registry:2"], check=True,
                   capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    exits, b = {}, None
    site = "/usr/local/lib/python3.12/site-packages"
    try:
        subprocess.run(["docker", "exec", name, "sh", "-c", f"mkdir -p /app /root/.claude && echo s3cr3t > "
                        f"/root/.claude/.credentials.json && head -c 300000 /dev/urandom > {site}/big.bin && "
                        f"echo X=1 > {site}/mypkg.py && rm /etc/debian_version"], check=True)
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        cfg = {"provider": "docker", "slots": 1, "image": "sandbox", "keep_warm": 0, "env_push_min_mb": 0.1,
               "registry": {"repo": f"127.0.0.1:{port}/gcenv"}}
        b = remote.PodBackend("sim", cfg, 1000, str(tmp_path), str(tmp_path), f"gctest{os.getpid()}",
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local,
                              provider=NoSnapshots(dict(cfg, _name="sim")))
        sb = await local.inspect(name)
        check = ("python3 -c 'import mypkg; print(mypkg.X)'; wc -c < " + site + "/big.bin; "
                 "test -e /etc/debian_version && echo debian-version-back; cat /root/.claude/.credentials.json 2>&1; true")

        async def job(jid, lid):
            l = dict(lease(lid, ["sim:0"]), sandbox=name)
            b.lease_granted(l)
            await b.start(jid, lid, ["sim:0"], sb, ["sh", "-c", check], "/app", {}, "", snapshot=True)
            for _ in range(150):
                if jid in exits:
                    break
                await asyncio.sleep(0.2)
            m = next(m for m in b.machines.values() if m.lease == lid)
            b.lease_ended(l)
            await asyncio.gather(*b._terminating, return_exceptions=True)
            return exits[jid], open(b.log_path(jid)).read(), m

        code, out, m1 = await job(1, 31)
        assert code == (0, None) and out.startswith("1\n300000\n") and "s3cr3t" not in out and not m1.env
        for _ in range(300):   # baked and pushed in the background
            if "u/a1" in b.envs:
                break
            await asyncio.sleep(0.2)
        e = b.envs["u/a1"]
        assert e["kind"] == "sandbox" and e["ref"].startswith(f"127.0.0.1:{port}/gcenv:")

        subprocess.run(["docker", "exec", name, "sh", "-c", f"echo X=2 > {site}/mypkg.py"], check=True)
        sent = []
        real_tar = remote.tar_paths

        async def spy(container, base, paths, out_path):
            sent.append((base, sorted(paths)))
            await real_tar(container, base, paths, out_path)
        remote.tar_paths = spy
        try:
            code, out, m2 = await job(2, 32)
        finally:
            remote.tar_paths = real_tar
        assert code == (0, None) and out.startswith("2\n300000\n") and "debian-version-back" not in out
        assert "s3cr3t" not in out and m2.env == e["ref"]
        root_sent = [p for base, ps in sent if base == "/" for p in ps]
        assert root_sent and all("big.bin" not in p for p in root_sent), root_sent   # the image had it
    finally:
        for c in (name, reg):
            subprocess.run(["docker", "rm", "-f", c], capture_output=True)
        if b:
            for mid in list(b.machines):
                subprocess.run(["docker", "rm", "-f", mid], capture_output=True)
        subprocess.run(["sh", "-c", f"docker images -q '127.0.0.1:{port}/gcenv' | xargs -r docker rmi -f"],
                       capture_output=True)


def test_secrets_never_leave_with_a_snapshot():
    import fnmatch
    for p in ["root/.claude/.credentials.json", "home/agent/.codex/auth.json", "root/.config/gpulake/env",
              "root/.ssh/id_ed25519", "home/u/.cache/huggingface/token", "root/.git-credentials"]:
        parts = p.split("/")
        assert any(fnmatch.fnmatch("/".join(parts[:i]), pat) for pat in remote.SECRET_PATHS
                   for i in range(1, len(parts) + 1)), p


async def test_submitted_job_requeued_when_its_machine_fails(tmp_path):
    """A rented machine that fails to start does not fail the job: it waits in the queue, in its place."""
    from gpulake.coordinator import Principal
    from gpulake.runner import FakeRunner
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
    from gpulake.coordinator import Principal
    from gpulake.coordinator import ApiError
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
    from gpulake.runner import DockerRunner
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
                                      "reuse_env": False, "registry": {"repo": f"127.0.0.1:{port}/gcsb"}},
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
        await asyncio.gather(*b._terminating, return_exceptions=True)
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
    assert not [f for f in os.listdir("/tmp") if f.startswith(".gpulake-in-") or f.startswith(".gpulake-out-")]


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
    assert (mid, made) == ("sb-1", [("A10G", {"gpulake": "gc-modal-L1"})]) and time.monotonic() - t0 < 5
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
    from gpulake.coordinator import Principal
    other = Principal("u", "other", "t-o", None)
    return [c.request(other, 1, 1, "") for _ in range(2)], other


async def _cloud_job(tmp_path):
    from gpulake.coordinator import Principal
    from gpulake.runner import FakeRunner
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
    from gpulake.inventory import NoGpuInventory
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
    from gpulake.coordinator import Principal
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
    from gpulake import inventory

    def broken():
        raise RuntimeError("NVML Shared Library Not Found")
    monkeypatch.setattr(inventory, "NvmlInventory", broken)
    assert inventory.local_inventory("auto").gpus() == []
    assert isinstance(inventory.local_inventory(False), inventory.NoGpuInventory)
    with pytest.raises(SystemExit):
        inventory.local_inventory(True)


async def test_remote_job_syncs_extra_directories_up_and_back(tmp_path):
    """A grader on a rented machine: its /tests go up, the reward it writes under /logs/verifier comes back."""
    from gpulake.runner import DockerRunner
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
    from gpulake.coordinator import Principal
    from gpulake.runner import FakeRunner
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


# ---------------------------------------------------------------------------- owned servers over SSH (provider ssh)
OBS = """0, GPU-a, NVIDIA L40, 0, 46068, 0, 8.9, 2490
1, GPU-b, NVIDIA L40, 30000, 46068, 97, 8.9, 2490
2, GPU-c, NVIDIA L40, 900, 46068, 40, 8.9, 2490
#apps
GPU-b,4242,29990,-
GPU-c,777,880,%s
#ours
%s gc-own-L7
"""
CID = "c" * 64


class FakeServer:
    """What an SSH-reached server answers: one with three L40s; GPU 1 is busy with someone else's host process,
    GPU 2 runs a process in our machine container for lease 7."""
    target = "gpubox"

    def __init__(self):
        self.cmds, self.used = [], {0: 0, 1: 30000, 2: 900}

    def argv(self, cmd):   # commands in a machine container: succeed without running anything
        return ["sh", "-c", "true", cmd]

    async def run(self, cmd, timeout=120, stdin_file=None):
        self.cmds.append(cmd)
        if cmd.startswith("nvidia-smi --query-gpu=index,uuid"):
            return 0, OBS % (CID, CID), ""
        if cmd.startswith("nvidia-smi --query-gpu=index,memory.used"):
            return 0, "".join(f"{i}, {m}\n" for i, m in self.used.items()), ""
        if cmd.startswith("docker image inspect"):
            return 0, "", ""
        if cmd.startswith("docker inspect"):
            return 0, "true\n", ""
        return 0, "", ""


def owned_backend(tmp_path, server, gpus=(0, 1, 2), **cfg):
    c = {"provider": "ssh", "host": "gpubox", "gpus": list(gpus), "keep_warm": "10m", "image": "img"} | cfg
    b = remote.PodBackend("own", c, 1000, str(tmp_path), str(tmp_path), "gc", on_exit=lambda *a: None)
    b.provider.conn = server
    return b


async def test_owned_server_reports_every_gpu_and_whose_processes_run_there(tmp_path):
    b = owned_backend(tmp_path, FakeServer())
    assert b.slots == ["own:0", "own:1", "own:2"] and b.owned
    assert all(g.mem_used_mib >= 10**9 for g in b.gpus())   # not seen yet: never handed out
    b.machines["gc-own-L7"] = remote.Machine("gc-own-L7", ["own:2"], "u/a", "img", lease=7, state="ready")
    await b._observe()
    g = {x.uuid: x for x in b.gpus()}
    assert g["own:0"].name == "NVIDIA L40" and g["own:0"].mem_total_mib == 46068 and not g["own:0"].pids
    assert g["own:1"].util == 97 and len(g["own:1"].pids) == 1          # someone else's: the GPU is busy
    (p1,), (p2,) = g["own:1"].pids, g["own:2"].pids
    assert p1 >= 1 << 32 and p1 & 0xffffffff == 4242                    # namespaced: never this host's pid 4242
    be = Backends(FakeInventory(0), None, [b])
    assert await be.attribute([p1, p2]) == {p1: None, p2: 7}            # ours: by the container it runs in
    b.observed_at -= 3600                                               # the server stopped answering
    assert all(x.mem_used_mib >= 10**9 for x in b.gpus())


async def test_owned_server_machine_gets_exactly_the_leased_gpus_and_never_a_busy_one(tmp_path):
    srv = FakeServer()
    b = owned_backend(tmp_path, srv, gpus=(4, 7, 9))      # slots own:0..2 are the server's GPUs 4, 7, 9
    srv.used = {4: 0, 7: 0, 9: 5000}
    mid, cost = await b.provider.create("gc-own-L3", 2, "img", "", slots=["own:0", "own:1"])
    run = next(c for c in srv.cmds if c.startswith("docker run"))
    assert "--gpus '\"device=4,7\"'" in run and "gpulake.machine.gpus=4,7" in run and (mid, cost) == ("gc-own-L3", 0.0)
    with pytest.raises(RunnerError, match="no free GPU"):
        await b.provider.create("gc-own-L4", 1, "img", "", slots=["own:2"])
    st = await b.provider.status(mid)
    assert st["state"] == "running" and "docker exec -i gc-own-L3 sh -c" in st["transport"].argv("nvidia-smi")[-1]


async def test_coordinator_never_grants_an_owned_gpu_someone_else_uses(tmp_path):
    from gpulake.coordinator import Principal
    b = owned_backend(tmp_path, FakeServer())
    await b._observe()
    cfg = deep_merge(DEFAULTS, {"pool": {"initial": ["own:0", "own:1", "own:2"], "settle": "0s"},
                                "server": {"db": str(tmp_path / "c.db"), "log_dir": str(tmp_path)},
                                "policy": {"claim_deadline": 0}})

    class Local:
        attach_grace = 15

        async def stop(self, name):
            pass
    be = Backends(FakeInventory(0), Local(), [b])
    c = Coordinator(cfg, Store(cfg["server"]["db"]), be, be)
    c.refresh_inventory()
    v = c.request(Principal("u", "a", "t-a", None), 1, 1)
    assert v["state"] == "granted" and v["gpu_uuids"] == ["own:0"]       # own:1 someone else's, own:2 in use
    q = c.request(Principal("u", "b", "t-b", None), 1, 1)
    assert q["state"] == "queued"
    await settle(b)


# A real server: GPULAKE_TEST_SSH_HOST=user@host GPULAKE_TEST_SSH_GPUS=8,9 (two idle GPUs there; Docker with
# the NVIDIA runtime; GPULAKE_TEST_SSH_IMAGE: an image there with CUDA PyTorch).
SSH_HOST = os.environ.get("GPULAKE_TEST_SSH_HOST")


@needs_docker
@pytest.mark.skipif(not SSH_HOST, reason="set GPULAKE_TEST_SSH_HOST=user@host (and GPULAKE_TEST_SSH_GPUS)")
async def test_owned_server_over_ssh_end_to_end(tmp_path):
    from gpulake.runner import DockerRunner
    user, _, host = SSH_HOST.rpartition("@")
    phys = [int(x) for x in os.environ.get("GPULAKE_TEST_SSH_GPUS", "0,1").split(",")]
    img = os.environ.get("GPULAKE_TEST_SSH_IMAGE", "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime")
    inst = f"gctest{os.getpid()}"
    name = f"gctest-sb-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    subprocess.run(["docker", "exec", name, "sh", "-c", "mkdir -p /app && echo hello > /app/in.txt"], check=True)
    exits, b, foreign = {}, None, f"{inst}-someone-else"
    try:
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=inst)
        b = remote.PodBackend("own", {"provider": "ssh", "host": host, "user": user, "gpus": phys, "image": img,
                                      "keep_warm": "0s"}, 1000, str(tmp_path), str(tmp_path), inst,
                              on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)), local=local)
        conn = b.provider.conn
        await b._observe()
        assert [g.mem_used_mib for g in b.gpus()] == [0, 0], "the test GPUs must be idle"
        # someone else's container takes the first GPU: reported busy, its process attributed to nobody
        rc, _, err = await conn.run(f"docker run -d --rm --name {foreign} --gpus device={phys[0]} {img} python -c "
                                    "\"import torch,time; x=torch.zeros(2**28, device='cuda'); time.sleep(120)\"")
        assert rc == 0, err
        for _ in range(30):
            await b._observe()
            if b.gpus()[0].pids:
                break
            await asyncio.sleep(2)
        g0 = b.gpus()[0]
        assert g0.pids and g0.mem_used_mib > 1000 and b.attribute(g0.pids) == {p: None for p in g0.pids}

        # a lease on the second GPU: its machine sees exactly that GPU; the job's process is attributed to the lease
        sb = await local.inspect(name)
        b.lease_granted(lease(7, ["own:1"]))
        job = ("import torch,os,time; x=torch.zeros(2**28, device='cuda'); "
               "print(open('in.txt').read().strip(), torch.cuda.device_count(), torch.cuda.get_device_name(0), "
               "os.environ.get('MY_SETTING'), flush=True); open('made.txt','w').write('out'); time.sleep(20)")
        assert await b.start(1, 7, ["own:1"], sb, ["python", "-c", job], "/app", {"MY_SETTING": "s3"}, "") == "own/j1"
        seen = {}
        for _ in range(30):
            await b._observe()
            g1 = b.gpus()[1]
            seen = b.attribute(g1.pids)
            if seen:
                break
            await asyncio.sleep(1)
        assert seen and set(seen.values()) == {7}
        for _ in range(120):
            if 1 in exits:
                break
            await asyncio.sleep(0.5)
        assert exits[1] == (0, None)
        out = open(b.log_path(1)).read()
        assert out.startswith("hello 1 NVIDIA") and out.rstrip().endswith("s3"), out
        assert subprocess.run(["docker", "exec", name, "cat", "/app/made.txt"], capture_output=True,
                              text=True).stdout == "out"
        b.lease_ended(lease(7, ["own:1"]))   # keep_warm 0: the container on the server goes
        await asyncio.gather(*b._terminating, return_exceptions=True)
        assert await b.provider.list(b.prefix) == []
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if b:
            await b.provider.conn.run(f"docker rm -f {foreign} $(docker ps -aq --filter name={b.prefix}) "
                                      ">/dev/null 2>&1; true")


async def test_runpod_uses_rest_v2_and_tries_each_gpu_type():
    """RunPod retired REST v1 (rest.runpod.io: NXDOMAIN since 2026-11-15). v2 takes one GPU type per pod, a nested
    body, an entrypoint override; a pod is reached over its direct 22/tcp mapping."""
    calls = []
    rp = remote.RunPod.__new__(remote.RunPod)
    rp.cfg = {"_name": "runpod", "_key": "/k", "gpu_type": ["NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 4090"],
              "cloud_type": ["COMMUNITY", "SECURE"], "min_cuda": "13.0", "min_ram_gb": 60, "disk_gb": 40}

    async def req(method, url, body=None, ok=None):
        calls.append((method, url, body))
        if method == "POST":
            if body["gpu"]["id"].endswith("5090"):
                raise RunnerError(f"POST {url}: HTTP 400: " + '{"detail":"There are no longer any instances available with the requested specifications. Please refresh and try again.","status":400}')
            return 201, {"id": "pod1", "cost": 0.34}
        if url.endswith("/pods/pod1"):
            return 200, {"id": "pod1", "status": "RUNNING", "ssh": {
                "proxy": {"host": "ssh.runpod.io", "port": 22, "username": "x"},
                "direct": {"host": "5.6.7.8", "port": 40022, "username": "root"}}}
        return 404, None
    rp.req = req
    mid, cost = await rp.create("gl-L1", 1, "zhuomingchen/flux2-klein-server:1", "ssh-ed25519 K",
                                opts={"env": {"FLUX2_MODEL": "9B"}, "disk_gb": 80})
    assert (mid, cost) == ("pod1", 0.34)
    posts = [c for c in calls if c[0] == "POST"]
    assert all(c[1] == "https://api.runpod.io/v2/pods" for c in posts)
    assert [(c[2]["gpu"]["id"][-4:], c[2]["cloud"]) for c in posts] == [("5090", "COMMUNITY"), ("5090", "SECURE"),
                                                                         ("4090", "COMMUNITY")]
    b = posts[-1][2]
    assert b["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": "13.0", "minRamPerGpu": 60}
    assert b["disk"] == 80 and b["ports"] == ["22/tcp"] and b["entrypoint"] == ["bash", "-c"]
    assert b["env"] == {"FLUX2_MODEL": "9B", "PUBLIC_KEY": "ssh-ed25519 K",
                        "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,video,graphics"}   # NVENC / OptiX libraries
    assert "gpuTypeIds" not in b and "imageName" not in b
    s = await rp.status("pod1")
    assert s["state"] == "running" and (s["transport"].host, s["transport"].port) == ("5.6.7.8", 40022)
    assert (await rp.status("gone"))["state"] == "gone"


async def test_runpod_terminate_falls_back_to_graphql_when_rest_is_unreachable():
    calls = []
    rp = remote.RunPod.__new__(remote.RunPod)
    rp.cfg = {"_name": "runpod", "_key": "/k"}

    async def req(method, url, body=None, ok=None):
        calls.append("graphql" if "graphql" in url else method)
        if "graphql" not in url:
            raise OSError("Cannot connect to host rest.runpod.io:443 [Name or service not known]")
        return 200, {"data": {"podTerminate": None}}
    rp.req = req
    await rp.terminate("abc")
    assert calls == ["DELETE", "graphql"]


def test_vast_ranking_counts_download_charges_and_prefers_fast_links():
    """Seen 2026-12-24: the cheapest RTX 4090 offers charged $16-40/TB downloaded, i.e. $1-2.4 for one 60 GB model
    server boot (more than an hour of the GPU), and many were on < 1 Gb/s links (a 10-min download)."""
    offers = [{"id": 1, "dph_total": 0.31, "inet_down_cost": 40 / 1024, "inet_down": 900},
              {"id": 2, "dph_total": 0.40, "inet_down_cost": 2.7 / 1024, "inet_down": 600},
              {"id": 3, "dph_total": 0.44, "inet_down_cost": 2.7 / 1024, "inet_down": 5500},
              {"id": 4, "dph_total": 0.60, "inet_down_cost": 0, "inet_down": 9000}]
    c = {"download_gb": 60}
    assert [o["id"] for o in remote.vast_rank(offers, c)] == [3, 2, 4, 1]   # 3: fast, within 15 % of the cheapest (2)
    assert [o["id"] for o in remote.vast_rank(offers, dict(c, prefer_fast_mbps=0))] == [2, 3, 4, 1]
    assert [o["id"] for o in remote.vast_rank(offers, {"prefer_fast_mbps": 0})] == [1, 2, 3, 4]   # no download hint
    assert remote._download_cost(offers[0], c) == 40 / 1024 * 60
    assert remote._excluded_country({"geolocation": "Henan, CN"}, {})
    assert not remote._excluded_country({"geolocation": "Henan, CN"}, {"exclude_countries": []})
    assert not remote._excluded_country({"geolocation": "Texas, US"}, {})


async def test_vast_create_filters_hosts_by_image_needs():
    seen = {}
    v = remote.Vast.__new__(remote.Vast)
    v.cfg = {"_name": "vast", "_key": "/k", "gpu_type": "RTX 4090", "max_tb_cost": 10, "min_cuda": 13.0}

    async def req(method, url, body=None, ok=None):
        if url.endswith("/bundles/"):
            seen["q"] = body
            return 200, {"offers": [
                {"id": 7, "dph_total": 0.30, "inet_down_cost": 0.001, "inet_down": 1000, "reliability2": 0.99,
                 "geolocation": "Sichuan, CN"},
                {"id": 8, "dph_total": 0.42, "inet_down_cost": 0.003, "inet_down": 3000, "reliability2": 0.99,
                 "geolocation": "Texas, US"}]}
        if "/asks/" in url:
            seen["rented"] = url.split("/")[-2]
            seen["body"] = body
            return 200, {"success": True, "new_contract": 555}
        return 200, {}
    v.req = req
    mid, cost, once = await v.create("gl-L2", 1, "img:1", "ssh-ed25519 K",
                                     opts={"min_ram_gb": 64, "download_gb": 60, "disk_gb": 120, "env": {"A": "1"}})
    q = seen["q"]
    assert q["gpu_name"] == {"in": ["RTX 4090"]}
    assert q["cpu_ram"] == {"gte": 64000} and q["inet_down_cost"] == {"lte": 10 / 1024}
    assert q["disk_space"] == {"gte": 120} and q["cuda_max_good"] == {"gte": 13.0}
    assert seen["rented"] == "8" and mid == "555" and cost == 0.42 and abs(once - 0.18) < 1e-9   # not the CN host
    assert seen["body"]["env"] == {"A": "1"} and seen["body"]["disk"] == 120


async def test_vast_search_takes_a_list_of_cards():
    """Seen 2026-12-28: gpu_type [RTX 5090, RTX 4090] was sent as {"eq": [...]}: no offer ever, a film waited on it"""
    seen = {}
    v = remote.Vast.__new__(remote.Vast)
    v.cfg = {"_name": "vast", "_key": "/k", "gpu_type": ["RTX 5090", "RTX 4090"], "max_price_per_hour": 2.0}

    async def req(method, url, body=None, ok=None):
        seen["q"] = body
        return 200, {"offers": []}
    v.req = req
    with pytest.raises(RunnerError, match="no rentable offer of 1x RTX 5090 / RTX 4090 "):
        await v.create("gl-L1", 1, "img:1", "ssh-ed25519 K")
    assert seen["q"]["gpu_name"] == {"in": ["RTX 5090", "RTX 4090"]}


async def test_machine_whose_cuda_does_not_initialize_is_failed():
    """Seen on a RunPod RTX 4090 host: nvidia-smi listed the GPU, every CUDA program failed (cuInit 999)."""
    b = remote.PodBackend.__new__(remote.PodBackend)
    b.cfg, b.owned, b.name = {"provider": "runpod"}, False, "rp"
    m = remote.Machine(id="m1", slots=["x:0"], owner="u/a", image="img", lease=1)

    class T:
        def __init__(self, out):
            self.out = out

        async def run(self, cmd, stdin=None, stdin_file=None, stdout_file=None, timeout=120):
            assert "cuInit" in cmd
            return 0, self.out, ""
    with pytest.raises(RunnerError, match="cuInit 999"):
        await b._cuda_check(m, T("cuInit 999 -1 0\n"))
    await b._cuda_check(m, T("cuInit 0 0 1\n"))      # works
    await b._cuda_check(m, T("cuInit 0 0 1 0\n"))    # works, context created
    with pytest.raises(RunnerError, match="cuDevicePrimaryCtxRetain 999"):   # a Vast L40S host: no context
        await b._cuda_check(m, T("cuInit 0 0 1 999\n"))
    await b._cuda_check(m, T("skip\n"))              # no python3 in the image: not checked
    b.cfg = {"cuda_check": False}
    await b._cuda_check(m, T("cuInit 999 -1 0\n"))


async def test_vast_prefers_direct_ssh_when_the_host_maps_port_22():
    v = remote.Vast.__new__(remote.Vast)
    v.cfg = {"_name": "vast", "_key": "/k"}
    inst = {"actual_status": "running", "ssh_host": "ssh5.vast.ai", "ssh_port": 12345,
            "public_ipaddr": "203.0.113.7", "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]}}

    async def req(method, url, body=None, ok=None):
        return 200, {"instances": inst}
    v.req = req
    s = await v.status("1")
    assert (s["transport"].host, s["transport"].port) == ("203.0.113.7", 40022)
    inst["ports"] = {}          # a host without direct ports: the proxy
    s = await v.status("1")
    assert (s["transport"].host, s["transport"].port) == ("ssh5.vast.ai", 12345)
    v.cfg["direct_ssh"] = False
    inst["ports"] = {"22/tcp": [{"HostPort": "40022"}]}
    assert (await v.status("1"))["transport"].host == "ssh5.vast.ai"


async def test_slow_board_is_refused_when_min_tflops_is_set():
    b = remote.PodBackend.__new__(remote.PodBackend)
    b.cfg, b.owned, b.name = {"provider": "vast", "min_bf16_tflops": 100}, False, "v"
    m = remote.Machine(id="m1", slots=["x:0"], owner="u/a", image="img", lease=1)

    class T:
        def __init__(self, out):
            self.out = out

        async def run(self, cmd, stdin=None, stdin_file=None, stdout_file=None, timeout=120):
            assert "torch" in cmd
            return 0, self.out, ""
    with pytest.raises(RunnerError, match="22 bf16 TFLOPS < min_bf16_tflops 100"):
        await b._speed_check(m, T("tflops 22.4\n"))
    await b._speed_check(m, T("tflops 180.2\n"))
    await b._speed_check(m, T("skip\n"))
    b.cfg = {"provider": "vast"}
    await b._speed_check(m, T("tflops 1\n"))   # not configured: not checked
