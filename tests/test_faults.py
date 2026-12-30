"""Fault tolerance: no backend is 100% reliable. Injected faults: a provider API that errors now and then, a backend
whose machines keep failing (circuit breaker), terminate calls that fail (a machine that may still bill), a machine
that vanishes while idle or mid-job, and a local GPU that falls off the bus."""
import asyncio
import os
import subprocess
import time

import pytest

from gpulake import remote
from gpulake.coordinator import Principal
from gpulake.runner import FakeRunner, RunnerError, Sandbox
from test_backends import FakeProvider, IMG, OkTransport, _two_locals_held, backend, coordinator, lease, settle

LOST = remote.LOST


class Flaky(FakeProvider):
    """Fails the first `create_errors` creates with the given errors, then works; terminate fails `term_fail` times."""
    def __init__(self, create_errors=(), term_fail=0):
        super().__init__()
        self.create_errors, self.term_fail = list(create_errors), term_fail
        self.gone, self.creates = set(), 0

    async def create(self, name, gpus, image, pubkey, pull_auth=None):
        self.creates += 1
        if self.create_errors:
            raise RunnerError(self.create_errors.pop(0))
        return await super().create(name, gpus, image, pubkey, pull_auth)

    async def status(self, mid):
        if mid in self.gone or mid in self.terminated:
            return {"state": "gone", "transport": None, "detail": "preempted by the host"}
        return {"state": "running", "transport": OkTransport(), "detail": ""}

    async def terminate(self, mid):
        if self.term_fail:
            self.term_fail -= 1
            raise RunnerError("HTTP 503: service unavailable")
        await super().terminate(mid)


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(remote, "RETRY_DELAYS", (0, 0))


def test_transient_errors_are_retried_capacity_errors_are_not():
    assert remote.transient(RunnerError("POST /pods: HTTP 502: bad gateway"))
    assert remote.transient(asyncio.TimeoutError())
    assert not remote.transient(RunnerError("HTTP 500: There are no longer any instances available"))
    assert not remote.transient(RunnerError("HTTP 400: invalid gpu type"))


async def test_a_transient_create_error_is_retried_then_the_machine_comes_up(tmp_path):
    p = Flaky(create_errors=["HTTP 503: upstream connect error"])
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["cloud:0"]))
    await settle(b)
    assert p.creates == 2 and b.failures == 0 and b.allocatable()
    assert [m.state for m in b.machines.values()] == ["ready"]


async def test_repeated_failures_back_off_longer_each_time_and_success_resets(tmp_path):
    p = Flaky(create_errors=["no longer any instances"] * 3)
    b = backend(tmp_path, p, fail_cooldown="1m", max_fail_cooldown="3m")
    cool = []
    for k in range(3):
        b.lease_granted(lease(10 + k, ["cloud:0"]))
        await settle(b)
        b.lease_ended(lease(10 + k, ["cloud:0"]))
        cool.append(b.cooldown())
        assert not b.allocatable()
        b._failed_at -= b.cooldown() + 1         # the cool-down passes: one more attempt is allowed
        assert b.allocatable()
    assert cool == [60, 120, 180] and p.creates == 3   # capacity errors: not retried at once; capped at 3 min
    h = b.health()
    assert h["failures"] == 3 and "no longer any instances" in h["last_error"]
    b.lease_granted(lease(20, ["cloud:0"]))      # works now: healthy again
    await settle(b)
    assert b.failures == 0 and b.health()["ok"]


async def test_an_account_without_credit_is_tried_again_every_minute(tmp_path):
    """a film waited 40 min after its owner had added credit: the refusals had doubled the back-off (2026-12-30)"""
    no = 'PUT https://x/asks/1/: HTTP 400: {"error":"insufficient_credit","msg":"Your account lacks credit"}'
    p = Flaky(create_errors=[no] * 4)
    b = backend(tmp_path, p, fail_cooldown="5m")
    for k in range(4):
        b.lease_granted(lease(10 + k, ["cloud:0"]))
        await settle(b)
        b.lease_ended(lease(10 + k, ["cloud:0"]))
        assert b.cooldown() == 60 and b.failures == 1 and not b.allocatable() and not b.avoid
        b._failed_at -= 61
    b._save()
    again = backend(tmp_path, p, fail_cooldown="5m")      # a restart remembers what it was
    assert again.cooldown() == 60
    b.lease_granted(lease(20, ["cloud:0"]))               # credit was added
    await settle(b)
    assert b.failures == 0 and b.health()["ok"]


async def test_a_terminate_that_fails_is_retried_until_it_is_confirmed_even_after_a_restart(tmp_path):
    p = Flaky(term_fail=7)                       # 5 immediate tries fail, then two more ticks
    b = backend(tmp_path, p, keep_warm=0)
    b.lease_granted(lease(1, ["cloud:0"]))
    await settle(b)
    mid = next(iter(b.machines))
    orig = asyncio.sleep

    async def quick(s):
        await orig(0)
    remote.asyncio.sleep, saved = quick, remote.asyncio.sleep
    try:
        b.lease_ended(lease(1, ["cloud:0"]))
        await asyncio.gather(*b._terminating)
        assert b.zombies == {mid} and b.health()["unterminated_machines"] == [mid]
        b2 = backend(tmp_path, p, keep_warm=0)    # the coordinator restarts: it still knows
        assert b2.zombies == {mid}
        for _ in range(3):
            b2._last_tick = 0
            b2._reconciled = True
            await b2.tick()
        assert not b2.zombies and mid in p.terminated
    finally:
        remote.asyncio.sleep = saved


async def test_an_idle_machine_that_vanishes_is_noticed_and_counted(tmp_path):
    p = Flaky()
    b = backend(tmp_path, p, keep_warm="10m")
    b.lease_granted(lease(1, ["cloud:0"]))
    await settle(b)
    b.lease_ended(lease(1, ["cloud:0"]))
    mid = next(iter(b.machines))
    p.gone.add(mid)                              # preempted while warm
    b._reconciled, b._last_tick, b._last_health = True, 0, 0
    await b.tick()
    assert mid not in b.machines and b.failures == 1


async def test_an_interactive_lease_whose_machine_is_lost_gets_other_gpus_same_id(tmp_path):
    p = Flaky()
    cloud = backend(tmp_path, p)
    c = coordinator(tmp_path, [cloud])
    held, other = _two_locals_held(c)
    a = Principal("u", "a", "t-a", None)
    v = c.request(a, 1, 1, "interactive")
    assert v["gpu_uuids"][0].startswith("cloud:")
    await settle(cloud)
    mid = next(iter(cloud.machines))
    p.gone.add(mid)
    cloud._reconciled, cloud._last_tick, cloud._last_health = True, 0, 0
    await cloud.tick()                           # health check: gone -> lost -> the lease goes back in line
    for _ in range(5):
        await asyncio.sleep(0.01)
    lid = int(v["lease_id"][1:])
    assert c.store.lease(lid)["state"] == "queued"
    c.release(other, held[0]["lease_id"])        # a local GPU frees up: the same lease gets it
    for _ in range(20):
        await asyncio.sleep(0.01)
    l = c.store.lease(lid)
    assert l["state"] == "granted" and l["gpu_uuids"][0].startswith("GPU-")
    assert any("was lost" in w and "same lease id" in w for w in c.lease_view(l)["warnings"])


async def test_a_submitted_job_whose_machine_is_lost_is_rerun_on_other_gpus(tmp_path):
    p = Flaky()
    cloud = backend(tmp_path, p)
    c = coordinator(tmp_path, [cloud])
    local = FakeRunner(on_exit=c.on_job_exit)
    local.sandboxes["sb1"] = Sandbox("sb1id", "sb1", "img", "/app", "", [], mounts=["/app"])
    local.prune_logs = lambda *a, **kw: None
    c.runner.local = local
    a = Principal("u", "a", "t-a", "sb1")
    v = await c.submit(a, 1, 0.5, ["python", "-c", "print(1)"])
    jid = int(v["job_id"][1:])
    for _ in range(20):
        await asyncio.sleep(0.01)
    j = c.store.job(jid)
    first = c.store.lease(j["lease_id"])["gpu_uuids"]
    assert j["state"] == "running"
    c.on_job_exit(jid, None, LOST + "the machine m1 was unreachable for 3 min")   # what a watcher reports
    for _ in range(20):
        await asyncio.sleep(0.01)
    j = c.store.job(jid)
    view = c.job_view(j)
    again = c.store.lease(j["lease_id"])["gpu_uuids"]
    assert j["state"] == "running" and again != first             # rerun, and not on the GPUs it was lost on
    assert view["attempts"] == 2 and "unreachable" in view["rerun_because"]
    # lost again, and again: after retry_lost (2) reruns it ends as lost
    c.on_job_exit(jid, None, LOST + "again")
    for _ in range(10):
        await asyncio.sleep(0.01)
    c.on_job_exit(jid, None, LOST + "and again")
    for _ in range(10):
        await asyncio.sleep(0.01)
    assert c.store.job(jid)["state"] == "lost" and c.store.job(jid)["attempts"] == 2


async def test_a_local_gpu_that_falls_off_the_bus_is_not_scheduled(tmp_path):
    from test_core import make
    c, clock, inv, _ = make(pool=(0, 1))
    gone = inv.state.pop("GPU-fake-0")
    await c.tick()
    a = Principal("u", "a", "t-a", None)
    v = c.request(a, 1, 1)
    assert v["gpu_uuids"] == ["GPU-fake-1"]
    b = c.request(Principal("u", "b", "t-b", None), 1, 1)
    assert b["state"] == "queued"
    assert any("GPU 0: not visible to the GPU driver" in w for w in b["waiting_for"])
    inv.state["GPU-fake-0"] = gone               # back (driver reset)
    await c.tick()
    assert c.store.lease(int(b["lease_id"][1:]))["state"] == "granted"


async def test_a_machine_killed_mid_job_is_detected_end_to_end(tmp_path):
    """Real remote path (docker provider): the machine container is removed while the job runs."""
    from gpulake.runner import DockerRunner
    name = f"gctest-chaos-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    exits, b = {}, None
    try:
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctest{os.getpid()}")
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": IMG, "keep_warm": 0,
                                      "lost_after": "20s"}, 1000, str(tmp_path), str(tmp_path),
                              f"gctestc{os.getpid()}", on_exit=lambda j, code, err: exits.__setitem__(j, (code, err)),
                              local=local)
        lost = []
        b.set_on_lost(lambda lid, why: lost.append(lid))
        sb = await local.inspect(name)
        b.lease_granted(lease(5, ["sim:0"]))
        await b.start(1, 5, ["sim:0"], sb, ["sh", "-c", "echo started; sleep 300"], "/tmp", {}, "")
        await asyncio.sleep(2)
        mid = next(iter(b.machines))
        subprocess.run(["docker", "rm", "-f", mid], capture_output=True)   # the host dies
        t0 = time.time()
        for _ in range(300):
            if 1 in exits:
                break
            await asyncio.sleep(0.2)
        code, err = exits[1]
        assert code is None and err.startswith(LOST) and time.time() - t0 < 40
        assert lost == [5] and b.failures == 1 and mid not in b.machines
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if b:
            await b.shutdown()
            for m in list(b.machines):
                subprocess.run(["docker", "rm", "-f", m], capture_output=True)


async def test_a_command_on_a_lease_being_moved_waits_for_its_new_gpus(tmp_path):
    p = Flaky()
    cloud = backend(tmp_path, p)
    c = coordinator(tmp_path, [cloud])
    local = FakeRunner(on_exit=c.on_job_exit)
    local.sandboxes["sb1"] = Sandbox("sb1id", "sb1", "img", "/app", "", [], mounts=["/app"])
    local.prune_logs = lambda *a, **kw: None
    c.runner.local = local
    held, other = _two_locals_held(c)
    a = Principal("u", "a", "t-a", "sb1")
    v = c.request(a, 1, 1, "interactive")
    await settle(cloud)
    p.gone.add(next(iter(cloud.machines)))
    cloud._reconciled, cloud._last_tick, cloud._last_health = True, 0, 0
    await cloud.tick()
    for _ in range(5):
        await asyncio.sleep(0.01)
    run = asyncio.ensure_future(c.submit_job(a, v["lease_id"], ["nvidia-smi"], detach=True))
    for _ in range(10):
        await asyncio.sleep(0.01)
    assert not run.done()                          # waits instead of "L.. is queued"
    c.release(other, held[0]["lease_id"])
    j = await asyncio.wait_for(run, 10)
    assert j["state"] == "running" and j["lease_id"] == v["lease_id"]


async def test_an_unreachable_machine_the_provider_still_lists_is_declared_lost(tmp_path):
    """The provider says `running`, but the machine does not answer (a hung host): lost after lost_after."""
    class Dead(remote.Transport):
        async def run(self, cmd, **kw):
            return 255, "", "ssh: connect to host: Connection timed out"
    class Hung(Flaky):
        dead = False

        async def status(self, mid):
            s = await super().status(mid)
            return dict(s, transport=Dead()) if self.dead and s["state"] == "running" else s
    p = Hung()
    b = backend(tmp_path, p, lost_after="1s")
    exits = {}
    b.on_exit = lambda j, code, err: exits.__setitem__(j, (code, err))
    b.lease_granted(lease(3, ["cloud:0"]))
    await settle(b)
    m = next(iter(b.machines.values()))
    p.dead = True
    b._transport[m.id] = Dead()
    b.jobs[7] = remote.RJob(7, m.id, 3, "/app", "sb", "")
    orig = asyncio.sleep

    async def quick(s):
        await orig(min(s, 0.3))
    remote.asyncio.sleep, saved = quick, remote.asyncio.sleep
    try:
        await asyncio.wait_for(b._wait(7), 20)
    finally:
        remote.asyncio.sleep = saved
    code, err = exits[7]
    assert code is None and err.startswith(LOST) and "unreachable" in err and b.failures == 1


async def test_sdk_errors_from_a_vanished_modal_sandbox_look_like_a_dropped_connection():
    class SB:
        object_id = "sb-1"

        class exec:
            @staticmethod
            async def aio(*a, **kw):
                raise RuntimeError("Modal Sandbox is shutting down.")
    rc, out, err = await remote.ModalTransport(SB()).run("true")
    assert rc == 255 and "shutting down" in err


async def test_a_local_gpu_that_fails_to_start_a_job_sits_out_and_the_job_runs_elsewhere(tmp_path):
    from test_core import make
    c, clock, inv, runner = make(pool=(0, 1))
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/app", "", [], ["/app"])
    runner.fail_start, runner.fail_once = "nvidia-container-cli: initialization error: nvml error: unknown error", True
    a = Principal("alice", "a1", "h", "sb1")
    v = await c.submit(a, 1, 0.1, ["true"])
    for _ in range(20):
        await asyncio.sleep(0.01)
    gpus = [s["gpus"][0] for s in runner.started]
    j = c.store.job(int(v["job_id"][1:]))
    assert len(gpus) == 2 and gpus[0] != gpus[1] and j["state"] == "running"   # rerun on the other GPU
    b = c.request(Principal("alice", "b", "h", None), 1, 0.1)
    assert b["state"] == "queued"                    # the faulty GPU sits out
    assert any("failed to start a job" in w for w in b["waiting_for"])
    clock.advance(11 * 60)
    await c.tick()
    assert c.store.lease(int(b["lease_id"][1:]))["state"] == "granted"


async def test_a_lost_machine_costs_a_short_cooldown_and_the_rerun_may_use_the_same_slot(tmp_path):
    """Seen with the chaos monkey: a job pinned to --backend runpod (one slot) had nowhere to go after its pod
    was killed. The slot gets a new machine after a short cool-down."""
    p = Flaky()
    b = backend(tmp_path, p, slots=1, fail_cooldown="5m", lost_cooldown="1m")
    b.lease_granted(lease(1, ["cloud:0"]))
    await settle(b)
    b._machine_lost(next(iter(b.machines.values())), "preempted")
    assert b.cooldown() == 60 and b.failures == 1
    (tmp_path / "c").mkdir()
    c = coordinator(tmp_path / "c", [backend(tmp_path / "c", Flaky())])
    l = {"id": 99, "user": "u", "agent": "a", "want_backends": None, "want_gpu_type": None}
    c._avoid[99] = {"GPU-fake-0"}
    assert c._fit(["GPU-fake-0", "GPU-fake-1"], 1, l) == ["GPU-fake-1"]   # others first
    assert c._fit(["GPU-fake-0"], 1, l) == ["GPU-fake-0"]                  # but not instead of running at all


async def test_a_lease_does_not_expire_while_its_machine_is_still_starting(tmp_path):
    """Seen: Modal took longer to find a GPU than a 1-minute job's limit; the job was cancelled unstarted."""
    from test_backends import SlowBootProvider
    cloud = backend(tmp_path, SlowBootProvider())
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
    v = await c.submit(a, 1, 0.02, ["true"])                   # 72 s limit
    jid = int(v["job_id"][1:])
    for _ in range(20):
        await asyncio.sleep(0.01)
    l = c.store.lease(c.store.job(jid)["lease_id"])
    c.store.update_lease(l["id"], expires=time.time() - 600)   # long past its limit, machine still booting
    await c.tick()
    assert c.store.lease(l["id"])["state"] == "granted" and c.store.job(jid)["state"] == "starting"


def test_a_lost_docker_stop_is_followed_by_a_kill(monkeypatch, tmp_path):
    """On a slow Docker daemon `docker stop` can time out with the container still running: the job would then
    never exit and its GPUs would stay held. The runner checks, and kills it until Docker reports it stopped."""
    from gpulake import runner as rmod
    calls, state = [], {"running": True, "kills": 0}

    async def fake_sh(*args, timeout=60):
        calls.append(args[1])
        if args[1] == "stop":
            return -1, "", "timeout after 45s: docker stop -t"
        if args[1] == "inspect":
            return 0, "true\n" if state["running"] else "false\n", ""
        if args[1] == "kill":
            state["kills"] += 1
            state["running"] = state["kills"] < 2      # the first kill is lost too
            return 0, "", ""
        return 0, "", ""

    async def no_sleep(s):
        pass

    monkeypatch.setattr(rmod, "sh", fake_sh)
    monkeypatch.setattr(rmod.asyncio, "sleep", no_sleep)
    r = rmod.DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance="gctest-stop")
    asyncio.run(r.stop("gpulake-j1"))
    assert calls == ["stop", "inspect", "kill", "inspect", "kill", "inspect"] and not state["running"]

    calls.clear(); state.update(running=False)
    asyncio.run(r.stop("gpulake-j2"))           # a normal stop: one check, no kill
    assert calls == ["stop", "inspect"]


def test_a_timed_out_docker_run_is_reaped_and_retried_under_a_new_name(monkeypatch, tmp_path):
    """On a busy Docker host `docker run` can time out on the client while the daemon still creates the container
    afterwards (lovelace, 2026-11-26: a `Created` container left for hours). The runner keeps removing that
    attempt's container for a while, and the next attempt of the job uses its own name, so the late removal can
    never hit it. A start that succeeds reports how long it took (boot_wait) so the coordinator can move the
    lease's clock."""
    from gpulake import runner as rmod
    calls, created = [], {"late": False}

    async def fake_sh(*args, timeout=60):
        calls.append(args)
        if args[:2] == ("docker", "run"):
            name = args[args.index("--name") + 1]
            if name.endswith("-j7"):          # the first attempt: the client times out
                return -1, "", "timeout after 600s: docker run -d"
            return 0, "c0ffee" + "0" * 58 + "\n", ""
        if args[:3] == ("docker", "rm", "-f"):
            if created["late"]:
                created["late"] = False
                return 0, args[3] + "\n", ""   # it existed by now: removed
            return 1, "", "Error: No such container"
        return 0, "", ""

    async def no_sleep(s):
        created["late"] = True                 # the daemon creates the timed-out container meanwhile

    monkeypatch.setattr(rmod, "sh", fake_sh)
    sb = rmod.Sandbox("id-sb", "sb", "img", "/w", "", [], ["/w"], ["172.18.0.2"])

    async def go():
        r = rmod.DockerRunner({"start_timeout": 600}, str(tmp_path), on_exit=lambda *a: None, instance="gct")
        monkeypatch.setattr(r, "_watch", lambda *a, **kw: None)
        with pytest.raises(rmod.RunnerError):
            await r.start(7, 1, ["GPU-x"], sb, ["true"], "/w", {}, "")
        monkeypatch.setattr(rmod.asyncio, "sleep", no_sleep)
        await asyncio.gather(*r._reapers)
        name2 = await r.start(7, 1, ["GPU-x"], sb, ["true"], "/w", {}, "")
        return r, name2

    r, name2 = asyncio.run(go())
    rms = [a[3] for a in calls if a[:3] == ("docker", "rm", "-f")]
    assert rms[:2] == ["gct-j7", "gct-j7"]                 # removed at once, and again once Docker created it
    assert name2 == "gct-j7-r2" and "gct-j7-r2" not in rms  # the retry has its own name and is left alone
    assert r.boot_wait(7) >= 0 and r.boot_wait(7) == 0.0    # reported once


async def test_a_job_that_cannot_use_its_machines_gpu_runs_on_another_computer(tmp_path):
    """exit code 97: the job itself says that this machine's GPU cannot run it (Blender without a usable OptiX/CUDA)"""
    cloud = backend(tmp_path, Flaky())
    c = coordinator(tmp_path, [cloud])
    local = FakeRunner(on_exit=c.on_job_exit)
    local.sandboxes["sb1"] = Sandbox("sb1id", "sb1", "img", "/app", "", [], mounts=["/app"])
    local.prune_logs = lambda *a, **kw: None
    c.runner.local = local
    said, envs = [], []

    async def starts(*a, **k):
        envs.append(a[6] or {})
        return "started"                      # (no Docker needed)
    c.runner.start = starts
    c.runner.machine_bad = lambda l, why: said.append((l["id"], why)) or True
    v = await c.submit(Principal("u", "a", "t-a", "sb1"), 1, 0.5, ["blender"], backend="cloud")
    jid = int(v["job_id"][1:])

    async def settled():
        for _ in range(500):
            await asyncio.sleep(0.01)
            if c.store.job(jid)["state"] not in ("queued", "starting"):
                break
        return c.store.job(jid)

    async def ends(code):
        c.on_job_exit(jid, code, None)
        return await settled()
    await settled()
    first = c.store.job(jid)["lease_id"]
    j = await ends(97)
    assert j["state"] == "running" and j["lease_id"] != first and said[0][0] == first
    assert [e.get("GPULAKE_MAY_MOVE") for e in envs] == ["1", "1"]
    assert "cannot use this machine" in c.job_view(j)["rerun_because"]
    assert (await ends(97))["state"] == "running"
    assert "GPULAKE_MAY_MOVE" not in envs[2]                                 # the last try: it is told to make do
    j = await ends(97)                                                       # not for ever: after two reruns it is its result
    assert j["state"] == "exited" and j["exit_code"] == 97 and len(said) == 2
