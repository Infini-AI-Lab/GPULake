"""Film-harness features: a named image per lease (backend `images` allow-lists) and dollar caps (per agent token,
per agent, per user; gpulake.spend).

Unit tests use FakeRunner, fake providers and the fake clock of test_core. The docker test (skipped without Docker
and python:3.12-slim-bookworm) runs a job on a `docker`-provider machine created from a named image.
"""
import asyncio
import json
import os
import subprocess

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gpulake import api, mcp, remote, runner as runner_mod, spend
from gpulake.backends import Backends
from gpulake.config import DEFAULTS, deep_merge, parse_images
from gpulake.coordinator import ApiError, Coordinator, Principal
from gpulake.inventory import FakeInventory
from gpulake.runner import FakeRunner, Sandbox
from gpulake.store import Store

from test_core import H, Clock, make, P   # noqa: E402
from test_endpoints import IMG, OkTransport, needs_docker, settle   # noqa: E402

FLUX = {"image": "example/flux-server:1", "env": {"MODEL": "flux2-klein"}}
H3 = {"image": "zhuomingchen/minimax-h3-video-server:pika-turbo-8", "env": {"H3_PRESET": "pika-turbo-8"},
      "disk_gb": 80}


class ImageProvider:
    """A rented-machine provider that records what each machine was created with."""

    def __init__(self, cost=3.0):
        self.created, self.terminated, self.cost, self.n = [], [], cost, 0

    async def create(self, name, gpus, image, pubkey, pull_auth=None, opts=None):
        self.n += 1
        self.created.append({"name": name, "gpus": gpus, "image": image, "opts": opts})
        return f"m{self.n}", self.cost * gpus

    async def status(self, mid):
        if mid in self.terminated:
            return {"state": "gone", "transport": None, "detail": ""}
        return {"state": "running", "transport": OkTransport(), "detail": ""}

    async def terminate(self, mid):
        self.terminated.append(mid)

    async def list(self, prefix):
        return []


def cloud_backend(tmp_path, prov, **cfg):
    c = {"slots": 1, "keep_warm": "10m", "provider": "fake", "images": {"h3-video": H3, "flux": FLUX}} | cfg
    return remote.PodBackend("cloud", c, 1000, str(tmp_path), str(tmp_path), "gc", on_exit=lambda *a: None,
                             provider=prov)


def mixed(tmp_path, prov=None, over=None, clock=None, db=None, **bcfg):
    """Two local GPUs (FakeRunner; `local.images` has flux) and one rented slot `cloud:0`."""
    cfg = deep_merge(DEFAULTS, {"pool": {"initial": [0, 1, "cloud:0"], "settle": "0s"},
                                "policy": {"claim_deadline": 0},
                                "local": {"images": {"flux": dict(FLUX, docker_args=["-v", "/w:/w:ro"])}},
                                "server": {"db": db or str(tmp_path / "c.db"), "log_dir": str(tmp_path)}})
    cfg = deep_merge(cfg, over or {})
    prov = prov or ImageProvider()
    b = cloud_backend(tmp_path, prov, **bcfg)
    local = FakeRunner()
    local.sandboxes["sb1"] = Sandbox("id-sb1", "sb1", "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    be = Backends(FakeInventory(2), local, [b])
    c = Coordinator(cfg, Store(cfg["server"]["db"]), be, be, clock or Clock())
    b.on_exit = local.on_exit = c.on_job_exit
    return c, b, prov, local


async def boot(b):
    for t in list(b._ready.values()):
        try:
            await t
        except Exception:
            pass
    await asyncio.sleep(0)


# ============================================================================ images
def test_image_config_is_checked_at_start_up(tmp_path):
    assert parse_images({"flux": "example/flux:1"}, "x") == {
        "flux": {"image": "example/flux:1", "docker_args": [], "env": {}, "disk_gb": None, "min_ram_gb": None, "min_vram_gb": None, "min_cuda": None,
                 "download_gb": None, "secret_files": {}}}
    assert parse_images({"h3": {"image": "a", "min_ram_gb": 60, "download_gb": 66}}, "x")["h3"]["min_ram_gb"] == 60
    for bad, msg in (({"bad name": "a"}, "letters, digits"), ({"x": {"env": {}}}, "needs `image"),
                     ({"x": {"image": "a", "args": []}}, "unknown setting"),
                     ({"x": {"image": "a", "env": {"1A": "b"}}}, "variable names")):
        with pytest.raises(SystemExit, match=msg):
            parse_images(bad, "backend 'b'")
    # docker_args only where gpulake runs `docker run` itself (owned servers, the docker provider, local)
    with pytest.raises(SystemExit, match="does not run `docker run`"):
        remote.PodBackend("vast", {"provider": "vast", "gpu_type": "RTX 4090", "image": "x/y",
                                   "images": {"a": {"image": "a", "docker_args": ["-v", "/a:/a"]}}},
                          1000, str(tmp_path), str(tmp_path), "gc", on_exit=None, provider=ImageProvider())


async def test_unknown_or_unoffered_image_is_a_clear_400(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path)
    p = P(container="sb1")
    with pytest.raises(ApiError, match=r"unknown image 'sdxl'.*flux \(local, cloud\), h3-video \(cloud\)"):
        c.request(p, 1, 0.5, image="sdxl")
    with pytest.raises(ApiError, match="image 'h3-video' is not offered by backend local; it is offered by cloud"):
        c.request(p, 1, 0.5, image="h3-video", backend="local")
    with pytest.raises(ApiError, match="unknown image"):
        await c.submit(p, 1, 0.5, ["serve"], image="sdxl")

    async def principal(request):
        return p
    monkeypatch.setattr(api, "principal", principal)
    cl = TestClient(TestServer(api.agent_app(c)))
    await cl.start_server()
    try:
        r = await cl.post("/v1/leases", json={"gpus": 1, "hours": 0.1, "image": "nope"})
        assert r.status == 400 and "unknown image 'nope'" in (await r.json())["error"]
        r = await cl.post("/v1/jobs", json={"gpus": 1, "hours": 0.1, "argv": ["x"], "image": "nope"})
        assert r.status == 400 and "unknown image" in (await r.json())["error"]
    finally:
        await cl.close()
    # an agent limited to local GPUs cannot get an image only the cloud has: denied, not queued forever
    c.policy.cfg["agents"] = {"alice/*": {"backends": ["local"]}}
    d = c.request(p, 1, 0.5, image="h3-video")
    assert d["state"] == "denied" and "image 'h3-video'" in d["reason"] and not d["retryable"]


async def test_scheduler_only_considers_backends_offering_the_image(tmp_path):
    c, b, prov, local = mixed(tmp_path)
    a = c.request(P("a", container="sb1"), 1, 0.5, image="h3-video")    # local GPUs free, but no h3-video there
    assert a["backend"] == "cloud" and a["image"] == "h3-video" and a["image_ref"] == H3["image"]
    f = c.request(P("f", container="sb1"), 1, 0.5, image="flux")         # both offer flux: local first
    assert f["backend"] == "local" and f["image_ref"] == FLUX["image"]
    q = c.request(P("q", container="sb1"), 1, 0.5, image="h3-video")     # the cloud slot is taken: waits for it
    assert q["state"] == "queued" and any("cloud:0" in w for w in q["waiting_for"])
    assert not any("GPU 1" in w for w in q["waiting_for"])              # (GPU 1 is free but can't run it)
    info = c.gpu_info(P("z"))
    imgs = {m["backend"]: m.get("images") for m in info["gpus"]}
    assert imgs["cloud"] == {"h3-video": H3["image"], "flux": FLUX["image"]} and imgs["local"] == {"flux": FLUX["image"]}
    assert "--image" in info["choose"]
    await boot(b)
    assert prov.created[0]["image"] == H3["image"]
    assert prov.created[0]["opts"] == {"env": H3["env"], "disk_gb": 80}
    for t in list(b._tasks.values()):
        t.cancel()


async def test_warm_machine_is_reused_only_for_the_same_image(tmp_path):
    prov = ImageProvider()
    b = cloud_backend(tmp_path, prov)

    def lease(lid, image=None, agent="a1"):
        return {"id": lid, "user": "u", "agent": agent, "gpu_uuids": ["cloud:0"], "gpus": 1, "image": image}
    b.lease_granted(lease(1, "h3-video"))
    await boot(b)
    assert b.machines["m1"].image == H3["image"] and b.machines["m1"].image_name == "h3-video"
    b.lease_ended(lease(1, "h3-video"))
    assert b.machines["m1"].state == "warm"
    assert b.ready_for(lease(2, "h3-video"), "cloud:0") and b.preference(lease(2, "h3-video"), "cloud:0") == 0
    assert not b.ready_for(lease(2, "flux"), "cloud:0") and b.preference(lease(2, "flux"), "cloud:0") == 2
    assert not b.ready_for(lease(2), "cloud:0")                       # (the default image is another image too)
    b.lease_granted(lease(2, "flux"))                                 # same agent, other image: a new machine
    await boot(b)
    assert [x["image"] for x in prov.created] == [H3["image"], FLUX["image"]] and "m1" in prov.terminated
    b.lease_ended(lease(2, "flux"))
    b.lease_granted(lease(3, "flux"))                                 # same image: the warm machine again
    await boot(b)
    assert len(prov.created) == 2 and b.machines["m2"].lease == 3
    b.lease_ended(lease(3, "flux"))
    b.lease_granted(lease(4))                                         # no image: the backend's default image
    await boot(b)
    assert prov.created[-1]["image"] == b.image and prov.created[-1]["opts"] is None
    # the machine's image survives a restart (state file)
    b2 = cloud_backend(tmp_path, prov)
    assert {m.image_name for m in b2.machines.values()} == {""}


async def test_local_job_runs_in_the_named_image(tmp_path):
    c, b, prov, local = mixed(tmp_path)
    p = P(container="sb1")
    lv = c.request(p, 1, 0.5, image="flux", backend="local")
    j = await c.submit_job(p, lv["lease_id"], ["serve"], detach=True, snapshot=True)
    st = local.started[-1]
    assert st["image"]["image"] == FLUX["image"] and st["image"]["docker_args"] == ["-v", "/w:/w:ro"]
    assert st["snapshot"] is False and any("--snapshot does not apply" in w for w in j["warnings"])
    assert j["image"] == "flux"
    plain = c.request(P("b", container="sb1"), 1, 0.5, backend="local")      # no image: the sandbox's, as before
    await c.submit_job(P("b", container="sb1"), plain["lease_id"], ["x"], detach=True)
    assert local.started[-1]["image"] is None


async def test_docker_runner_runs_a_named_image_with_its_args_and_env(tmp_path, monkeypatch):
    calls = []

    async def sh(*args, timeout=60):
        calls.append(list(args))
        if args[:3] == ("docker", "image", "inspect"):
            return 1, "", "no such image"
        return 0, "cid\n", ""
    monkeypatch.setattr(runner_mod, "sh", sh)
    r = runner_mod.DockerRunner({"extra_args": ["--cpus", "4"]}, str(tmp_path), on_exit=lambda *a: None,
                                instance="gct")
    monkeypatch.setattr(r, "_watch", lambda *a, **kw: None)
    sb = Sandbox("id-sb", "sb", "sandbox-img", "/work", "agent", [], ["/work"], ["172.18.0.2"])
    env = {"PATH": "/sandbox/venv/bin", "HOME": "/home/agent", "OPENAI_X": "1", "KEEP": "me"}
    spec = {"image": "example/flux-server:1", "docker_args": ["-v", "/w:/w:ro"], "env": {"MODEL": "flux2"}}
    await r.start(7, 3, ["GPU-a"], sb, ["serve"], "/work", env, "agent", snapshot=True, image=spec)
    assert ["docker", "pull", "-q", "example/flux-server:1"] in calls
    run = next(c for c in calls if c[:3] == ["docker", "run", "-d"])
    assert run[-1] == "example/flux-server:1" and run[run.index("--entrypoint") + 1] == "serve"
    assert "--volumes-from" in run and "-v" in run and "/w:/w:ro" in run and "--user" not in run
    assert run.index("/w:/w:ro") > run.index("--cpus")       # the image's args after the runner's extra_args
    assert not any(c[:2] == ["docker", "commit"] for c in calls)   # no sandbox snapshot


async def test_job_env_beats_the_named_images_env(tmp_path, monkeypatch):
    """Two FLUX servers in one sandbox network: the 2nd got its own PORT=8001 but the image's PORT=8000 won, so it
    died on 'address already in use'. The env a caller sets for its job beats the image's; the sandbox's own
    environment (a job with no env of its own) does not."""
    seen = []

    async def sh(*args, timeout=60):
        args = list(args)
        if args[:3] == ["docker", "run", "-d"]:
            ef = args[args.index("--env-file") + 1]
            seen.append(dict(line.split("=", 1) for line in open(ef).read().splitlines()))
        if args[:3] == ["docker", "image", "inspect"]:
            return 1, "", "no such image"
        return 0, "cid\n", ""
    monkeypatch.setattr(runner_mod, "sh", sh)
    r = runner_mod.DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance="gct")
    monkeypatch.setattr(r, "_watch", lambda *a, **kw: None)
    sb = Sandbox("id-sb", "sb", "sandbox-img", "/work", "agent", [], ["/work"], ["172.18.0.2"])
    spec = {"image": "example/flux-server:1", "env": {"PORT": "8000", "MODEL": "flux2"}}
    await r.start(7, 3, ["GPU-a"], sb, ["serve"], "/work", {"PORT": "8001", "PATH": "/x"}, "agent", image=spec)
    assert seen[-1] == {"PORT": "8001", "MODEL": "flux2"}          # the job's PORT; the sandbox's PATH still dropped
    await r.start(8, 3, ["GPU-a"], sb, ["serve"], "/work", {"PORT": "9", "OTHER": "1"}, "agent", image=spec,
                  env_wins=False)
    assert seen[-1] == {"PORT": "8000", "MODEL": "flux2", "OTHER": "1"}   # only the sandbox's env: the image wins


async def test_coordinator_marks_only_the_callers_env_as_winning(tmp_path):
    c, b, prov, local = mixed(tmp_path)
    p = P(container="sb1")
    lv = c.request(p, 1, 0.5, image="flux", backend="local")
    await c.submit_job(p, lv["lease_id"], ["serve"], env={"PORT": "8001"}, detach=True)
    assert local.started[-1]["env_wins"] is True and local.started[-1]["env"] == {"PORT": "8001"}
    lv2 = c.request(P("b", container="sb1"), 1, 0.5, image="flux", backend="local")
    await c.submit_job(P("b", container="sb1"), lv2["lease_id"], ["serve"], detach=True)
    assert local.started[-1]["env_wins"] is False


async def test_ssh_and_docker_machines_get_the_images_args_and_env(tmp_path, monkeypatch):
    calls = []

    async def sh(*args, timeout=60):
        calls.append(list(args))
        return 0, "", ""
    monkeypatch.setattr(remote, "sh", sh)
    dm = remote.DockerMachines({})
    await dm.create("gc-sim-L1", 1, "example/flux:1", "", opts={"env": {"A": "b"}, "docker_args": ["-v", "/x:/x:ro"]})
    run = calls[-1]
    assert run[run.index("-e") + 1] == "A=b" and "/x:/x:ro" in run and run[-2:] == ["example/flux:1", "infinity"]

    class Conn:   # an owned server: what runs there over SSH
        target, cmds = "gpubox", []

        async def run(self, cmd, timeout=120, stdin_file=None):
            self.cmds.append(cmd)
            return (0, "0, 10\n1, 10\n", "") if cmd.startswith("nvidia-smi") else (0, "", "")
    own = remote.SshHost.__new__(remote.SshHost)
    own.cfg, own.conn, own.gpus = {"_name": "own", "docker_args": ["--network", "host"], "usd_per_gpu_hour": 0.4}, \
        Conn(), [0, 1]
    mid, cost = await own.create("gc-own-L2", 2, "example/h3:8", "", slots=["own:0", "own:1"],
                                 opts={"env": {"H3_PRESET": "pika-turbo-8"},
                                       "docker_args": ["-v", "/data/h3:/weights:ro"]})
    run = next(c for c in own.conn.cmds if c.startswith("docker run"))
    assert "--network host --env=H3_PRESET=pika-turbo-8 -v /data/h3:/weights:ro --entrypoint sleep example/h3:8" in run
    assert cost == pytest.approx(0.8)                  # usd_per_gpu_hour x 2 GPUs


async def test_mcp_and_cli_take_an_image():
    c, clock, inv, runner = make({"local": {"images": {"flux": FLUX}}})
    runner.sandboxes["sb1"] = Sandbox("id-sb1", "sb1", "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    p = P(container="sb1")
    tools = {t["name"]: t for t in mcp.TOOLS}
    assert "image" in tools["gpu_request"]["inputSchema"]["properties"]
    assert "image" in tools["gpu_submit"]["inputSchema"]["properties"]
    r = await mcp.handle_rpc(c, p, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                    "params": {"name": "gpu_request", "arguments": {
                                        "gpus": 1, "hours": 0.5, "purpose": "kf", "image": "flux"}}})
    v = json.loads(r["result"]["content"][0]["text"])
    assert v["image"] == "flux" and v["state"] == "granted"
    ns = {"__name__": "gpurun_test"}
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client", "gpurun")
    exec(compile(open(path).read(), path, "exec"), ns)
    sent = []
    ns["api"] = lambda method, path, body=None, **kw: (sent.append((path, body)) or
                                                       {"state": "granted", "lease_id": "L2"})
    ns["show"] = lambda v: None
    assert ns["main"](["request", "1", "0.1", "--image", "h3-video"]) == 0
    assert sent[-1][1]["image"] == "h3-video"
    ns["api"] = lambda method, path, body=None, **kw: (sent.append((path, body)) or
                                                       {"state": "queued", "job_id": "J3", "queue_position": 1})
    assert ns["main"](["submit", "-g", "1", "-t", "5m", "--image", "flux", "--", "serve"]) == 0
    assert sent[-1][0] == "/v1/jobs" and sent[-1][1]["image"] == "flux"


# ============================================================================ dollars
def capped(rate=2.0, usd=10.0, over=None, **kw):
    c, clock, inv, runner = make(deep_merge({"local": {"usd_per_gpu_hour": rate}}, over or {}), **kw)
    if usd is not None:
        c.set_usd_cap("alice", "a1", usd)
    return c, clock, inv, runner


def usd_budget(v, scope="agent"):
    return next(b for b in v["budgets"] if b["scope"] == scope and "cap_usd" in b)


async def test_cost_accrues_while_held_and_status_shows_it():
    c, clock, *_ = capped(rate=2.0, usd=10.0)
    lv = c.request(P(), 1, 1.0)
    assert lv["state"] == "granted" and lv["usd_per_hour"] == 2.0 and lv["usd_rate_source"] == "config"
    assert lv["cost_usd"] == 0
    clock.advance(0.5 * H)
    st = c.status(P())
    b = usd_budget(st)
    assert (b["cap_usd"], b["spent_usd"], b["committed_usd"], b["remaining_usd"]) == (10, 1.0, 1.0, 8.0)
    assert st["spent_usd"] == 1.0 and st["leases"][-1]["cost_usd"] == 1.0
    c.release(P(), lv["lease_id"])                    # only the time held is charged: the reservation is freed
    b = usd_budget(c.status(P()))
    assert (b["spent_usd"], b["committed_usd"], b["remaining_usd"]) == (1.0, 0, 9.0)
    two = c.request(P(), 2, 0.5)                      # 2 GPUs: twice the rate
    assert two["usd_per_hour"] == 4.0
    assert c.admin_status()["usd_caps"][0]["committed_usd"] == 2.0


async def test_request_over_the_cap_is_denied_with_what_fits():
    c, clock, *_ = capped(rate=2.0, usd=3.0, over={"policy": {"defaults": {"max_concurrent_gpus": 4}}})
    d = c.request(P(), 2, 1.0)                        # $4 > $3
    assert d["state"] == "denied"
    assert "agent $ cap $3.00 since" in d["reason"] and "would cost $4.00 on local ($2.00/GPU-h)" in d["reason"]
    assert "What fits now: 2 GPU(s) for 45 min on local" in d["reason"]
    assert d["fits"] == [{"backend": "local", "usd_per_gpu_hour": 2.0, "max_hours_with_these_gpus": 0.75,
                          "max_gpus_for_these_hours": 1}]
    assert not d["retryable"]                         # nothing open to give back, and the cap does not roll
    assert c.request(P(), 2, 0.75)["state"] == "granted"
    d = c.request(P(), 1, 0.1)                        # the open lease commits all of it
    assert d["state"] == "denied" and "release or finish your open leases" in d["reason"] and d["retryable"]


async def test_zero_cap_never_blocks_free_gpus():
    c, clock, *_ = capped(rate=0.0, usd=0.0)
    lv = c.request(P(), 2, 1.0)
    assert lv["state"] == "granted" and lv["usd_per_hour"] == 0.0
    clock.advance(600)                                # (not idle long enough to be reclaimed for that)
    await c.tick()
    assert c.store.lease(1)["state"] == "granted" and c.store.lease(1)["cap_note"] is None
    assert usd_budget(c.status(P()))["spent_usd"] == 0


async def test_cap_narrows_a_request_to_backends_whose_price_fits(tmp_path):
    c, b, prov, local = mixed(tmp_path, usd_per_gpu_hour=5.0)
    c.set_usd_cap("alice", "a1", 1.0)
    held = c.request(P("other"), 1, 1.0, backend="local")    # (another agent holds GPU 0)
    assert held["state"] == "granted"
    v = c.request(P("a1"), 1, 0.5)                    # cloud: $2.50 > $1; local: free
    assert v["backend"] == "local" and v["asked_for"] == {"backend": ["local"]}
    assert any("limited to backend local" in n for n in v["notes"])
    d = c.request(P("a1"), 1, 0.5, backend="cloud")
    assert d["state"] == "denied" and "$2.50 on cloud ($5.00/GPU-h)" in d["reason"]
    assert "Free backends (not charged): local" in d["reason"]
    v2 = c.request(P("a2"), 1, 0.5, backend="cloud")  # no cap: the cloud price is shown on the lease
    assert v2["usd_per_hour"] == 5.0 and v2["usd_rate_source"] == "config"


async def test_lease_is_cut_short_then_reclaimed_at_the_cap():
    c, clock, inv, runner = capped(rate=2.0, usd=1.0)
    runner.sandboxes["sb1"] = Sandbox("id-sb1", "sb1", "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    p = P(container="sb1")
    lv = c.request(p, 1, 0.5)                         # $1 at $2/h: exactly the cap
    assert lv["state"] == "granted"
    j = await c.submit_job(p, lv["lease_id"], ["train"], detach=True, notify_signal="USR1", notify_before=60)
    clock.advance(0.1 * H)
    c.local_rate = 4.0                                # the price went up (e.g. the machine cost more than estimated)
    await c.tick()
    l = c.store.lease(1)
    assert l["usd_per_hour"] == 4.0 and l["state"] == "granted"
    # the lease is charged at its current rate: $0.40 for 0.1 h, so $0.60 left at $4/h = 9 min: it now ends then
    assert l["expires"] == pytest.approx(clock.t + 0.15 * H)
    v = c.annotate(p, {})
    assert any("now ends at" in n and "$ cap" in n for n in v["notices"])
    assert not c.annotate(p, {}).get("notices")       # told once
    assert any("stopped at the cap" in w for w in c.lease_view(c.store.lease(1))["warnings"])
    clock.advance(0.15 * H - 50)                      # the job's pre-expiry signal comes before the cap
    await c.tick()
    await asyncio.sleep(0.01)
    assert runner.signals and runner.signals[-1][1] == "SIGUSR1"
    clock.advance(50)
    await c.tick()
    l = c.store.lease(1)
    assert l["state"] == "reclaimed" and "agent $ cap $1.00" in l["end_reason"] and "reached" in l["end_reason"]
    await asyncio.sleep(0.01)
    assert runner.stopped                             # its job is stopped
    b = usd_budget(c.status(p))
    assert b["spent_usd"] == pytest.approx(1.0, abs=1e-3) and b["remaining_usd"] == pytest.approx(0, abs=1e-3)
    assert c.request(p, 1, 0.1)["state"] == "denied"
    assert any(n.startswith("L1 reclaimed: agent $ cap") for n in c.annotate(p, {}).get("notices", [])), j


async def test_extension_past_the_cap_is_denied():
    c, clock, *_ = capped(rate=2.0, usd=2.0)
    lv = c.request(P(), 1, 0.5)
    v = c.extend(P(), lv["lease_id"], 1.0)
    assert not v["extended"] and "extending L1 by 1 h would cost $2.00" in v["reason"] and "fits 30 min" in v["reason"]
    assert c.extend(P(), lv["lease_id"], 0.5)["extended"]


async def test_user_cap_from_policy_is_shared_by_the_users_agents():
    c, clock, *_ = capped(rate=1.0, usd=None, over={"policy": {"users": {
        "default": {"max_concurrent_gpus": 8, "budgets": [{"gpu_hours": 100, "window": "8h"},
                                                          {"usd": 1.5, "window": "30d"}]}}}})
    assert c.request(P("a1"), 1, 1.0)["state"] == "granted"
    d = c.request(P("a2"), 1, 1.0)
    assert d["state"] == "denied" and "user $ cap $1.50 / 30d" in d["reason"]
    assert usd_budget(c.status(P("a2")), "user")["committed_usd"] == 1.0


async def test_admin_creates_an_agent_token_with_a_usd_cap(tmp_path, monkeypatch):
    c, clock, *_ = capped(rate=2.0, usd=None)
    cl = TestClient(TestServer(api.admin_app(c)))
    await cl.start_server()
    try:
        r = await (await cl.post("/admin/tokens", json={"user": "alice", "agent": "film-run-7", "usd": 25})).json()
        assert r["token"].startswith("gct_") and r["usd_cap"]["usd"] == 25 and r["usd_cap"]["window_s"] is None
        caps = await (await cl.get("/admin/caps")).json()
        assert caps[0]["agent"] == "film-run-7" and caps[0]["cap_usd"] == 25 and caps[0]["remaining_usd"] == 25
        toks = await (await cl.get("/admin/tokens")).json()
        assert toks[0]["usd_cap"] == 25
        r = await cl.post("/admin/tokens", json={"user": "alice", "agent": "x", "usd": -1})
        assert r.status == 400
        await cl.post("/admin/caps", json={"user": "alice", "usd": 100, "window": "30d"})     # a user cap
        assert c.usd_cap("alice", "")["window"] == 30 * 86400
        await cl.post("/admin/caps", json={"user": "alice", "usd": None})
        assert c.usd_cap("alice", "") is None
    finally:
        await cl.close()
    p = P("film-run-7")
    d = c.request(p, 1, 2.0)
    assert d["state"] == "granted" and usd_budget(c.status(p))["remaining_usd"] == 21   # $4 of $25
    # gpuctl: `agent create NAME --usd 25` sends the cap with the token request
    from gpulake import gpuctl
    sent = []
    monkeypatch.setattr(gpuctl, "call", lambda sock, m, path, body=None: sent.append((path, body)) or {"token": "t"})
    monkeypatch.setattr(gpuctl, "load_config", lambda p: {"server": {"admin_socket": "s", "db": str(tmp_path / "d")}})
    gpuctl.main(["agent", "create", "film-run-8", "--user", "alice", "--usd", "25", "-q"])
    assert sent[-1] == ("/admin/tokens", {"user": "alice", "agent": "film-run-8", "container": None, "ttl": None,
                                          "host": False, "usd": 25.0, "usd_window": None})
    gpuctl.main(["token", "create", "--user", "u", "--agent", "a", "--usd", "5", "--usd-window", "30d", "-q"])
    assert sent[-1][1]["usd"] == 5 and sent[-1][1]["usd_window"] == "30d"
    gpuctl.main(["cap", "set", "--user", "u", "--usd", "50"])
    assert sent[-1] == ("/admin/caps", {"user": "u", "agent": None, "usd": 50.0, "window": None})


async def test_spend_and_caps_survive_a_restart(tmp_path):
    db = str(tmp_path / "c.db")
    clock = Clock()
    c, b, prov, local = mixed(tmp_path, over={"local": {"usd_per_gpu_hour": 3.0}}, clock=clock, db=db)
    c.set_usd_cap("alice", "a1", 10.0)
    lv = c.request(P(), 1, 1.0, backend="local")
    clock.advance(0.5 * H)
    before = usd_budget(c.status(P()))
    assert before["spent_usd"] == 1.5 and before["committed_usd"] == 1.5
    c2, *_ = mixed(tmp_path, over={"local": {"usd_per_gpu_hour": 3.0}}, clock=clock, db=db)
    after = usd_budget(c2.status(P()))
    assert after == before
    clock.advance(0.5 * H)
    c2.release(P(), lv["lease_id"])
    assert usd_budget(c2.status(P()))["spent_usd"] == 3.0 and c2.status(P())["spent_usd"] == 3.0


async def test_rented_lease_is_priced_by_its_machine(tmp_path):
    c, b, prov, local = mixed(tmp_path, prov=ImageProvider(cost=3.0))
    assert b.rate_estimate(1) == (None, "unknown until a machine has started")
    c.set_usd_cap("alice", "a1", 5.0)
    v = c.request(P(), 1, 1.0, backend="cloud")       # price unknown: admitted, enforced as it accrues
    assert v["state"] == "granted" and any("known once its machine starts" in n for n in v["notes"])
    await boot(b)
    c._price(c.store.lease(1))                        # (what each tick does)
    l = c.store.lease(1)
    assert (l["usd_per_hour"], l["usd_rate_src"]) == (3.0, "machine")
    assert b.rate_estimate(2) == (6.0, "estimate")    # the next estimate: the last machine's price per GPU
    d = c.runner.describe()[0]
    assert d["machines"][0]["image"] == b.image and d["images"]["h3-video"] == H3["image"]
    for t in list(b._tasks.values()):
        t.cancel()


def test_vast_estimate_is_its_price_cap_unless_a_rate_is_set(tmp_path):
    v = remote.PodBackend("vast", {"provider": "vast", "gpu_type": "RTX 4090", "max_price_per_hour": 0.6},
                          1000, str(tmp_path), str(tmp_path), "gc", on_exit=None, provider=ImageProvider())
    assert v.rate_estimate(1) == (0.6, "estimate")
    v.usd_per_gpu_hour = 0.5
    assert v.rate_estimate(2) == (1.0, "config")


def test_spend_math():
    l = {"usd_per_hour": 4.0, "granted": 100.0, "ended": None, "state": "granted", "expires": 100.0 + 3600,
         "hours": 1.0}
    assert spend.cost(l, 0, 1900, 1900) == pytest.approx(2.0)
    assert spend.committed([l], 1900) == pytest.approx(2.0)
    assert spend.committed([dict(l, state="queued", granted=None)], 0) == 4.0
    assert spend.fits(0.0, 10, 0) and spend.fits(None, 1, 1) and not spend.fits(None, 1, 0)
    assert not spend.fits(2.0, 1, 1.99) and spend.fits(2.0, 1, 2.0)


# ============================================================================ docker end to end
@needs_docker
async def test_docker_provider_machine_runs_the_named_image(tmp_path):
    """A lease asking for image `py` gets a docker-provider machine created from that image with its env and
    docker_args; the job sees the image's env; the lease's cost accrues at the backend's usd_per_gpu_hour."""
    from gpulake.runner import DockerRunner
    inst = f"gctestimg{os.getpid()}"
    name = f"{inst}-sb"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    b = None
    try:
        subprocess.run(["docker", "exec", name, "mkdir", "-p", "/app"], check=True)
        cfg = deep_merge(DEFAULTS, {"pool": {"initial": ["sim:0"], "settle": "0s"}, "policy": {"claim_deadline": 0},
                                    "server": {"db": str(tmp_path / "c.db"), "log_dir": str(tmp_path),
                                               "instance": inst, "listen": ["127.0.0.1:7998"],
                                               "public_url": "http://127.0.0.1:7998"}})
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=inst)
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": "busybox:does-not-matter",
                                       "keep_warm": "0s", "reuse_env": False, "usd_per_gpu_hour": 1.0,
                                       "images": {"py": {"image": IMG, "env": {"FILM_MODEL": "flux2-klein"},
                                                         "docker_args": ["--label", f"{inst}.img=py"]}}},
                              1000, str(tmp_path), str(tmp_path), inst, on_exit=lambda *a: None, local=local)
        be = Backends(FakeInventory(0), local, [b])
        c = Coordinator(cfg, Store(cfg["server"]["db"]), be, be)
        b.on_exit = local.on_exit = c.on_job_exit
        c.create_token("u", "a", name)
        c.set_usd_cap("u", "a", 5.0)
        p = Principal("u", "a", "h", name)
        lv = c.request(p, 1, 0.2, "serve", image="py")
        assert lv["state"] == "granted" and lv["image"] == "py" and lv["usd_per_hour"] == 1.0
        j = await c.submit_job(p, lv["lease_id"], ["sh", "-c", "echo model=$FILM_MODEL; python3 -V"], cwd="/app",
                               detach=True)
        assert j["state"] == "running", j
        jid = int(j["job_id"][1:])
        for _ in range(150):
            if c.store.job(jid)["state"] != "running":
                break
            await asyncio.sleep(0.2)
        out = open(b.log_path(jid)).read()
        assert "model=flux2-klein" in out and "Python 3.12" in out, out
        mid = next(iter(b.machines))
        lab = subprocess.run(["docker", "inspect", "-f", f'{{{{index .Config.Labels "{inst}.img"}}}} {{{{.Config.Image}}}}',
                              mid], capture_output=True, text=True).stdout.split()
        assert lab == ["py", IMG]
        c.release(p, lv["lease_id"])
        await settle(c)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if b:
            await asyncio.gather(*b._terminating, return_exceptions=True)
            for mid in await b.provider.list(b.prefix):
                subprocess.run(["docker", "rm", "-f", mid], capture_output=True)
