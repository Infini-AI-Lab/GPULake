"""Host-process jobs: jobs without a workspace (a host token's, or `workspace: false`) on remote machines, with
uploaded `files` and downloadable `outputs` (gpulake.files).

Unit tests use FakeRunner, the fake rented-machine provider of test_film, and a transport that runs commands in a
local directory. The docker test (skipped without Docker and python:3.12-slim-bookworm) drives `gpurun` as a host
process (no container, a host token) against a coordinator whose backend is the `docker` provider: a server job with
`--expose` fetched through its endpoint, and a one-shot job with `--file` inputs and `--output` downloads.
"""
import asyncio
import io
import json
import os
import subprocess
import sys
import tarfile

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gpulake import api, files as jobfiles, mcp, remote
from gpulake.backends import Backends
from gpulake.config import DEFAULTS, deep_merge
from gpulake.coordinator import ApiError, Coordinator
from gpulake.inventory import FakeInventory
from gpulake.store import Store

from test_core import P   # noqa: E402
from test_endpoints import IMG, _fetch, needs_docker, settle   # noqa: E402
from test_film import ImageProvider, boot, mixed   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPURUN = os.path.join(ROOT, "client", "gpurun")
HOST = P("studio")                   # a host token: no sandbox container
SBX = P(container="sb1")             # a sandbox token (mixed() has sandbox sb1)


def tar_bytes(entries: dict) -> bytes:
    """name -> bytes (a file), None (a directory) or ("sym", target)."""
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w") as tf:
        for name, data in entries.items():
            ti = tarfile.TarInfo(name)
            if data is None:
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            elif isinstance(data, tuple):
                ti.type, ti.linkname = tarfile.SYMTYPE, data[1]
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return bio.getvalue()


class Body:
    """An aiohttp request body (StreamReader) stand-in."""

    def __init__(self, data: bytes):
        self.data = data

    async def read(self, n):
        chunk, self.data = self.data[:n], self.data[n:]
        return chunk


class RecTransport(remote.Transport):
    """Records each command (with what it was given on stdin); launches print a pid."""

    def __init__(self, log):
        self.log = log

    async def run(self, cmd, stdin=None, stdin_file=None, stdout_file=None, timeout=120):
        self.log.append({"cmd": cmd, "stdin": stdin, "stdin_file": stdin_file,
                         "files": tarfile.open(stdin_file).getnames() if stdin_file else None})
        return 0, "4242" if ".pid" in cmd else "", ""


class RecProvider(ImageProvider):
    def __init__(self):
        super().__init__()
        self.cmds = []

    async def status(self, mid):
        return {"state": "running", "transport": RecTransport(self.cmds), "detail": ""}


class LocalSh(remote.Transport):
    """A "machine" that is this host: commands run in a shell here (tests of the outputs packing)."""

    def argv(self, cmd):
        return ["sh", "-c", cmd]


def no_watch(b, monkeypatch):
    monkeypatch.setattr(b, "_wait", lambda jid: asyncio.sleep(3600))


def cancel_watchers(b):
    for t in list(b._tasks.values()):
        t.cancel()


# ============================================================================ who may run what, where
async def test_host_token_job_runs_on_a_remote_machine_in_its_image_without_a_workspace(tmp_path, monkeypatch):
    prov = RecProvider()
    c, b, _, local = mixed(tmp_path, prov=prov)
    no_watch(b, monkeypatch)
    # this host's GPUs: a host token's lease there is cooperative (it runs on them itself): no jobs
    ll = c.request(HOST, 1, 0.5, backend="local")
    assert ll["state"] == "granted"
    with pytest.raises(ApiError, match="which a host token uses directly.*remote backend \\(cloud"):
        await c.submit_job(HOST, ll["lease_id"], ["true"])
    c.release(HOST, ll["lease_id"])
    lv = c.request(HOST, 1, 0.5, backend="cloud", image="h3-video")
    assert lv["state"] == "granted" and lv["image"] == "h3-video"
    await boot(b)
    with pytest.raises(ApiError, match="host token has no sandbox workspace"):
        await c.submit_job(HOST, lv["lease_id"], ["serve"], workspace=True)
    up = await c.upload_files(HOST, Body(tar_bytes({"prompt.txt": b"a cat", "cfg": None, "cfg/a.json": b"{}"})))
    j = await c.submit_job(HOST, lv["lease_id"], ["serve", "--port", "8000"], env={"STEPS": "8"}, files=up["files"],
                           outputs=["out/"])
    jid = int(j["job_id"][1:])
    assert j["state"] == "running" and j["workspace"] is False and j["cwd"] == f"/gpulake/jobs/J{jid}"
    assert j["outputs"] == ["out"] and j["outputs_state"] == "pending" and j["files"]["entries"] == 3
    assert any("without a workspace" in n for n in j["notes"])
    rj = b.jobs[jid]
    assert rj.workspace is False and rj.sandbox == "" and rj.outputs == ["out"]
    put = next(x for x in prov.cmds if x["stdin_file"])   # the upload unpacked into the job's directory
    assert put["cmd"] == f"mkdir -p /gpulake/jobs/J{jid} && tar --no-same-owner -C /gpulake/jobs/J{jid} -xf -"
    assert sorted(put["files"]) == ["cfg", "cfg/a.json", "prompt.txt"]
    launch = next(x for x in prov.cmds if ".pid" in x["cmd"])
    # the job's environment: what the caller set, then the image's; nothing of a sandbox (there is none)
    assert launch["stdin"] == "export STEPS=8\nexport H3_PRESET=pika-turbo-8\n"
    assert not local.started   # nothing ran on this host
    cancel_watchers(b)


async def test_sandbox_token_may_ask_for_no_workspace_on_remote_machines_only(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path)
    no_watch(b, monkeypatch)
    ll = c.request(SBX, 1, 0.5, backend="local")
    with pytest.raises(ApiError, match="runs on a remote machine, but L1 is on this host's GPUs"):
        await c.submit_job(SBX, ll["lease_id"], ["render"], workspace=False)
    with pytest.raises(ApiError, match="files and outputs are for jobs without a workspace"):
        await c.submit_job(SBX, ll["lease_id"], ["render"], workspace=True, outputs=["o.png"])
    with pytest.raises(ApiError, match="sync copies sandbox directories"):
        await c.submit_job(SBX, ll["lease_id"], ["render"], workspace=False, sync=["/tests"])
    for bad in (["../up"], ["/etc/passwd"], "a\nb", [1]):
        with pytest.raises(ApiError, match="outputs must be"):
            await c.submit_job(SBX, ll["lease_id"], ["render"], outputs=bad)
    with pytest.raises(ApiError, match="workspace must be true or false"):
        await c.submit_job(SBX, ll["lease_id"], ["render"], workspace="no")
    c.release(SBX, ll["lease_id"])
    lc = c.request(SBX, 1, 0.5, backend="cloud")
    await boot(b)
    with pytest.raises(ApiError, match="cwd of a job without a workspace must be an absolute path"):
        await c.submit_job(SBX, lc["lease_id"], ["render"], workspace=False, cwd="rel/dir")
    # outputs alone: no workspace; cwd on the machine as given; the sandbox's own environment is not sent
    j = await c.submit_job(SBX, lc["lease_id"], ["render"], outputs=["frame.png"], cwd="/scratch/r1")
    assert j["workspace"] is False and j["cwd"] == "/scratch/r1" and b.jobs[int(j["job_id"][1:])].sandbox == ""
    cancel_watchers(b)


async def test_submitted_job_without_a_workspace_never_lands_on_local_gpus(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path)
    no_watch(b, monkeypatch)
    v = await c.submit(HOST, 1, 0.5, ["render"], image="flux")     # (flux: offered by local and cloud)
    jid = int(v["job_id"][1:])
    l1 = c.store.lease(c.store.job(jid)["lease_id"])
    assert l1["machine_only"] == 1 and l1["sandbox"] is None
    assert l1["state"] == "granted" and l1["gpu_uuids"] == ["cloud:0"]
    v2 = await c.submit(SBX, 1, 0.5, ["render"], outputs=["frame.png"], image="flux")
    assert v2["state"] == "queued"                                   # cloud:0 is busy; the free local GPUs won't do
    assert all("cloud:0" in w or "ahead" in w for w in v2["waiting_for"]), v2["waiting_for"]
    await boot(b)
    await settle(c)
    assert c.store.job(jid)["state"] == "running" and not local.started
    # a sandbox token's ordinary job may still use the local GPUs
    v3 = await c.submit(P("a3", container="sb1"), 1, 0.5, ["bench"])
    assert c.store.lease(c.store.job(int(v3["job_id"][1:]))["lease_id"])["gpu_uuids"][0] != "cloud:0"
    cancel_watchers(b)


async def test_host_token_needs_a_named_image_on_a_backend_running_sandbox_images(tmp_path):
    c, b, prov, local = mixed(tmp_path, provider="docker", image="sandbox")
    d = c.request(HOST, 1, 0.5, backend="cloud")
    assert d["state"] == "denied" and "need a named `image` for a host token" in d["reason"]
    d = await c.submit(HOST, 1, 0.5, ["render"])
    assert d["state"] == "denied" and "remote machine" in d["reason"]
    assert c.request(HOST, 1, 0.5, backend="cloud", image="h3-video")["state"] == "granted"
    # a sandbox token's lease there runs its sandbox's image, as before
    assert c.request(SBX, 1, 0.5, backend="local")["state"] == "granted"


async def test_remote_gpu_of_a_host_lease_is_not_cooperative(tmp_path):
    """On a remote GPU, processes that are not the lease's jobs are someone else's, even for a host token."""
    c, b, prov, local = mixed(tmp_path)
    lv = c.request(HOST, 1, 0.5, backend="cloud", image="flux")
    g = type("G", (), {"index": 0, "procs": [(77, 2048)], "mem_used_mib": 2048})()
    c.gpus["cloud:0"] = g

    async def attribute(pids):
        return {p: None for p in pids}
    c.runner.attribute = attribute
    await c._check_contention(c.clock())
    assert c.store.lease(int(lv["lease_id"][1:]))["foreign_since"] is not None


# ============================================================================ files (upload)
async def test_upload_limits_and_checks(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path, over={"runner": {"files_max_mb": 0.02}})   # 20 KiB
    monkeypatch.setattr(api, "principal", lambda request: asyncio.sleep(0, HOST))
    cl = TestClient(TestServer(api.agent_app(c)))
    await cl.start_server()
    try:
        r = await cl.post("/v1/files", data=tar_bytes({"scene.blend": b"x" * 100, "s": None, "s/r.py": b"print(1)"}))
        v = await r.json()
        assert r.status == 200 and v["files"].startswith("F") and v["entries"] == 3, v
        fid = v["files"]
        r = await cl.post("/v1/files", data=b"\0" * 40000)                        # said up front: refused at once
        assert r.status == 413 and "over the" in (await r.json())["error"]

        async def chunks():                                                       # (no Content-Length): cut off
            for _ in range(40):
                yield b"\0" * 1024
        r = await cl.post("/v1/files", data=chunks())
        assert r.status == 413
        for bad, msg in ((b"hello" * 10, "not an uncompressed tar"),
                         (tar_bytes({"link": ("sym", "/etc/passwd")}), "not a plain file or directory"),
                         (tar_bytes({"../evil": b"x"}), "not a relative path inside"),
                         (tar_bytes({"/abs": b"x"}), "not a relative path inside"),
                         (tar_bytes({}), "empty")):
            r = await cl.post("/v1/files", data=bad)
            assert r.status == 400 and msg in (await r.json())["error"], (msg, await r.text())
        assert os.listdir(c.upload_dir) == [fid + ".tar"]   # nothing of the refused ones is left
        # another agent cannot use it
        with pytest.raises(ApiError, match="no uploaded files") as e:
            await c.submit(P("other"), 1, 0.5, ["render"], files=fid)
        assert e.value.status == 404
    finally:
        await cl.close()


async def test_unused_upload_is_deleted_but_not_while_a_job_waits_for_it(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path)
    no_watch(b, monkeypatch)
    a = (await c.upload_files(HOST, Body(tar_bytes({"a.txt": b"a"}))))["files"]
    k = (await c.upload_files(HOST, Body(tar_bytes({"k.txt": b"k"}))))["files"]
    busy = c.request(P("other", container="sb1"), 1, 1, backend="cloud")   # the only remote GPU: the job queues
    assert busy["state"] == "granted"
    v = await c.submit(HOST, 1, 0.5, ["render"], files=k)
    assert v["state"] == "queued"
    c.clock.advance(2 * 3600)
    c._prune_files(c.clock())
    assert c.store.one("SELECT id FROM uploads WHERE id=?", a) is None and not os.path.exists(
        os.path.join(c.upload_dir, a + ".tar"))
    assert os.path.exists(os.path.join(c.upload_dir, k + ".tar"))   # J waits for it
    cancel_watchers(b)


# ============================================================================ outputs (download)
async def test_outputs_are_packed_when_the_job_exits_and_downloaded_once(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path)
    no_watch(b, monkeypatch)
    monkeypatch.setattr(api, "principal", lambda request: asyncio.sleep(0, HOST))
    lv = c.request(HOST, 1, 0.5, backend="cloud", image="flux")
    await boot(b)
    j = await c.submit_job(HOST, lv["lease_id"], ["blender", "-b", "scene.blend"],
                           outputs=["out", "log.txt", "missing.png"])
    jid = int(j["job_id"][1:])
    plain = await c.submit_job(HOST, lv["lease_id"], ["true"])
    cl = TestClient(TestServer(api.agent_app(c)))
    await cl.start_server()
    try:
        r = await cl.get(f"/v1/jobs/J{jid}/outputs")
        assert r.status == 409 and "collected when it exits" in (await r.json())["error"]
        r = await cl.get(f"/v1/jobs/{plain['job_id']}/outputs")
        assert r.status == 404 and "declared no outputs" in (await r.json())["error"]
        # the job's directory on "the machine" (here: a local directory), as the job left it
        work = tmp_path / "machine" / f"J{jid}"
        (work / "out" / "frames").mkdir(parents=True)
        (work / "out" / "frames" / "0001.png").write_bytes(b"PNG1")
        (work / "log.txt").write_text("rendered 1 frame\n")
        (work / "elsewhere.txt").write_text("not asked for\n")
        rj = b.jobs[jid]
        rj.cwd = str(work)
        await b._copy_back(jid, None, LocalSh())
        c.on_job_exit(jid, 0, None)
        v = c.job_view(c.store.job(jid))
        assert v["outputs_state"] == "ready" and v["outputs_missing"] == ["missing.png"] and v["outputs_bytes"] > 0
        assert "gpurun outputs" in v["outputs_download"]
        assert "[gpulake] outputs" not in open(b.log_path(jid)).read()
        r = await cl.get(f"/v1/jobs/J{jid}/outputs")
        assert r.status == 200 and r.headers["Content-Type"] == "application/x-tar"
        assert r.headers["X-Outputs-Missing"] == "missing.png"
        names = tarfile.open(fileobj=io.BytesIO(await r.read())).getnames()
        assert sorted(names) == ["log.txt", "out", "out/frames", "out/frames/0001.png"]
        # kept outputs_keep (24h), then deleted
        c.clock.advance(25 * 3600)
        c._prune_files(c.clock())
        r = await cl.get(f"/v1/jobs/J{jid}/outputs")
        assert r.status == 404 and "deleted 24 h after" in (await r.json())["error"]
    finally:
        await cl.close()
        cancel_watchers(b)


async def test_outputs_over_the_limit_or_absent_are_said_so(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path)
    no_watch(b, monkeypatch)
    lv = c.request(HOST, 1, 0.5, backend="cloud", image="flux")
    await boot(b)
    work = tmp_path / "w"
    work.mkdir()
    (work / "big.bin").write_bytes(os.urandom(300 * 1024))
    b.outputs_max_mb = 0.1
    for outs, state, note in ((["big.bin"], "too_large", "over the 0.1 MiB"),
                              (["nothing.png"], "none", "none of the outputs exist")):
        j = await c.submit_job(HOST, lv["lease_id"], ["x"], outputs=outs)
        jid = int(j["job_id"][1:])
        b.jobs[jid].cwd = str(work)
        await b._copy_back(jid, None, LocalSh())
        c.on_job_exit(jid, 0, None)
        v = c.job_view(c.store.job(jid))
        assert v["outputs_state"] == state and note in v["outputs_note"], v
        assert f"[gpulake] outputs: {state}" in open(b.log_path(jid)).read()
        with pytest.raises(ApiError) as e:
            c.outputs_file(HOST, jid)
        assert e.value.status == 404
    # a job whose machine was lost brought nothing back
    j = await c.submit_job(HOST, lv["lease_id"], ["x"], outputs=["a"])
    jid = int(j["job_id"][1:])
    b.jobs.pop(jid)
    c.on_job_exit(jid, None, "machine lost: gone")
    assert c.job_view(c.store.job(jid))["outputs_state"] == "none"
    cancel_watchers(b)


def test_outputs_paths_are_checked():
    assert jobfiles.check_outputs(["out/", "a/./b.png", "out"]) == ["out", "a/b.png"]
    assert jobfiles.check_outputs(None) == [] and jobfiles.check_outputs("x.png") == ["x.png"]
    for bad in (["../x"], ["a/../../x"], ["/abs"], ["."], [""], ["a\\b"], ["x"] * 40):
        with pytest.raises(jobfiles.FilesError):
            jobfiles.check_outputs(bad)


# ============================================================================ CLI and MCP
def load_gpurun():
    ns = {"__name__": "gpurun_test"}
    exec(compile(open(GPURUN).read(), GPURUN, "exec"), ns)
    return ns


def test_cli_on_a_host_sends_only_what_the_job_needs(tmp_path, monkeypatch):
    ns = load_gpurun()
    sent, uploads = [], []
    ns["api"] = lambda method, path, body=None, **kw: (sent.append((path, body)) or
                                                       {"state": "queued", "job_id": "J3", "queue_position": 1})
    ns["upload"] = lambda paths: uploads.append(list(paths)) or {"files": "Fabc"}
    ns["show"] = lambda v: None
    monkeypatch.setenv("STUDIO_SECRET_THING", "x")
    ns["_env_file"] = lambda: {}
    ns["in_container"] = lambda: False                         # e.g. a Mac: no container
    assert ns["main"](["submit", "-g", "1", "-t", "5m", "--image", "blender", "--file", "scene.blend",
                       "--output", "frames", "--env", "FRAMES=1-24", "--", "blender", "-b", "scene.blend"]) == 0
    path, body = sent[-1]
    assert path == "/v1/jobs" and body["workspace"] is False and body["files"] == "Fabc"
    assert body["outputs"] == ["frames"] and body["env"] == {"FRAMES": "1-24"}
    assert "cwd" not in body and "user" not in body and body["image"] == "blender"
    assert uploads == [["scene.blend"]]
    # in a sandbox: the workspace job as before (this process's environment, cwd, user)
    ns["in_container"] = lambda: True
    assert ns["main"](["submit", "-g", "1", "-t", "5m", "--env", "A=1", "--", "bench"]) == 0
    body = sent[-1][1]
    assert "workspace" not in body and body["env"]["A"] == "1" and body["env"]["STUDIO_SECRET_THING"] == "x"
    assert body["cwd"] == os.getcwd()
    # --no-workspace in a sandbox; GPULAKE_NO_WORKSPACE=1 too
    assert ns["main"](["submit", "-g", "1", "-t", "5m", "--no-workspace", "--cwd", "/srv", "--", "x"]) == 0
    assert sent[-1][1]["workspace"] is False and sent[-1][1]["cwd"] == "/srv" and "env" not in sent[-1][1]
    monkeypatch.setenv("GPULAKE_NO_WORKSPACE", "1")
    ns["api"] = lambda method, path, body=None, **kw: (sent.append((path, body)) or
                                                       {"state": "running", "job_id": "J4", "lease_id": "L1"})
    assert ns["main"](["--detach", "L1", "--", "serve"]) == 0
    assert sent[-1][0] == "/v1/leases/L1/jobs" and sent[-1][1]["workspace"] is False


def test_cli_token_file_and_env_file(tmp_path, monkeypatch):
    ns = load_gpurun()
    for k in ("GPULAKE_URL", "GPULAKE_TOKEN", "GPULAKE_TOKEN_FILE", "GPULAKE_ENV_FILE"):
        monkeypatch.delenv(k, raising=False)
    tf = tmp_path / "tok"
    tf.write_text("gct_secret\n")
    ef = tmp_path / "env"
    ef.write_text(f"GPULAKE_URL=http://127.0.0.1:7070/\nGPULAKE_TOKEN_FILE={tf}\n")
    monkeypatch.setenv("GPULAKE_ENV_FILE", str(ef))
    assert ns["cfg"]() == ("http://127.0.0.1:7070", "gct_secret")
    monkeypatch.setenv("GPULAKE_TOKEN", "gct_env")
    assert ns["cfg"]()[1] == "gct_env"


def test_cli_extracts_only_plain_files_inside_the_directory(tmp_path, monkeypatch):
    ns = load_gpurun()
    data = tar_bytes({"out": None, "out/a.png": b"A", "../evil": b"x", "link": ("sym", "/etc/passwd")})

    class R(io.BytesIO):
        headers = {"X-Outputs-Missing": ""}
    ns["api"] = lambda *a, **kw: R(data)
    got = ns["fetch_outputs"]("J1", str(tmp_path / "d"))
    assert got == ["out"] and (tmp_path / "d" / "out" / "a.png").read_bytes() == b"A"
    assert not (tmp_path / "evil").exists() and not (tmp_path / "d" / "link").exists()


async def test_mcp_tools_take_workspace_files_and_outputs(tmp_path, monkeypatch):
    c, b, prov, local = mixed(tmp_path)
    no_watch(b, monkeypatch)
    tools = {t["name"]: t for t in mcp.TOOLS}
    for t in ("gpu_run", "gpu_submit"):
        assert {"workspace", "files", "outputs"} <= set(tools[t]["inputSchema"]["properties"])
    up = (await c.upload_files(HOST, Body(tar_bytes({"s.py": b"print(1)"}))))["files"]
    r = await mcp.handle_rpc(c, HOST, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "gpu_submit", "arguments": {"gpus": 1, "hours": 0.1, "command": "python3 s.py", "files": up,
                                            "outputs": ["o.txt"], "image": "flux"}}})
    v = json.loads(r["result"]["content"][0]["text"])
    assert not r["result"]["isError"] and v["workspace"] is False and v["outputs"] == ["o.txt"], v
    await settle(c)
    cancel_watchers(b)


# ============================================================================ end to end: gpurun on the host
@needs_docker
async def test_host_process_jobs_end_to_end_with_gpurun(tmp_path):
    """A host token, `gpurun` as a plain host process (no container): (1) a lease with an image on the docker
    provider and `python3 -m http.server 8000` with --expose and --file, fetched through its endpoint; (2) a one-shot
    `gpurun submit` with --file inputs, --env and --output, waited for and downloaded."""
    from gpulake.runner import DockerRunner
    inst = f"gctesthost{os.getpid()}"
    logs = tmp_path / "logs"
    logs.mkdir()
    cfg = deep_merge(DEFAULTS, {"pool": {"initial": ["sim:0"], "settle": "0s"}, "policy": {"claim_deadline": 0},
                                "server": {"db": str(tmp_path / "c.db"), "log_dir": str(logs), "instance": inst,
                                           "listen": ["127.0.0.1:7996"], "public_url": "http://127.0.0.1:7996",
                                           "local_gpus": False}})
    local = DockerRunner({}, str(logs), on_exit=lambda *a: None, instance=inst)
    b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": "busybox:not-used", "keep_warm": "0s",
                                  "reuse_env": False, "usd_per_gpu_hour": 1.0, "images": {"py": IMG}},
                          1000, str(logs), str(tmp_path), inst, on_exit=lambda *a: None, local=local)
    be = Backends(FakeInventory(0), local, [b])
    c = Coordinator(cfg, Store(cfg["server"]["db"]), be, be)
    b.on_exit = local.on_exit = c.on_job_exit
    tok = tmp_path / "token"
    tok.write_text(c.create_token("studio", "film1", host=True))
    c.set_usd_cap("studio", "film1", 5.0)
    server = TestServer(api.agent_app(c), host="127.0.0.1")
    cl = TestClient(server)
    await cl.start_server()
    studio = tmp_path / "studio"
    studio.mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"), "GPULAKE_URL": str(server.make_url("")),
           "GPULAKE_TOKEN_FILE": str(tok), "STUDIO_PROBE": "host-only"}
    if os.path.exists("/.dockerenv"):   # (this test itself in a container: say what a Mac would not need to)
        env["GPULAKE_NO_WORKSPACE"] = "1"

    async def gpurun(*args):
        p = await asyncio.create_subprocess_exec(sys.executable, GPURUN, *args, env=env, cwd=str(studio),
                                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = await asyncio.wait_for(p.communicate(), 300)
        return p.returncode, out.decode(), err.decode()
    try:
        # (1) a server job in the lease's image, with an endpoint
        (studio / "hello.txt").write_text("served from the image\n")
        rc, out, err = await gpurun("request", "1", "10m", "--backend", "sim", "--image", "py", "-p", "serve")
        assert rc == 0, err
        lease = json.loads(out)["lease_id"]
        rc, out, err = await gpurun("run", "--detach", "--expose", "8000", "--file", "hello.txt", lease, "--",
                                    "python3", "-m", "http.server", "8000")
        assert rc == 0, err
        j = json.loads(out)
        assert j["state"] == "running" and j["workspace"] is False and j["cwd"] == f"/gpulake/jobs/{j['job_id']}"
        url = j["endpoints"]["8000"]
        assert f"port 8000 of {j['job_id']}: {url}" in err
        body = await asyncio.get_running_loop().run_in_executor(None, _fetch, url + "/hello.txt")
        assert body == b"served from the image\n"
        rc, out, err = await gpurun("release", lease)
        assert rc == 0, err
        jid = int(j["job_id"][1:])
        for _ in range(150):
            if c.store.job(jid)["state"] != "running":
                break
            await asyncio.sleep(0.2)
        await settle(c)
        assert c.job_view(c.store.job(jid))["endpoints"] == {}
        # (2) a one-shot job: inputs in, outputs back
        (studio / "scene.txt").write_text("1-24\n")
        (studio / "render.py").write_text(
            "import os\nos.makedirs('out/frames', exist_ok=True)\n"
            "open('out/frames/result.txt', 'w').write('frames=%s model=%s probe=%s\\n' % (open('scene.txt').read()"
            ".strip(), os.environ.get('FILM_MODEL'), os.environ.get('STUDIO_PROBE')))\nprint('rendered')\n")
        rc, out, err = await gpurun("submit", "-g", "1", "-t", "10m", "--backend", "sim", "--image", "py",
                                    "--file", "render.py", "--file", "scene.txt", "--env", "FILM_MODEL=klein",
                                    "--output", "out", "--output", "nothing.txt", "--wait-end", "180",
                                    "--output-dir", "got", "-q", "--", "python3", "render.py")
        assert rc == 0, err
        job = out.splitlines()[0]
        assert "rendered" in out
        assert (studio / "got" / "out" / "frames" / "result.txt").read_text() == "frames=1-24 model=klein probe=None\n"
        assert "did not create: nothing.txt" in err
        rc, out, err = await gpurun("outputs", job, "--tar", "o.tar")
        assert rc == 0 and tarfile.open(studio / "o.tar").getnames() == ["out", "out/frames",
                                                                         "out/frames/result.txt"], err
        rc, out, err = await gpurun("job", job)
        v = json.loads(out)
        assert v["outputs_state"] == "ready" and v["outputs_missing"] == ["nothing.txt"] and v["files"]["entries"] == 2
        assert c.spent_usd("studio", "film1") > 0   # USD caps apply as for any lease
    finally:
        await cl.close()
        for l in c.store.leases("state IN ('queued','granted')"):
            c.end_lease(l, "released", "test over")
        await settle(c)
        await asyncio.gather(*b._terminating, return_exceptions=True)
        for mid in await b.provider.list(b.prefix):
            subprocess.run(["docker", "rm", "-f", mid], capture_output=True)


def test_named_image_job_gets_the_image_environment(tmp_path):
    """Seen on Vast.ai: a model server's start script needs its Dockerfile ENV (weights / cache dirs, preset), which
    an SSH session lacks; a job on a named image gets all of it, minus the session's and the provider's login
    variables."""
    import subprocess
    from gpulake import remote
    env = tmp_path / "environ"
    env.write_bytes(b"\0".join([b"FLUX2_WEIGHTS=/data/weights", b"H3_PRESET=pika-turbo-8", b"HOME=/root",
                                b"PUBLIC_KEY=ssh-ed25519 AAA", b"WITH_SPACE=a b c", b"QUOTE=it's", b"PATH=/opt/x:/usr/bin",
                                b"bad-name=1", b"SSH_CONNECTION=1 2"]) + b"\0")
    script = remote.IMAGE_ENV_ALL.replace("/proc/1/environ", str(env)) + \
        'echo "W=$FLUX2_WEIGHTS P=$H3_PRESET S=$WITH_SPACE Q=${QUOTE-unset} K=${PUBLIC_KEY-unset} H=$HOME C=${SSH_CONNECTION-unset}"; echo "$PATH"'
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, env={"HOME": "/home/me", "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    line, path = out.stdout.splitlines()
    assert line == "W=/data/weights P=pika-turbo-8 S=a b c Q=unset K=unset H=/home/me C=unset"
    assert path.startswith("/opt/x:/usr/bin")
