"""Job endpoints (expose): a job's TCP ports as URLs, opened while it runs (gpulake.endpoints and each backend's way).

Unit tests use FakeRunner, fake providers and fake SSH; the relay and forward-process tests listen on 127.0.0.1.
The docker tests (skipped without Docker and python:3.12-slim-bookworm) run a real HTTP server in a job on the
`docker` provider and in a local sandbox, and fetch it through the endpoint URL.
"""
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.request

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gpulake import api, mcp, remote
from gpulake.backends import Backends
from gpulake.config import DEFAULTS, deep_merge
from gpulake.coordinator import ApiError, Coordinator, Principal
from gpulake.endpoints import EndpointHub, parse_ports
from gpulake.inventory import FakeInventory
from gpulake.runner import FakeRunner, RunnerError, Sandbox
from gpulake.store import Store

from test_core import make, P   # noqa: E402  (same fake clock / inventory / runner set-up)


def SB(c, runner, name="sb1"):
    runner.sandboxes[name] = Sandbox("id-" + name, name, "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    return P(container=name)


async def settle(c, n=20):
    for _ in range(n):
        await asyncio.sleep(0)
    for t in list(c._tasks):
        if not t.done():
            await asyncio.wait({t}, timeout=2)


def view(c, jid):
    return c.job_view(c.store.job(int(str(jid).lstrip("J"))))


# ---------------------------------------------------------------------------- validation
def test_parse_ports():
    assert parse_ports([8000, "8001", 8000]) == [8000, 8001]
    assert parse_ports("8000, 9000") == [8000, 9000] and parse_ports(None) == [] and parse_ports(8000) == [8000]
    for bad in ([0], [70000], ["x"], [True], {"a": 1}, list(range(1, 11))):
        with pytest.raises(ValueError):
            parse_ports(bad)


def test_hub_binds_only_on_the_public_or_a_listen_address():
    s = {"listen": ["127.0.0.1:7070", "10.100.0.1:7070"], "public_url": "http://10.100.0.1:7070"}
    h = EndpointHub(s)
    assert (h.bind, h.host, h.url(20001)) == ("10.100.0.1", "10.100.0.1", "http://10.100.0.1:20001")
    assert EndpointHub(dict(s, endpoints={"bind": "127.0.0.1"})).bind == "127.0.0.1"
    with pytest.raises(SystemExit, match="must be an address the API listens on"):
        EndpointHub(dict(s, endpoints={"bind": "0.0.0.0"}))      # not a listen address: refused
    h = EndpointHub({"listen": ["0.0.0.0:7070"], "public_url": "http://gpu.example:7070",
                     "endpoints": {"bind": "0.0.0.0", "port_range": "20000-20009"}})
    assert h.host == "gpu.example" and h.range == (20000, 20009)   # URLs name the public host, not 0.0.0.0


async def test_api_validates_expose_and_ports(monkeypatch):
    c, clock, inv, runner = make()
    p = SB(c, runner)

    async def principal(request):
        return p
    monkeypatch.setattr(api, "principal", principal)
    cl = TestClient(TestServer(api.agent_app(c)))
    await cl.start_server()
    try:
        r = await cl.post("/v1/leases", json={"gpus": 1, "hours": 0.1, "ports": [99999]})
        assert r.status == 400 and "not a TCP port" in (await r.json())["error"]
        r = await cl.post("/v1/leases", json={"gpus": 1, "hours": 0.1, "ports": [8000]})
        lv = await r.json()
        assert lv["state"] == "granted" and lv["ports"] == [8000]
        r = await cl.post(f"/v1/leases/{lv['lease_id']}/jobs", json={"argv": ["serve"], "expose": "abc"})
        assert r.status == 400 and "not a TCP port" in (await r.json())["error"]
        r = await cl.post(f"/v1/leases/{lv['lease_id']}/jobs", json={"argv": ["serve"], "expose": [9000]})
        assert r.status == 400 and "9000 not declared" in (await r.json())["error"]   # the lease declared 8000 only
        r = await cl.post(f"/v1/leases/{lv['lease_id']}/jobs", json={"argv": ["serve"], "expose": [8000],
                                                                    "detach": True})
        jv = await r.json()
        assert jv["state"] == "running" and jv["endpoints"] == {"8000": "http://fake-host:28000"}
        assert any("0.0.0.0" in n for n in jv["notes"])
        r = await cl.get(f"/v1/jobs/{jv['job_id']}")
        assert (await r.json())["endpoints"] == {"8000": "http://fake-host:28000"}
        r = await cl.post("/v1/jobs", json={"gpus": 1, "hours": 0.1, "argv": ["serve"], "expose": [0]})
        assert r.status == 400
    finally:
        await cl.close()


# ---------------------------------------------------------------------------- lifecycle (FakeRunner)
async def test_endpoint_opens_when_job_runs_and_closes_when_it_ends():
    c, clock, inv, runner = make()
    p = SB(c, runner)
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    j = await c.submit_job(p, lid, ["python", "-m", "http.server", "8000"], detach=True, expose=[8000, 8001])
    assert j["expose"] == [8000, 8001]
    assert j["endpoints"] == {"8000": "http://fake-host:28000", "8001": "http://fake-host:28001"}
    assert "endpoint_notes" not in j
    jid = int(j["job_id"][1:])
    runner.finish(jid, 0)
    await settle(c)
    v = view(c, jid)
    assert v["endpoints"] == {} and v["endpoint_notes"] == {"8000": "closed: job ended", "8001": "closed: job ended"}
    assert sorted(runner.unexposed) == [(jid, 8000), (jid, 8001)]


async def test_endpoint_closed_on_stop_and_on_release_at_once():
    c, clock, inv, runner = make()
    p = SB(c, runner)
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    j = await c.submit_job(p, lid, ["serve"], detach=True, expose=[8000])
    v = await c.stop_job(p, j["job_id"])
    await settle(c)
    assert view(c, v["job_id"])["endpoints"] == {} and runner.unexposed == [(int(v["job_id"][1:]), 8000)]

    runner.stuck = True   # the job does not die at once: its endpoint must not outlive the lease anyway
    j2 = await c.submit_job(p, lid, ["serve"], detach=True, expose=[8000])
    jid2 = int(j2["job_id"][1:])
    c.release(p, lid)
    await settle(c)
    v2 = view(c, jid2)
    assert v2["state"] == "running" and v2["endpoints"] == {} and "released" in v2["endpoint_notes"]["8000"]
    assert (jid2, 8000) in runner.unexposed


async def test_failed_endpoint_says_why_and_others_still_open():
    c, clock, inv, runner = make()
    p = SB(c, runner)
    runner.fail_expose = {9000: "no route to the machine"}
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    j = await c.submit_job(p, lid, ["serve"], detach=True, expose=[8000, 9000])
    assert j["endpoints"] == {"8000": "http://fake-host:28000"}
    assert j["endpoint_notes"] == {"9000": "failed: no route to the machine"}


async def test_job_ending_while_its_endpoint_opens_leaves_nothing_open():
    c, clock, inv, runner = make()
    p = SB(c, runner)
    runner.expose_gate = asyncio.Event()
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    c.ep_reply_wait = 0.05
    j = await c.submit_job(p, lid, ["serve"], detach=True, expose=[8000])
    jid = int(j["job_id"][1:])
    assert j["endpoints"] == {} and j["endpoint_notes"] == {"8000": "opening"}
    runner.finish(jid, 0)
    runner.expose_gate.set()
    await settle(c)
    assert runner.exposed == [(jid, 8000)] and runner.unexposed == [(jid, 8000)]
    assert view(c, jid)["endpoint_notes"]["8000"].startswith("closed")


async def test_submitted_job_declares_its_ports_and_opens_them_when_it_starts():
    c, clock, inv, runner = make(pool=(0,))
    p = SB(c, runner)
    other = c.request(P("a2"), 1, 0.5, "")                 # holds the only GPU: the submitted job queues
    v = await c.submit(p, 1, 0.1, ["serve"], expose=[8000])
    assert v["state"] == "queued" and v["endpoint_notes"] == {"8000": "opened when the job runs"}
    jid = int(v["job_id"][1:])
    l = c.store.lease(c.store.job(jid)["lease_id"])
    assert json.loads(l["ports"]) == [8000]
    c.release(P("a2"), other["lease_id"])
    await settle(c)
    assert view(c, jid)["endpoints"] == {"8000": "http://fake-host:28000"}
    runner.finish(jid, 0)
    await settle(c)
    assert view(c, jid)["endpoints"] == {}


async def test_only_the_owner_sees_a_jobs_endpoints():
    c, clock, inv, runner = make()
    p = SB(c, runner)
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    j = await c.submit_job(p, lid, ["serve"], detach=True, expose=[8000])
    with pytest.raises(ApiError, match="no job"):
        c.own_job(P("intruder"), j["job_id"])
    assert all(x["job_id"] != j["job_id"] for x in c.status(P("intruder"))["jobs"])
    assert c.status(p)["jobs"][-1]["endpoints"] == {"8000": "http://fake-host:28000"}


async def test_restart_reopens_endpoints_of_reattached_jobs_and_closes_lost_ones():
    c, clock, inv, runner = make()
    p = SB(c, runner)
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    j = await c.submit_job(p, lid, ["serve"], detach=True, expose=[8000])
    lid2 = c.request(P("a1b", container="sb1"), 1, 0.5, "")["lease_id"]
    j2 = await c.submit_job(P("a1b", container="sb1"), lid2, ["serve"], detach=True, expose=[8000])
    jid, jid2 = int(j["job_id"][1:]), int(j2["job_id"][1:])
    # a new coordinator on the same database: J1's container is still there, J2's is gone
    runner2 = FakeRunner()
    runner2.sandboxes = runner.sandboxes
    runner2.running = {jid: runner.running[jid]}
    c2 = Coordinator(c.cfg, c.store, inv, runner2, clock)
    runner2.on_exit = c2.on_job_exit
    await c2.reconcile()
    await settle(c2)
    assert runner2.unexposed[:1] == [(jid, 8000)]                      # the old one first (e.g. a kept SSH forward)
    assert (jid, 8000) in runner2.exposed and view(c2, jid)["endpoints"] == {"8000": "http://fake-host:28000"}
    v2 = view(c2, jid2)
    assert v2["state"] == "lost" and v2["endpoints"] == {} and v2["endpoint_notes"]["8000"].startswith("closed")
    assert (jid2, 8000) in runner2.unexposed


async def test_mcp_tools_take_ports_and_expose():
    c, clock, inv, runner = make()
    p = SB(c, runner)

    async def call(name, args):
        r = await mcp.handle_rpc(c, p, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": name, "arguments": args}})
        return json.loads(r["result"]["content"][0]["text"])
    tools = {t["name"]: t for t in mcp.TOOLS}
    assert "ports" in tools["gpu_request"]["inputSchema"]["properties"]
    assert "expose" in tools["gpu_run"]["inputSchema"]["properties"]
    assert "expose" in tools["gpu_submit"]["inputSchema"]["properties"]
    lv = await call("gpu_request", {"gpus": 1, "hours": 0.5, "purpose": "serve", "ports": [8000]})
    assert lv["ports"] == [8000]
    jv = await call("gpu_run", {"lease_id": lv["lease_id"], "command": "serve", "wait_s": 0, "expose": [8000]})
    assert jv["endpoints"] == {"8000": "http://fake-host:28000"}
    bad = await call("gpu_run", {"lease_id": lv["lease_id"], "command": "serve", "wait_s": 0, "expose": [8001]})
    assert "not declared" in bad["error"]


def test_cli_parses_expose_and_ports():
    ns = {"__name__": "gpurun_test"}
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client", "gpurun")
    exec(compile(open(path).read(), path, "exec"), ns)
    assert ns["ports_arg"]("8000,8001") == [8000, 8001]
    assert ns["flat"]([[8001], [8000, 8001]]) == [8000, 8001]
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        ns["ports_arg"]("http")
    sent = []
    ns["api"] = lambda method, path, body=None, **kw: (sent.append((path, body)) or
                                                       {"state": "running", "job_id": "J1", "lease_id": "L1",
                                                        "endpoints": {"8000": "http://h:1"}})
    ns["show"] = lambda v: None
    assert ns["main"](["--detach", "--expose", "8000", "L1", "--", "python3", "-m", "http.server"]) == 0
    assert sent[-1][0] == "/v1/leases/L1/jobs" and sent[-1][1]["expose"] == [8000]
    ns["api"] = lambda method, path, body=None, **kw: (sent.append((path, body)) or
                                                       {"state": "granted", "lease_id": "L2"})
    assert ns["main"](["request", "1", "0.1", "--ports", "8000,9000"]) == 0
    assert sent[-1][1]["ports"] == [8000, 9000]
    ns["api"] = lambda method, path, body=None, **kw: (sent.append((path, body)) or
                                                       {"state": "queued", "job_id": "J3", "queue_position": 1})
    assert ns["main"](["submit", "-g", "1", "-t", "5m", "--expose", "8000", "--", "serve"]) == 0
    assert sent[-1][0] == "/v1/jobs" and sent[-1][1]["expose"] == [8000]


# ---------------------------------------------------------------------------- remote backends
class OkTransport(remote.Transport):
    async def run(self, cmd, **kw):
        return 0, "4242" if ".pid" in cmd else "", ""   # (a job's launch prints its pid)


class PortsProvider:
    """A provider that opens ports only when it creates a machine (as Modal does)."""
    declare_ports = True

    def __init__(self):
        self.created, self.n = [], 0

    async def create(self, name, gpus, image, pubkey, pull_auth=None, ports=()):
        self.n += 1
        self.created.append((name, list(ports)))
        return f"m{self.n}", 1.0

    async def status(self, mid):
        return {"state": "running", "transport": OkTransport(), "detail": ""}

    async def terminate(self, mid):
        pass

    async def list(self, prefix):
        return []

    async def endpoint(self, mid, port, hub, key):
        return {"kind": "tunnel", "url": f"https://{mid}-{port}.tunnel.example"}


def cloud_coordinator(tmp_path, provider):
    cfg = deep_merge(DEFAULTS, {"pool": {"initial": ["cloud:0"], "settle": "0s"},
                                "policy": {"claim_deadline": 0},
                                "server": {"db": str(tmp_path / "c.db"), "log_dir": str(tmp_path),
                                           "local_gpus": False}})
    b = remote.PodBackend("cloud", {"slots": 1, "keep_warm": "10m", "provider": "fake"}, 1000, str(tmp_path),
                          str(tmp_path), "gc", on_exit=lambda *a: None, provider=provider)
    local = FakeRunner()
    local.sandboxes["sb1"] = Sandbox("id-sb1", "sb1", "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    be = Backends(FakeInventory(0), local, [b])
    c = Coordinator(cfg, Store(cfg["server"]["db"]), be, be)
    b.on_exit = c.on_job_exit
    return c, b


async def test_backend_that_opens_ports_at_creation_needs_them_declared_on_the_lease(tmp_path, monkeypatch):
    async def no_copy(*a, **kw):
        return None
    prov = PortsProvider()
    c, b = cloud_coordinator(tmp_path, prov)
    monkeypatch.setattr(b, "_sync_cwd", no_copy)
    p = P(container="sb1")
    l1 = c.request(p, 1, 0.5, "")
    with pytest.raises(ApiError, match="runs on cloud, which opens a machine's ports only when it creates"):
        await c.submit_job(p, l1["lease_id"], ["serve"], detach=True, expose=[8000])
    c.release(p, l1["lease_id"])
    await asyncio.sleep(0.05)
    assert prov.created == [("gc-cloud-L1", [])]
    # the warm machine has no port 8000: a lease that declares it gets a new machine, created with the port
    l2 = c.request(p, 1, 0.5, "", ports=[8000])
    await asyncio.sleep(0.05)
    assert prov.created[-1] == ("gc-cloud-L2", [8000])
    monkeypatch.setattr(b, "_wait", lambda jid: asyncio.sleep(3600))
    j = await c.submit_job(p, l2["lease_id"], ["serve"], detach=True, expose=[8000])
    assert j["state"] == "running" and j["endpoints"] == {"8000": "https://m2-8000.tunnel.example"}
    rec = c._ep_recs(int(j["job_id"][1:]))["8000"]
    assert rec["backend"] == "cloud" and rec["machine"] == "m2" and rec["port"] == 8000
    with pytest.raises(ApiError, match="9000 not declared"):
        await c.submit_job(p, l2["lease_id"], ["serve"], detach=True, expose=[9000])
    c.release(p, l2["lease_id"])
    jid = int(j["job_id"][1:])
    b.jobs.pop(jid)
    c.on_job_exit(jid, 143, None)     # (the job's process is gone)
    await asyncio.sleep(0.05)
    assert c._ep_recs(jid)["8000"]["state"] == "closed"
    # same agent, same ports: the warm machine is reused
    c.request(p, 1, 0.5, "", ports=[8000])
    await asyncio.sleep(0.05)
    assert len(prov.created) == 2 and b.machines["m2"].lease == 3
    for t in list(b._tasks.values()):
        t.cancel()


class FakeConn:
    """An owned server's SSH connection: records commands and -O forward / cancel requests."""
    target = "gpubox"

    def __init__(self, inspect_out="172.17.0.5 \n", forward_rc=(0,)):
        self.cmds, self.controls, self.inspect_out = [], [], inspect_out
        self.forward_rc = list(forward_rc)

    async def run(self, cmd, timeout=120, stdin_file=None):
        self.cmds.append(cmd)
        if cmd.startswith("docker inspect"):
            return 0, self.inspect_out, ""
        return 0, "", ""

    async def control(self, op, forward):
        self.controls.append((op, forward))
        rc = self.forward_rc.pop(0) if op == "forward" and self.forward_rc else 0
        return rc, "", "" if rc == 0 else "mux_client_forward: forwarding request failed: Port forwarding failed"


def test_ssh_host_control_command_uses_the_shared_connection(tmp_path):
    conn = remote.SshHostConn({"_name": "gpubox", "host": "gpubox", "user": "me"}, str(tmp_path))
    a = conn.control_argv("forward", "10.100.0.1:20001:172.17.0.5:8000")
    assert a[0] == "ssh" and a[-1] == "me@gpubox"
    assert a[-5:-1] == ["-O", "forward", "-L", "10.100.0.1:20001:172.17.0.5:8000"]
    assert any(o.startswith("ControlPath=") for o in a) and "ControlMaster=auto" in a


async def test_ssh_host_endpoint_forwards_from_the_public_address_to_the_container(tmp_path):
    prov = remote.SshHost.__new__(remote.SshHost)
    prov.cfg, prov.conn = {"_name": "own"}, FakeConn(forward_rc=(255, 0))   # the first port was taken meanwhile
    hub = EndpointHub({"listen": ["127.0.0.1:7070"], "public_url": "http://127.0.0.1:7070"})
    rec = await prov.endpoint("gc-own-L3", 8000, hub, "j5:8000")
    assert any(c.startswith("docker inspect") and "gc-own-L3" in c for c in prov.conn.cmds)
    (op1, f1), (op2, f2) = prov.conn.controls
    assert op1 == op2 == "forward" and f1 != f2
    bind, lport, ip, port = f2.split(":")
    assert (bind, ip, port) == ("127.0.0.1", "172.17.0.5", "8000") and rec["url"] == f"http://127.0.0.1:{lport}"
    assert rec["kind"] == "ssh-mux" and rec["forward"] == f2
    await prov.close_endpoint(rec, hub)
    assert prov.conn.controls[-1] == ("cancel", f2)
    prov.conn = FakeConn(inspect_out="\n")    # a machine on the host network: the server's own loopback
    rec = await prov.endpoint("gc-own-L4", 8000, hub, "j6:8000")
    assert rec["forward"].split(":")[2] == "127.0.0.1"


def test_rented_machine_forward_command():
    t = remote.Ssh("1.2.3.4", 4022, "root", "/k/key")
    a = t.forward_argv("10.100.0.1", 20005, "127.0.0.1", 8000)
    assert a[:2] == ["ssh", "-N"] and a[-1] == "root@1.2.3.4" and "-p" in a and "4022" in a and "/k/key" in a
    assert a[a.index("-L") + 1] == "10.100.0.1:20005:127.0.0.1:8000" and "ExitOnForwardFailure=yes" in a
    assert remote.Ssh("h", 22, "u", "k").forward_argv("::1", 1, "::1", 2)[-2] == "[::1]:1:[::1]:2"


async def test_modal_creates_the_sandbox_with_the_ports_and_returns_its_tunnel_url():
    made = []

    class Tunnel:
        url = "https://abc.modal.host"
        tcp_socket = ("r1.modal.host", 41234)

    class SB:
        object_id = "sb-1"

        class tunnels:
            @staticmethod
            async def aio(timeout=50):
                return {8000: Tunnel()}

    class Sandbox:
        class create:
            @staticmethod
            async def aio(*cmd, **kw):
                made.append(kw)
                return SB()

        class from_id:
            @staticmethod
            async def aio(mid, client=None):
                return SB()

    class Image:
        @staticmethod
        def from_registry(ref, secret=None, add_python=None):
            return Image()

        class build:
            @staticmethod
            async def aio(app):
                return Image()
    fake = type("modal", (), {"Image": Image, "Sandbox": Sandbox})
    p = remote.Modal.__new__(remote.Modal)
    p.cfg = {"gpu_type": ["L4"], "create_wait": "5s", "_name": "modal"}

    async def _c():
        return fake, None, None
    p._c = _c
    assert remote.Modal.declare_ports and remote.Daytona.declare_ports
    await p.create("gc-modal-L1", 1, "img", "", None, ports=[8000])
    assert made[-1]["encrypted_ports"] == [8000] and "unencrypted_ports" not in made[-1]
    assert (await p.endpoint("sb-1", 8000, None, "j1:8000")) == {"kind": "modal", "url": "https://abc.modal.host"}
    with pytest.raises(RunnerError, match="port 9000 was not opened"):
        await p.endpoint("sb-1", 9000, None, "j1:9000")
    p.cfg["port_tls"] = False
    await p.create("gc-modal-L2", 1, "img", "", None, ports=[8000])
    assert made[-1]["unencrypted_ports"] == [8000]
    assert (await p.endpoint("sb-1", 8000, None, "k"))["url"] == "http://r1.modal.host:41234"
    await p.create("gc-modal-L3", 1, "img", "", None)
    assert "encrypted_ports" not in made[-1] and "unencrypted_ports" not in made[-1]


async def test_daytona_endpoint_is_a_signed_preview_url_expired_on_close():
    calls = []

    class SB:
        id = "dt-1"

        async def create_signed_preview_url(self, port, expires_in_seconds=None):
            calls.append(("sign", port, expires_in_seconds))
            return type("S", (), {"url": f"https://{port}-tok.proxy.daytona.works", "token": "tok"})()

        async def expire_signed_preview_url(self, port, token):
            calls.append(("expire", port, token))

    class Client:
        async def get(self, mid):
            return SB()
    p = remote.Daytona.__new__(remote.Daytona)
    p.cfg = {"preview_ttl": "2h"}

    async def client():
        return None, Client()
    p.client = client
    rec = await p.endpoint("dt-1", 8000, None, "j1:8000")
    assert rec == {"kind": "daytona", "url": "https://8000-tok.proxy.daytona.works", "token": "tok"}
    assert calls == [("sign", 8000, 7200)]
    await p.close_endpoint(dict(rec, machine="dt-1", port=8000), None)
    assert calls[-1] == ("expire", 8000, "tok")


# ---------------------------------------------------------------------------- the hub: relay and forward processes
async def _http_server(port_holder, body=b"hello"):
    async def handle(r, w):
        await r.readuntil(b"\r\n\r\n")
        w.write(b"HTTP/1.0 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        await w.drain()
        w.close()
    srv = await asyncio.start_server(handle, "127.0.0.1", 0)
    port_holder.append(srv.sockets[0].getsockname()[1])
    return srv


async def _get(url):
    host, port = url.split("//")[1].split(":")
    r, w = await asyncio.wait_for(asyncio.open_connection(host, int(port)), 5)
    w.write(b"GET / HTTP/1.0\r\n\r\n")
    await w.drain()
    data = await asyncio.wait_for(r.read(), 5)
    w.close()
    return data


async def test_relay_pipes_to_the_target_and_closing_cuts_it():
    ph = []
    srv = await _http_server(ph)
    hub = EndpointHub({"listen": ["127.0.0.1:7070"], "public_url": "http://127.0.0.1:7070"})
    try:
        lport = await hub.relay("j1:8000", "127.0.0.1", ph[0])
        data = await _get(hub.url(lport))
        assert data.startswith(b"HTTP/1.0 200") and data.endswith(b"hello")
        # a connection still open when the endpoint closes is cut too
        r, w = await asyncio.open_connection("127.0.0.1", lport)
        await hub.close_job(1)
        assert await asyncio.wait_for(r.read(), 5) == b""
        with pytest.raises(OSError):
            await _get(hub.url(lport))
        hub.prefer("j1:8000", lport)                    # after a restart: the same port again
        assert await hub.relay("j1:8000", "127.0.0.1", ph[0]) == lport
    finally:
        await hub.shutdown()
        srv.close()


async def test_forward_process_is_restarted_on_its_port_and_killed_on_close(tmp_path):
    """A stand-in for `ssh -N -L`: a process that listens on the given port (and exits once, early)."""
    ph = []
    srv = await _http_server(ph, b"remote")
    script = tmp_path / "fwd.py"
    script.write_text(
        "import socket, sys, os, threading\n"
        "lp, tp, flag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]\n"
        "s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "s.bind(('127.0.0.1', lp)); s.listen(8)\n"
        "first = not os.path.exists(flag); open(flag, 'a').close()\n"
        "while True:\n"
        "    c, _ = s.accept()\n"
        "    u = socket.create_connection(('127.0.0.1', tp))\n"
        "    def pump(a, b):\n"
        "        n = 0\n"
        "        while (d := a.recv(65536)): b.sendall(d); n += len(d)\n"
        "        b.shutdown(socket.SHUT_WR)\n"
        "        return n\n"
        "    threading.Thread(target=pump, args=(c, u), daemon=True).start(); n = pump(u, c); c.close()\n"
        "    if first and n: sys.exit(1)   # (after a real request, not the readiness probe)\n")
    hub = EndpointHub({"listen": ["127.0.0.1:7070"], "public_url": "http://127.0.0.1:7070"}, str(tmp_path))
    flag = str(tmp_path / "flag")
    try:
        lport = await hub.ssh_forward("j2:8000", lambda lp: [sys.executable, str(script), str(lp), str(ph[0]), flag])
        assert (await _get(hub.url(lport))).endswith(b"remote")     # ... and the process exits after it
        for _ in range(100):                                            # restarted on the same port
            await asyncio.sleep(0.1)
            try:
                if (await _get(hub.url(lport))).endswith(b"remote"):
                    break
            except OSError:
                pass
        else:
            pytest.fail("forward not restarted")
        proc = hub._procs["j2:8000"]["proc"]
        await hub.close("j2:8000")
        assert proc.returncode is not None and not hub.keys()
    finally:
        await hub.shutdown()
        srv.close()


async def test_forward_that_cannot_start_reports_ssh_error(tmp_path):
    hub = EndpointHub({"listen": ["127.0.0.1:7070"], "public_url": "http://127.0.0.1:7070"}, str(tmp_path))
    with pytest.raises(RunnerError, match="Permission denied"):
        await hub.ssh_forward("j3:8000", lambda lp: ["sh", "-c", "echo 'root@1.2.3.4: Permission denied' >&2; "
                                                                  "exit 255"], ready_timeout=5)


# ---------------------------------------------------------------------------- end to end with Docker
IMG = "python:3.12-slim-bookworm"
needs_docker = pytest.mark.skipif(
    shutil.which("docker") is None or subprocess.run(["docker", "image", "inspect", IMG],
                                                     capture_output=True).returncode != 0,
    reason=f"needs docker and {IMG}")


def _fetch(url, tries=60):
    for _ in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=3).read()
        except OSError:
            import time
            time.sleep(0.5)
    return None


@needs_docker
async def test_docker_provider_job_serves_http_through_its_endpoint(tmp_path):
    """A job runs `python3 -m http.server 8000` on a docker-provider machine; the endpoint URL serves its files,
    and nothing answers there once the lease is released."""
    from gpulake.runner import DockerRunner
    inst = f"gctestep{os.getpid()}"
    name = f"{inst}-sb"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "infinity"], check=True,
                   capture_output=True)
    b = None
    try:
        subprocess.run(["docker", "exec", name, "sh", "-c", "mkdir -p /app && echo served-file > /app/hello.txt"],
                       check=True)
        cfg = deep_merge(DEFAULTS, {"pool": {"initial": ["sim:0"], "settle": "0s"}, "policy": {"claim_deadline": 0},
                                    "server": {"db": str(tmp_path / "c.db"), "log_dir": str(tmp_path),
                                               "instance": inst, "listen": ["127.0.0.1:7999"],
                                               "public_url": "http://127.0.0.1:7999"}})
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=inst)
        b = remote.PodBackend("sim", {"provider": "docker", "slots": 1, "image": IMG, "keep_warm": "0s",
                                       "reuse_env": False}, 1000,
                              str(tmp_path), str(tmp_path), inst, on_exit=lambda *a: None, local=local)
        be = Backends(FakeInventory(0), local, [b])
        c = Coordinator(cfg, Store(cfg["server"]["db"]), be, be)
        b.on_exit = local.on_exit = c.on_job_exit
        c.create_token("u", "a", name)
        p = Principal("u", "a", "h", name)
        lv = c.request(p, 1, 0.2, "serve")
        assert lv["state"] == "granted"
        j = await c.submit_job(p, lv["lease_id"], ["python3", "-m", "http.server", "8000"], cwd="/app",
                               detach=True, expose=[8000])
        assert j["state"] == "running", j
        url = j["endpoints"]["8000"]
        assert url.startswith("http://") and url.endswith(":8000")
        assert _fetch(url + "/hello.txt") == b"served-file\n"
        c.release(p, lv["lease_id"])
        for _ in range(100):
            if c.store.job(int(j["job_id"][1:]))["state"] != "running":
                break
            await asyncio.sleep(0.2)
        await settle(c)
        v = view(c, j["job_id"])
        assert v["endpoints"] == {} and v["endpoint_notes"]["8000"].startswith("closed")
        assert _fetch(url + "/hello.txt", tries=1) is None
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if b:
            await asyncio.gather(*b._terminating, return_exceptions=True)
            for mid in await b.provider.list(b.prefix):
                subprocess.run(["docker", "rm", "-f", mid], capture_output=True)


def _docker0_ip():
    out = subprocess.run(["ip", "-4", "-o", "addr", "show", "docker0"], capture_output=True, text=True).stdout
    return out.split()[3].split("/")[0] if out.split()[3:] else None


@needs_docker
@pytest.mark.skipif(shutil.which("ip") is None or not _docker0_ip(), reason="needs a docker0 bridge address")
async def test_local_job_endpoint_is_reachable_from_another_containers_network(tmp_path):
    """A local job shares its sandbox's network namespace. The endpoint relays the coordinator's public address
    (docker0 here) to the sandbox: a container on another Docker network (isolated from the sandbox's) gets the
    page. (The server runs in the sandbox itself here: a local job would listen in the same namespace.)"""
    from gpulake.runner import DockerRunner
    pid = os.getpid()
    net, sbn, other = f"gctestep-net-{pid}", f"gctestep-sb-{pid}", f"gctestep-cl-{pid}"
    gw = _docker0_ip()
    hub = EndpointHub({"listen": [f"{gw}:7999"], "public_url": f"http://{gw}:7999"})
    try:
        subprocess.run(["docker", "network", "create", net], check=True, capture_output=True)
        subprocess.run(["docker", "run", "-d", "--name", sbn, "--network", net, "-w", "/srv", "--entrypoint", "sh",
                        IMG, "-c", "echo from-the-job > /srv/x.txt && python3 -m http.server 8000"],
                       check=True, capture_output=True)
        local = DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance=f"gctestep{pid}")
        sb = await local.inspect(sbn)
        rec = await local.expose(9, 8000, hub, sb)
        assert rec["kind"] == "relay" and rec["url"].startswith(f"http://{gw}:")
        code = (f"import urllib.request,time\n"
                f"for i in range(40):\n"
                f"    try: print(urllib.request.urlopen('{rec['url']}/x.txt', timeout=3).read().decode()); break\n"
                f"    except Exception as e: time.sleep(0.5)\n")
        out = await asyncio.to_thread(subprocess.run, ["docker", "run", "--rm", "--name", other, IMG,
                                                       "python3", "-c", code], capture_output=True, text=True,
                                      timeout=120)
        assert out.stdout.strip() == "from-the-job", out.stderr[-500:]
    finally:
        await hub.shutdown()
        subprocess.run(["docker", "rm", "-f", sbn, other], capture_output=True)
        subprocess.run(["docker", "network", "rm", net], capture_output=True)


# ---------------------------------------------------------------------------- coordinator stopping: jobs are kept
class BlockingTransport(remote.Transport):
    async def run(self, cmd, **kw):
        if "tail -c" in cmd:
            await asyncio.sleep(3600)   # following the job's log
        return 0, "", ""


async def test_stopping_the_coordinator_keeps_a_remote_job_for_reattach(tmp_path):
    """A watcher cancelled because the coordinator stops must not report the job ended (it would be marked lost,
    its lease released, and its endpoints never re-opened); a restarted coordinator re-attaches to it."""
    exits = []
    b = remote.PodBackend("cloud", {"slots": 1, "provider": "fake"}, 1000, str(tmp_path), str(tmp_path), "gc",
                          on_exit=lambda *a: exits.append(a), provider=PortsProvider())
    b.machines["m1"] = remote.Machine("m1", ["cloud:0"], "u/a", "img", lease=1, state="ready")
    b._transport["m1"] = BlockingTransport()
    b.jobs[5] = remote.RJob(5, "m1", 1, "/app", "sb", "")
    await b.reattach(5, "cloud/j5")
    await asyncio.sleep(0.05)
    b._tasks[5].cancel()
    await asyncio.sleep(0.05)
    assert exits == [] and 5 in b.jobs and 5 not in b._tasks


@needs_docker
async def test_stopping_the_coordinator_keeps_a_local_job_for_reattach(tmp_path):
    from gpulake.runner import DockerRunner
    name = f"gctestep-job-{os.getpid()}"
    subprocess.run(["docker", "run", "-d", "--name", name, "--entrypoint", "sleep", IMG, "60"], check=True,
                   capture_output=True)
    exits = []
    try:
        r = DockerRunner({}, str(tmp_path), on_exit=lambda *a: exits.append(a), instance=f"gctestep{os.getpid()}")
        await r.reattach(3, name)
        await asyncio.sleep(1)
        r._tasks[3].cancel()
        await asyncio.sleep(0.2)
        assert exits == [] and not r.following(3)
        assert subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True,
                              text=True).stdout.strip() == "true"
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
