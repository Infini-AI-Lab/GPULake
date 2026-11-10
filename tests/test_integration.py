"""End-to-end test with real Docker + NVML.

Run with:  GPUCOORD_IT=1 GPUCOORD_IT_GPUS=4,5 pytest -s tests/test_integration.py
It starts a daemon on port 17071, a sandbox container on its own bridge network
(no GPUs, workspace bind-mounted at /work), and drives `gpurun` from inside it.
"""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("GPUCOORD_IT") != "1", reason="set GPUCOORD_IT=1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.environ.get("GPUCOORD_IT_IMAGE", "gt-infer:1")
GPUS = os.environ.get("GPUCOORD_IT_GPUS", "4,5").split(",")
PORT = 17071
SB, NET = "gpucoord-it-sb", "gpucoord-it-net"


def sh(*a, check=True, **kw):
    return subprocess.run(a, check=check, capture_output=True, text=True, **kw)


def ex(*cmd, timeout=120):
    """Run a command inside the sandbox."""
    return subprocess.run(["docker", "exec", SB, *cmd], capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope="module")
def env():
    tmp = tempfile.mkdtemp(prefix="gpucoord-it-")
    ws = os.path.join(tmp, "ws")
    os.makedirs(ws)
    cfg = os.path.join(tmp, "config.yaml")
    sock = f"{tmp}/admin.sock"
    if len(sock) > 100:  # unix socket path limit
        sock = os.path.expanduser(f"~/.gpucoord/it-{os.getpid()}.sock")
        os.makedirs(os.path.dirname(sock), exist_ok=True)
    with open(cfg, "w") as f:
        json.dump({
            "server": {"listen": [f"127.0.0.1:{PORT}", f"10.100.0.1:{PORT}"],
                       "public_url": f"http://10.100.0.1:{PORT}",
                       "admin_socket": sock, "db": f"{tmp}/db.sqlite",
                       "log_dir": f"{tmp}/logs", "tick": "1s", "instance": "gpucoord-it"},
            # Other people use this box; our test jobs need no GPU memory, so don't wait for idle GPUs.
            "pool": {"initial": [int(g) for g in GPUS], "settle": "5s", "respect_foreign": False},
            "runner": {"attach_grace": "5s", "stop_timeout": 5, "shm_size": "1g"},
            "policy": {"min_hours": 0.005, "expiry_grace": "5s", "expiry_warning": "1m", "claim_deadline": "10s",
                       "defaults": {"max_gpus_per_lease": 2, "max_concurrent_gpus": 3}},
        }, f)
    bin_ = os.path.join(ROOT, ".venv", "bin")
    log = open(os.path.join(tmp, "daemon.log"), "a")
    procs = []

    def start_daemon():
        procs.append(subprocess.Popen([f"{bin_}/gpu-coordinatord", "-c", cfg], stdout=log, stderr=subprocess.STDOUT))
        for _ in range(50):
            if os.path.exists(sock):
                break
            time.sleep(0.2)

    def restart_daemon():
        procs[-1].terminate()
        procs[-1].wait(10)
        os.path.exists(sock) and os.unlink(sock)
        start_daemon()

    start_daemon()
    gpuctl = [f"{bin_}/gpuctl", "-c", cfg]
    sh("docker", "rm", "-f", SB, check=False)
    sh("docker", "network", "rm", NET, check=False)
    sh("docker", "network", "create", NET)
    args = sh(*gpuctl, "docker-args", "--user", "it", "--agent", "agent-1", "--container", SB).stdout.split()
    sh("docker", "run", "-d", *args, "--network", NET, "-v", f"{ws}:/work", "-w", "/work",
       IMAGE, "sleep", "infinity")
    yield {"tmp": tmp, "ws": ws, "gpuctl": gpuctl, "cfg": cfg, "restart": restart_daemon}
    sh("docker", "rm", "-f", SB, SB + "-hard", check=False)
    for c in sh("docker", "ps", "-aq", "--filter", "label=gpucoord.instance=gpucoord-it").stdout.split():
        sh("docker", "rm", "-f", c, check=False)
    sh("docker", "network", "rm", NET, check=False)
    procs[-1].terminate()
    procs[-1].wait(10)
    print("\n---- daemon log ----\n" + open(os.path.join(tmp, "daemon.log")).read()[-6000:])
    shutil.rmtree(tmp, ignore_errors=True)
    if os.path.exists(sock):
        os.unlink(sock)


def jout(r):
    assert r.returncode in (0, 3, 4), r.stderr + r.stdout
    return json.loads(r.stdout)


def wait_for(fn, timeout=30, step=0.5):
    t = time.time()
    while time.time() - t < timeout:
        v = fn()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timed out")


def test_sandbox_has_no_gpus(env):
    r = ex("sh", "-c", "ls /dev/nvidia* 2>/dev/null | wc -l")
    assert r.stdout.strip() == "0"


def test_lease_run_release(env):
    v = jout(ex("gpurun", "request", "1", "0.1", "-p", "integration test", "-w", "30"))
    assert v["state"] == "granted", v
    lease, uuid = v["lease_id"], v["gpu_uuids"][0]
    # only the leased GPU is visible inside the job
    r = ex("gpurun", lease, "--", "nvidia-smi", "-L")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("GPU ") == 1 and uuid in r.stdout, r.stdout
    # workspace is shared, exit code propagates, stderr comes back
    r = ex("gpurun", lease, "--", "sh", "-c", "echo hello > out.txt; echo oops >&2; exit 7")
    assert r.returncode == 7 and "oops" in r.stdout + r.stderr
    assert open(os.path.join(env["ws"], "out.txt")).read() == "hello\n"
    # env from the sandbox shell is forwarded
    r = subprocess.run(["docker", "exec", "-e", "MY_FLAG=42", SB, "gpurun", lease, "--", "sh", "-c",
                        "echo flag=$MY_FLAG"], capture_output=True, text=True, timeout=60)
    assert "flag=42" in r.stdout
    # a detached server in the job is on the sandbox's localhost
    v = jout(ex("gpurun", "--detach", lease, "--", "python3", "-m", "http.server", "18123"))
    job = v["job_id"]
    r = wait_for(lambda: (lambda r: r if r.returncode == 0 else None)(
        ex("python3", "-c", "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:18123/').status)")))
    assert "200" in r.stdout
    assert jout(ex("gpurun", "stop", job))["state"] == "exited"
    # status + release
    s = jout(ex("gpurun", "status"))
    assert s["sandbox"] == SB and s["budgets"]
    r = jout(ex("gpurun", "release", lease))
    assert r["state"] == "released" and r["charged_gpu_hours"] > 0


def test_ctrl_c_and_lost_client_stop_job(env):
    lease = jout(ex("gpurun", "request", "1", "0.1", "-w", "30"))["lease_id"]
    # SIGTERM to the client -> job stopped
    p = subprocess.Popen(["docker", "exec", SB, "sh", "-c", f"exec gpurun {lease} -- sleep 300"])
    time.sleep(4)
    subprocess.run(["docker", "exec", SB, "pkill", "-TERM", "-f", "gpurun"])
    p.wait(60)
    st = jout(ex("gpurun", "status"))
    assert all(j["state"] != "running" for j in st["jobs"]), st["jobs"]
    # SIGKILL to the client -> job stopped after attach_grace
    p = subprocess.Popen(["docker", "exec", SB, "sh", "-c", f"exec gpurun {lease} -- sleep 300"])
    time.sleep(4)
    subprocess.run(["docker", "exec", SB, "pkill", "-KILL", "-f", "gpurun"])
    p.wait(30)
    wait_for(lambda: all(j["state"] != "running" for j in jout(ex("gpurun", "status"))["jobs"]), timeout=40)
    jout(ex("gpurun", "release", lease))


def test_batch_and_queueing(env):
    r = ex("gpurun", "batch", "-g", "2", "-t", "0.05", "-p", "batch", "--", "sh", "-c",
           "nvidia-smi -L | wc -l", timeout=180)
    assert r.returncode == 0 and r.stdout.strip() == "2", r.stdout + r.stderr
    assert "released" in r.stderr


def test_expiry_kills_job(env):
    v = jout(ex("gpurun", "request", "1", "0.005"))      # 18 s, grace 5 s
    r = ex("gpurun", v["lease_id"], "--", "sleep", "300", timeout=120)
    assert r.returncode != 0
    l = jout(ex("gpurun", "status"))["leases"]
    assert [x for x in l if x["lease_id"] == v["lease_id"]][0]["state"] == "expired"


def test_mcp_with_official_client(env):
    from mcp import ClientSession
    try:  # mcp >= 2
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client
    except ImportError:  # mcp 1.x
        streamable_http_client = None
        from mcp.client.streamable_http import streamablehttp_client

    # Protocol conformance with the official client, using a host token (only valid from 127.0.0.1).
    tok = sh(*env["gpuctl"], "token", "create", "--user", "it", "--agent", "mcp-host", "--host", "-q").stdout.strip()

    async def go():
        url, hdr = f"http://127.0.0.1:{PORT}/mcp", {"Authorization": f"Bearer {tok}"}
        if streamable_http_client:
            ctx = streamable_http_client(url, http_client=create_mcp_http_client(headers=hdr))
        else:
            ctx = streamablehttp_client(url, headers=hdr)
        async with ctx as streams:
            async with ClientSession(streams[0], streams[1]) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                assert "gpu_run" in names
                v = json.loads((await s.call_tool("gpu_request", {"gpus": 1, "hours": 0.1, "purpose": "mcp"})).content[0].text)
                assert v["state"] == "granted"
                out = await s.call_tool("gpu_run", {"lease_id": v["lease_id"], "command": "true"})
                assert getattr(out, "is_error", None) or getattr(out, "isError", None)   # host tokens can't run jobs
                rel = json.loads((await s.call_tool("gpu_release", {"lease_id": v["lease_id"]})).content[0].text)
                assert rel["state"] == "released"
                bad = await s.call_tool("gpu_release", {"lease_id": "L99999"})
                assert getattr(bad, "is_error", None) or getattr(bad, "isError", None)
    asyncio.run(go())


MCP_IN_SANDBOX = r"""
import json, os, urllib.request as u
def rpc(i, method, params=None):
    b = json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}).encode()
    r = u.Request(os.environ["GPU_COORD_URL"] + "/mcp", data=b, method="POST", headers={
        "Authorization": "Bearer " + os.environ["GPU_COORD_TOKEN"], "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream"})
    return json.load(u.urlopen(r, timeout=120))
def tool(i, name, args):
    res = rpc(i, "tools/call", {"name": name, "arguments": args})["result"]
    return json.loads(res["content"][0]["text"]), res["isError"]
rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
lease, err = tool(2, "gpu_request", {"gpus": 1, "hours": 0.1, "purpose": "mcp in sandbox"})
assert lease["state"] == "granted", lease
run, err = tool(3, "gpu_run", {"lease_id": lease["lease_id"], "command": "nvidia-smi -L; pwd", "wait_s": 60})
print(json.dumps(run))
tool(4, "gpu_release", {"lease_id": lease["lease_id"]})
"""


def test_mcp_gpu_run_from_sandbox(env):
    r = ex("python3", "-c", MCP_IN_SANDBOX)
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["exit_code"] == 0 and res["output_tail"].count("GPU 0") == 1 and "/work" in res["output_tail"]


def test_gpuctl_pool_and_status(env):
    out = sh(*env["gpuctl"], "status").stdout
    assert "pool: 2 GPUs" in out
    sh(*env["gpuctl"], "pool", "remove", GPUS[1])
    v = jout(ex("gpurun", "request", "2", "0.1"))
    assert v["state"] == "denied" and "only 1 GPU" in v["reason"]
    sh(*env["gpuctl"], "pool", "add", GPUS[1])
    assert "pool: 2 GPUs" in sh(*env["gpuctl"], "status").stdout


def test_token_from_other_sandbox_rejected(env):
    r = sh("docker", "run", "--rm", "--network", NET, "-e", "GPU_COORD_URL=http://10.100.0.1:17071",
           "-e", "GPU_COORD_TOKEN=" + sh("docker", "exec", SB, "printenv", "GPU_COORD_TOKEN").stdout.strip(),
           "-v", f"{ROOT}/client/gpurun:/usr/local/bin/gpurun:ro", IMAGE, "gpurun", "status", check=False)
    assert r.returncode == 125 and "bound to container" in r.stderr


def test_daemon_restart_keeps_leases_and_jobs(env):
    lease = jout(ex("gpurun", "request", "1", "0.1", "-w", "30"))["lease_id"]
    job = jout(ex("gpurun", "--detach", lease, "--", "sh", "-c", "echo before; sleep 300"))["job_id"]
    time.sleep(1)
    env["restart"]()
    st = jout(ex("gpurun", "status"))
    assert [l for l in st["leases"] if l["lease_id"] == lease][0]["state"] == "granted"
    assert [j for j in st["jobs"] if j["job_id"] == job][0]["state"] == "running"
    assert "before" in ex("gpurun", "logs", job).stdout
    assert jout(ex("gpurun", "stop", job))["state"] == "exited"
    jout(ex("gpurun", "release", lease))


def test_hardened_sandbox_settings_are_mirrored(env):
    """Non-root, cap-dropped, read-only sandbox: jobs get the same restrictions, even if asked for root."""
    hard = SB + "-hard"
    args = sh(*env["gpuctl"], "docker-args", "--user", "it", "--agent", "hard-1", "--container", hard).stdout.split()
    os.chmod(env["ws"], 0o777)
    sh("docker", "run", "-d", *args, "--network", NET, "--user", "1000:1000", "--cap-drop", "ALL",
       "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp",
       "-v", f"{env['ws']}:/work", "-w", "/work", IMAGE, "sleep", "infinity")
    lease = jout(subprocess.run(["docker", "exec", hard, "gpurun", "request", "1", "0.1"],
                                capture_output=True, text=True))["lease_id"]
    code = (
        "import json,os,urllib.request as u\n"
        "h={'Authorization':'Bearer '+os.environ['GPU_COORD_TOKEN'],'Content-Type':'application/json'}\n"
        "b=json.dumps({'argv':['sh','-c','id -u; grep CapEff /proc/self/status; touch /x 2>&1 || echo ro; touch /tmp/y && echo tmp-ok'],"
        "'user':'0:0','cwd':'/work'}).encode()\n"
        "j=json.load(u.urlopen(u.Request(os.environ['GPU_COORD_URL']+'/v1/leases/%s/jobs','POST',h) if False else "
        "u.Request(os.environ['GPU_COORD_URL']+'/v1/leases/%s/jobs',data=b,headers=h,method='POST')))\n"
        "j=json.load(u.urlopen(u.Request(os.environ['GPU_COORD_URL']+'/v1/jobs/'+j['job_id']+'?wait_s=30',headers=h)))\n"
        "print(u.urlopen(u.Request(os.environ['GPU_COORD_URL']+'/v1/jobs/'+j['job_id']+'/logs',headers=h)).read().decode())\n"
    ) % (lease, lease)
    r = subprocess.run(["docker", "exec", hard, "python3", "-c", code], capture_output=True, text=True, timeout=60)
    out = r.stdout
    assert out.splitlines()[0] == "1000", out + r.stderr
    assert "CapEff:\t0000000000000000" in out
    assert "ro" in out.split() and "tmp-ok" in out
    subprocess.run(["docker", "exec", hard, "gpurun", "release", lease], capture_output=True)


def test_expiry_warning_and_notify_signal(env):
    """Lease of 90 s, warning window 60 s, signal 70 s before expiry: the job gets SIGUSR1 at ~20 s
    and gpurun prints the expiry warning to stderr at ~30 s, while the job keeps streaming."""
    lease = jout(ex("gpurun", "request", "1", "0.025", "-w", "30"))["lease_id"]
    prog = ("import signal,sys,time\n"
            "signal.signal(signal.SIGUSR1, lambda *a: print('got USR1, checkpointing', flush=True))\n"
            "for i in range(40): time.sleep(1)\n"
            "print('done', flush=True)\n")
    r = subprocess.run(["docker", "exec", "-e", "GPURUN_WATCH_INTERVAL=2", SB, "gpurun", "--notify-signal", "USR1",
                        "--notify-before", "70s", lease, "--", "python3", "-c", prog],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "got USR1, checkpointing" in r.stdout and "done" in r.stdout
    assert f"warning: lease expires in" in r.stderr and f"gpurun extend {lease}" in r.stderr
    jout(ex("gpurun", "release", lease))


def test_gpus_handed_over_only_after_old_job_dies(env):
    """A job that ignores SIGTERM keeps its GPUs blocked until docker kills it (stop_timeout 5 s)."""
    lease = jout(ex("gpurun", "request", "2", "0.1", "-w", "30"))["lease_id"]
    jout(ex("gpurun", "--detach", lease, "--", "sh", "-c", "trap '' TERM; while true; do sleep 1; done"))
    time.sleep(1)
    jout(ex("gpurun", "release", lease))
    t0 = time.time()
    v = jout(ex("gpurun", "request", "1", "0.1"))
    assert v["state"] == "queued", v                           # the old job is still on both GPUs
    v = jout(ex("gpurun", "wait", v["lease_id"], "-t", "60"))
    assert v["state"] == "granted" and 3 < time.time() - t0 < 30
    jout(ex("gpurun", "release", v["lease_id"]))


def test_sandbox_token_rejected_from_host(env):
    tok = sh("docker", "exec", SB, "printenv", "GPU_COORD_TOKEN").stdout.strip()
    r = subprocess.run([os.path.join(ROOT, "client", "gpurun"), "status"], capture_output=True, text=True,
                       env=dict(os.environ, GPU_COORD_URL=f"http://127.0.0.1:{PORT}", GPU_COORD_TOKEN=tok))
    assert r.returncode == 125 and "belongs to a sandbox" in r.stderr


def test_docker_args_keeps_token_off_command_line(env):
    out = sh(*env["gpuctl"], "docker-args", "--user", "it", "--agent", "args-check").stdout
    assert "gct_" not in out and "--env-file" in out
    path = out.split("--env-file")[1].split()[0]
    assert oct(os.stat(path).st_mode & 0o777) == "0o600" and "GPU_COORD_TOKEN=gct_" in open(path).read()
    sh(*env["gpuctl"], "token", "revoke", "--user", "it", "--agent", "args-check")
    assert not os.path.exists(path)


def test_grant_notice_and_claim_deadline(env):
    """A queued request granted while the agent is busy elsewhere (here: an admin revokes the lease that
    held the GPUs): the agent's next call of any kind carries a notice and claims it. A grant nobody
    hears about is requeued, then cancelled (claim deadline 10 s in this config)."""
    # granted during the agent's own call: that call's response already carries the notice
    big = jout(ex("gpurun", "request", "2", "0.1", "-w", "30"))["lease_id"]
    queued = jout(ex("gpurun", "request", "1", "0.1"))
    assert queued["state"] == "queued"
    r = ex("gpurun", "release", big)
    assert f"notice: {queued['lease_id']} was granted" in r.stderr, r.stderr
    jout(ex("gpurun", "release", queued["lease_id"]))

    # granted while the agent is elsewhere: told (and claimed) on its next unrelated call
    big = jout(ex("gpurun", "request", "2", "0.1", "-w", "30"))["lease_id"]
    queued = jout(ex("gpurun", "request", "1", "0.1"))
    sh(*env["gpuctl"], "revoke", big)
    assert "unclaimed" in sh(*env["gpuctl"], "--json", "status").stdout
    time.sleep(3)
    r = ex("gpurun", "release", big)                           # unrelated: big is already revoked
    assert f"notice: {queued['lease_id']} was granted" in r.stderr, r.stderr
    st = jout(ex("gpurun", "status"))
    q = [l for l in st["leases"] if l["lease_id"] == queued["lease_id"]][0]
    assert q["state"] == "granted" and q["charged_gpu_hours"] < 0.01   # clock started at the claim
    jout(ex("gpurun", "release", queued["lease_id"]))

    # nobody hears about it: requeued after 10 s, cancelled after the second miss
    big = jout(ex("gpurun", "request", "2", "0.1", "-w", "30"))["lease_id"]
    queued = jout(ex("gpurun", "request", "1", "0.1"))
    sh(*env["gpuctl"], "revoke", big)
    time.sleep(25)
    r = ex("gpurun", "release", big)
    assert f"notice: {queued['lease_id']} cancelled: GPUs were granted twice but not claimed" in r.stderr, r.stderr


def test_mcp_stdio_bridge(env):
    """`gpurun mcp` turns the coordinator's /mcp into a stdio MCP server (Harbor's stdio mcp_servers)."""
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "gpu_status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "gpu_release",
                                                                       "arguments": {"lease_id": "L999999"}}},
    ]
    r = subprocess.run(["docker", "exec", "-i", SB, "gpurun", "mcp"], input="".join(json.dumps(m) + "\n" for m in msgs),
                       capture_output=True, text=True, timeout=60)
    out = {o["id"]: o for o in map(json.loads, r.stdout.splitlines())}
    assert set(out) == {1, 2, 3, 4}, r.stdout + r.stderr          # no reply to the notification
    assert out[1]["result"]["serverInfo"]["name"] == "gpucoord"
    assert "gpu_request" in {t["name"] for t in out[2]["result"]["tools"]}
    assert json.loads(out[3]["result"]["content"][0]["text"])["agent"] == "it/agent-1"
    assert out[4]["result"]["isError"] is True


def test_retry_denied_waits_for_own_leases(env):
    # agent limit is 3 GPUs held or queued: hold 2, ask for 2 more
    v = jout(ex("gpurun", "request", "2", "0.05", "-p", "hold"))
    assert v["state"] == "granted", v
    d = jout(ex("gpurun", "request", "2", "0.05", "-p", "no retry"))
    assert d["state"] == "denied" and d["retryable"], d
    rel = subprocess.Popen(["sh", "-c", f"sleep 6; docker exec {SB} gpurun release {v['lease_id']}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = time.time()
    r = ex("gpurun", "request", "2", "0.05", "-w", "60", "--retry-denied", "-p", "retry", timeout=90)
    rel.wait(30)
    g = jout(r)
    assert g["state"] == "granted" and 5 < time.time() - t < 40, (g, r.stderr)
    assert "retrying" in r.stderr
    # the job container carries the sandbox label (Harbor teardown waits on it)
    j = jout(ex("gpurun", "--detach", g["lease_id"], "--", "sleep", "30"))
    names = sh("docker", "ps", "--filter", f"label=gpucoord.sandbox={SB}", "--format", "{{.Names}}").stdout.split()
    assert len(names) == 1, names
    ex("gpurun", "release", g["lease_id"])
    wait_for(lambda: not sh("docker", "ps", "-q", "--filter", f"label=gpucoord.sandbox={SB}").stdout.strip(), 60)
    assert j["job_id"]


def test_foreign_process_on_leased_gpu(env):
    """A real CUDA context from an unrelated container on a leased GPU is reported to the agent and
    to admins; the lease's own CUDA job is not."""
    shutil.copy(os.path.join(ROOT, "tests/cuda_ctx.py"), os.path.join(env["ws"], "cuda_ctx.py"))
    v = jout(ex("gpurun", "request", "1", "0.1", "-p", "contention test", "-w", "60"))
    assert v["state"] == "granted", v
    lease, uuid = v["lease_id"], v["gpu_uuids"][0]

    def view():
        return next(l for l in jout(ex("gpurun", "status"))["leases"] if l["lease_id"] == lease)

    def nforeign():  # via admin status, which (unlike the agent's own calls) doesn't count as "agent told"
        adm = json.loads(sh(*env["gpuctl"], "--json", "status").stdout)
        f = next(g for g in adm["gpus"] if g["uuid"] == uuid)["foreign_on_lease"]
        return (f or {}).get("processes") or 0

    base = nforeign()  # other users' processes on this GPU, if any (respect_foreign is off in tests)
    j = jout(ex("gpurun", "--detach", lease, "--", "python3", "/work/cuda_ctx.py", "120"))["job_id"]
    wait_for(lambda: "context ready" in ex("gpurun", "logs", j).stdout, 60)
    time.sleep(4)                                   # a few ticks with our own context on the GPU
    assert nforeign() == base, view()               # own job: not foreign
    fname = "gpucoord-it-foreign"
    sh("docker", "rm", "-f", fname, check=False)
    sh("docker", "run", "-d", "--rm", "--name", fname, "--gpus", f"device={uuid}",
       "-v", f"{ROOT}/tests/cuda_ctx.py:/c.py:ro", IMAGE, "python3", "/c.py", "120")
    try:
        wait_for(lambda: nforeign() == base + 1, 60)
        # the agent is told on its next call of any kind (here: a job view, which doesn't show the lease)
        r = ex("python3", "-c", "import json,os,urllib.request as u;"
               "q=u.Request(os.environ['GPU_COORD_URL']+'/v1/jobs/" + j + "',"
               "headers={'Authorization':'Bearer '+os.environ['GPU_COORD_TOKEN']});"
               "print(json.dumps(json.load(u.urlopen(q))))")
        notices = json.loads(r.stdout).get("notices") or []
        if base == 0:
            assert any("outside this lease" in n for n in notices), (r.stdout, r.stderr)
        vw = view()                                 # and the lease view carries it as a warning
        assert vw["foreign"][0]["gpu"] is not None and any("outside this lease" in w for w in vw["warnings"])
        adm = json.loads(sh(*env["gpuctl"], "--json", "status").stdout)
        g = next(g for g in adm["gpus"] if g["uuid"] == uuid)
        assert g["foreign_on_lease"] and g["foreign_on_lease"]["mem_mib"] > 0, g
    finally:
        sh("docker", "rm", "-f", fname, check=False)
    wait_for(lambda: nforeign() == base, 60)
    if base == 0:
        v2 = view()
        assert "foreign" not in v2 and v2.get("contended_s", 0) > 0, v2
    r = jout(ex("gpurun", "release", lease))
    assert r["state"] == "released"


def test_snapshot_job_sees_changes_outside_the_workspace(env):
    """Without --snapshot a job runs on the sandbox's image (only the shared volumes are live); with it,
    the job starts from a commit of the sandbox, e.g. a patched installed library."""
    assert ex("sh", "-c", "echo patched > /opt/snapcheck.txt").returncode == 0
    v = jout(ex("gpurun", "request", "1", "0.1", "-p", "snapshot test", "-w", "60"))
    assert v["state"] == "granted", v
    lease = v["lease_id"]
    r = ex("gpurun", lease, "--", "sh", "-c", "cat /opt/snapcheck.txt 2>/dev/null || echo missing")
    assert "missing" in r.stdout, r.stdout
    r = ex("gpurun", "--snapshot", lease, "--", "sh", "-c", "cat /opt/snapcheck.txt; nvidia-smi -L | wc -l; "
           "echo out > /opt/from-job.txt; echo ws > /work/from-job.txt")
    assert r.returncode == 0 and "patched" in r.stdout and "\n1\n" in "\n" + r.stdout, r.stdout + r.stderr
    # shared volumes stay live both ways; writes elsewhere stay in the job
    assert open(os.path.join(env["ws"], "from-job.txt")).read() == "ws\n"
    assert ex("test", "-e", "/opt/from-job.txt").returncode != 0
    # sandbox default via env, and the job view records it; the snapshot image is removed afterwards
    j = jout(subprocess.run(["docker", "exec", "-e", "GPU_COORD_SNAPSHOT=1", SB, "gpurun", "--detach", lease, "--",
                             "cat", "/opt/snapcheck.txt"], capture_output=True, text=True, timeout=300))
    assert j["snapshot"] is True and j["snapshot_s"] >= 0, j
    wait_for(lambda: "patched" in ex("gpurun", "logs", j["job_id"]).stdout, 60)
    wait_for(lambda: not sh("docker", "image", "ls", "-q", "--filter",
                            "label=gpucoord.snapshot=gpucoord-it").stdout.strip(), 60)
    jout(ex("gpurun", "release", lease))
    ex("rm", "-f", "/opt/snapcheck.txt")


def test_submit_queues_runs_snapshot_from_submit_time_and_frees_gpus(env):
    """gpurun submit returns at once; a queued job starts by itself when GPUs free up, runs the sandbox as it
    was at submit time (--snapshot), releases its lease when it exits, and `gpurun job --wait` returns its
    exit code."""
    n = len(GPUS)
    first = jout(ex("gpurun", "submit", "-g", str(n), "-t", "0.02", "-p", "hog", "--", "sleep", "6"))
    assert first["state"] in ("starting", "running", "queued"), first
    assert ex("sh", "-c", "echo v1 > /opt/cand.txt").returncode == 0
    second = jout(ex("gpurun", "submit", "-g", "1", "-t", "0.02", "--snapshot", "--", "sh", "-c",
                     "cat /opt/cand.txt; nvidia-smi -L | wc -l; exit 7"))
    assert second["state"] == "queued" and second["queue_position"] == 1, second
    assert ex("sh", "-c", "echo v2 > /opt/cand.txt").returncode == 0   # the agent keeps editing
    r = ex("gpurun", "job", second["job_id"], "--wait", "120", timeout=180)
    v = json.loads(r.stdout)
    assert r.returncode == 7 and v["state"] == "exited" and v["queued_s"] >= 3, (r.returncode, v)
    out = ex("gpurun", "logs", second["job_id"]).stdout
    assert out.split() == ["v1", "1"], out                              # what it had at submit time, 1 GPU
    first_v = jout(ex("gpurun", "job", first["job_id"]))
    assert first_v["state"] == "exited" and first_v["exit_code"] == 0
    st = jout(ex("gpurun", "status"))
    assert not [l for l in st["leases"] if l["state"] in ("queued", "granted")], st["leases"]
    r = ex("gpurun", "job", "J999999")
    assert r.returncode != 0
    ex("rm", "-f", "/opt/cand.txt")


def test_short_lived_gpu_processes_in_own_job_are_not_foreign(env):
    """A job that starts and ends many short CUDA processes (like nvcc -arch=native's GPU probe): NVML lists
    some of them after they already exited. They must not be reported as foreign use."""
    shutil.copy(os.path.join(ROOT, "tests", "cuda_ctx.py"), os.path.join(env["ws"], "cuda_ctx.py"))
    v = jout(ex("gpurun", "request", "1", "0.1", "-p", "short-lived cuda", "-w", "60"))
    assert v["state"] == "granted", v
    r = ex("gpurun", v["lease_id"], "--", "sh", "-c", "for i in $(seq 40); do python3 cuda_ctx.py 0.05 >/dev/null; done",
           timeout=300)
    assert r.returncode == 0, r.stderr
    log = open(os.path.join(env["tmp"], "daemon.log")).read()
    lid = v["lease_id"]
    assert f"{lid} (it/agent-1): GPU" not in log, [l for l in log.splitlines() if "outside the lease" in l]
    jout(ex("gpurun", "release", lid))
