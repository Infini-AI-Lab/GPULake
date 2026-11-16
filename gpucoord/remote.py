"""Remote GPU machines (RunPod, Vast.ai; Modal and Daytona sandboxes; or a local Docker container standing in
for one) behind the runner interface the coordinator uses for local GPUs.

A remote backend owns `slots` pool GPUs, named "<backend>:0", "<backend>:1", ... A lease granted on k of them
gets one machine with k GPUs: created when the lease is granted, kept warm for `keep_warm` after it ends (only
the same agent's next lease may reuse it, so no files or processes pass between agents), then terminated.

A job on a machine runs in the backend's image, not the sandbox's. Its working directory is copied from the
sandbox (or from the sandbox snapshot, with --snapshot) to the same path on the machine before it starts, and
the files it creates or changes there are copied back when it exits. Other paths and the sandbox's localhost
are not shared. Output streams back into the same per-job log file as a local job.

Providers differ only in how a machine is created, looked up, terminated and listed:
  create(name, gpus, image, pubkey, pull_auth) -> (machine id, $/hour)
  status(id) -> {"state": "booting" | "running" | "gone", "transport": Transport | None, "detail": str}
  terminate(id); list(prefix) -> [machine id]
The transport runs shell commands there: SSH (RunPod, Vast.ai), docker exec (docker), or the platform's SDK
(Modal, Daytona). A transport that cannot follow a growing file (Daytona) has the job's log polled instead.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import time
from dataclasses import asdict, dataclass, field

from .config import parse_duration
from .inventory import GpuInfo
from .runner import DROP_ENV, MachineUnavailable, RunnerError, Sandbox, sh

log = logging.getLogger("gpucoord.remote")

WORK = "/gpucoord"   # job scripts, logs and exit codes on a machine
# Environment the sandbox has that would break the machine's own toolchain.
REMOTE_DROP_ENV = DROP_ENV | {"PATH", "LD_LIBRARY_PATH", "HOME", "CUDA_HOME", "CUDA_PATH", "VIRTUAL_ENV",
                              "CONDA_PREFIX", "PYTHONHOME", "NVIDIA_DRIVER_CAPABILITIES", "LIBRARY_PATH"}
# A job's environment comes from the agent's process (gpurun sends it), which holds the agent's own logins
# (Claude / Codex tokens, API keys). Those must not reach a machine rented from someone else.
SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|SESSION|^CLAUDE|^ANTHROPIC|^OPENAI|"
                         r"^CODEX|^GEMINI|^GOOGLE_APPLICATION|^AWS_|^AZURE_|^HF_|^HUGGING", re.I)


def remote_env(env: dict, allow=()) -> dict:
    """The part of a job's environment that may be sent to a rented machine."""
    return {k: v for k, v in env.items() if k in allow or (k not in REMOTE_DROP_ENV and not SECRET_NAME.search(k)
                                                           and k.isidentifier() and "\n" not in v)}


# An SSH session does not get the environment the image declares (Dockerfile ENV: PATH to nvcc, CUDA_HOME, ...);
# the container's main process has it.
IMAGE_ENV = ("if [ -r /proc/1/environ ]; then tr '\\0' '\\n' < /proc/1/environ | while IFS= read -r kv; do\n"
             "  case \"$kv\" in PATH=*|LD_LIBRARY_PATH=*|LIBRARY_PATH=*|CUDA_HOME=*|CUDA_PATH=*|CUDA_VERSION=*|"
             "NVIDIA_*|CONDA_*|VIRTUAL_ENV=*|PYTHONPATH=*|LANG=*|LC_ALL=*) printf 'export %s\\n' \"$(printf %s \"$kv\" | "
             "sed \"s/=\\(.*\\)/='\\1'/\")\";; esac\n"
             "done > /tmp/.gpucoord-image-env; . /tmp/.gpucoord-image-env; fi\n"
             "export PATH=\"$PATH:/usr/local/cuda/bin:/usr/local/nvidia/bin\"\n")


# ============================================================================ transports
class _Later(Exception):
    pass


class Transport:
    """Runs shell commands on a machine."""
    streams = True   # can follow a growing log live (else the backend polls it)

    def argv(self, cmd: str) -> list[str]:
        raise NotImplementedError

    async def run(self, cmd: str, stdin: bytes | str | None = None, stdin_file: str | None = None,
                  stdout_file: str | None = None, timeout: float = 120) -> tuple[int, str, str]:
        """stdout goes to stdout_file (appended) instead of the result when given."""
        inp = open(stdin_file, "rb") if stdin_file else (asyncio.subprocess.PIPE if stdin is not None else
                                                         asyncio.subprocess.DEVNULL)
        out = open(stdout_file, "ab") if stdout_file else asyncio.subprocess.PIPE
        try:
            p = await asyncio.create_subprocess_exec(*self.argv(cmd), stdin=inp, stdout=out,
                                                     stderr=asyncio.subprocess.PIPE)
            data = stdin.encode() if isinstance(stdin, str) else stdin
            try:
                o, e = await asyncio.wait_for(p.communicate(data), timeout)
            except asyncio.TimeoutError:
                p.kill()
                await p.wait()
                return -1, "", f"timeout after {timeout:.0f}s"
            return p.returncode, (o or b"").decode(errors="replace"), (e or b"").decode(errors="replace")
        finally:
            if stdin_file:
                inp.close()
            if stdout_file:
                out.close()


class Ssh(Transport):
    def __init__(self, host: str, port: int, user: str, key: str):
        self.host, self.port, self.user, self.key = host, int(port), user, key

    def argv(self, cmd):
        return ["ssh", "-i", self.key, "-p", str(self.port), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                f"{self.user}@{self.host}", cmd]

    def __repr__(self):
        return f"ssh {self.user}@{self.host}:{self.port}"


class DockerExec(Transport):
    def __init__(self, container: str):
        self.container = container

    def argv(self, cmd):
        return ["docker", "exec", "-i", self.container, "sh", "-c", cmd]

    def __repr__(self):
        return f"docker exec {self.container}"


# ============================================================================ providers
class _Http:
    def __init__(self, cfg: dict, key_env: str):
        self.cfg = cfg
        kf = os.path.expanduser(cfg.get("api_key_file") or "")
        self.key = (open(kf).read().strip() if kf and os.path.exists(kf) else os.environ.get(key_env, ""))
        if not self.key:
            raise SystemExit(f"backend {cfg['_name']!r}: no API key (set api_key_file, or {key_env})")

    async def req(self, method: str, url: str, body=None, ok=(200, 201, 202, 204)):
        import aiohttp
        for attempt in range(6):
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as s:
                async with s.request(method, url, json=body, headers={"Authorization": f"Bearer {self.key}"}) as r:
                    text = await r.text()
                    if r.status == 429 and attempt < 5 and "hour" not in text:   # per-minute limit: back off
                        await asyncio.sleep(min(60, 5 * 2 ** attempt))
                        continue
                    return self._result(r.status, text, method, url, ok)

    def _result(self, status, text, method, url, ok):
        if status == 404:
            return 404, None
        if status in (401, 403):
            raise RunnerError(f"{self.cfg['_name']}: the provider refused the API key (HTTP {status} on "
                              f"{method} {url.split('?')[0]}): it is invalid, or lacks permission to "
                              f"{'read' if method == 'GET' else 'create or change'} machines")
        if status not in ok:
            raise RunnerError(f"{method} {url.split('?')[0]}: HTTP {status}: {text[:500]}")
        try:
            return status, json.loads(text) if text else None
        except ValueError:
            return status, text


SSHD_INSTALL = ("(command -v sshd >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install "
                "-y -qq openssh-server >/dev/null)) && mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh")
RUNPOD_SSHD = (SSHD_INSTALL + " && echo \"$PUBLIC_KEY\" >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys"
               " && /usr/sbin/sshd && sleep infinity")


class RunPod(_Http):
    """RunPod pods (REST API v1). The pod image must run sshd with PUBLIC_KEY, as RunPod's own images do."""
    API = "https://rest.runpod.io/v1"

    def __init__(self, cfg):
        super().__init__(cfg, "RUNPOD_API_KEY")

    async def create(self, name, gpus, image, pubkey, pull_auth=None):
        c = self.cfg
        body = {"name": name, "imageName": image, "gpuTypeIds": list(_as_list(c["gpu_type"])), "gpuCount": gpus,
                "containerDiskInGb": int(c.get("disk_gb", 50)),
                "volumeInGb": 0, "ports": ["22/tcp"], "env": dict(c.get("env") or {}, PUBLIC_KEY=pubkey)}
        if c.get("data_centers"):
            body["dataCenterIds"] = list(_as_list(c["data_centers"]))
        if c.get("min_cuda"):
            body["allowedCudaVersions"] = [v for v in ("11.8", "12.0", "12.1", "12.2", "12.3", "12.4", "12.5", "12.6",
                                                       "12.7", "12.8", "12.9", "13.0")   # what the API accepts
                                           if tuple(map(int, v.split("."))) >= tuple(map(int, str(c["min_cuda"]).split(".")))]
        if not image.startswith("runpod/"):   # RunPod's own images start sshd with PUBLIC_KEY; others need help
            body["dockerEntrypoint"] = ["bash", "-c"]   # (an image's own ENTRYPOINT would get the command as args)
            body["dockerStartCmd"] = [RUNPOD_SSHD]
        if pull_auth:
            body["containerRegistryAuthId"] = await self._registry_auth(*pull_auth)
        err = None
        for cloud in _as_list(c.get("cloud_type", "SECURE")):   # e.g. [SECURE, COMMUNITY]: the next when one is out
            try:
                _, d = await self.req("POST", f"{self.API}/pods", dict(body, cloudType=cloud))
                return d["id"], float(d.get("costPerHr") or 0)
            except RunnerError as e:
                if "no instances currently available" not in str(e):
                    raise
                err = e
        raise RunnerError(f"RunPod has no {gpus}x {' / '.join(_as_list(c['gpu_type']))} available right now "
                          f"({' or '.join(_as_list(c.get('cloud_type', 'SECURE')))} cloud)") from err

    async def _registry_auth(self, user, password) -> str:
        """RunPod pulls private images with a stored credential: create it once (named after its content)."""
        name = "gpucoord-" + hashlib.sha256(f"{user}:{password}".encode()).hexdigest()[:12]
        _, d = await self.req("GET", f"{self.API}/containerregistryauth")
        for a in d or []:
            if a.get("name") == name:
                return a["id"]
        _, d = await self.req("POST", f"{self.API}/containerregistryauth",
                              {"name": name, "username": user, "password": password})
        return d["id"]

    GQL = "https://api.runpod.io/graphql"

    async def _gql(self, query: str) -> dict:
        """RunPod's GraphQL API: a separate rate limit, used when the REST API is exhausted."""
        _, d = await self.req("POST", self.GQL, {"query": query})
        if (d or {}).get("errors"):
            raise RunnerError(f"RunPod GraphQL: {d['errors'][0].get('message')}")
        return (d or {}).get("data") or {}

    async def _rest_or_gql(self, rest, gql):
        try:
            return await rest()
        except RunnerError as e:
            if "HTTP 429" not in str(e):
                raise
            log.info("RunPod REST API rate-limited; using GraphQL")
            return await gql()

    async def status(self, mid):
        return await self._rest_or_gql(lambda: self._status_rest(mid), lambda: self._status_gql(mid))

    async def _status_gql(self, mid):
        d = (await self._gql('query { pod(input: {podId: "%s"}) { desiredStatus runtime { ports { ip isIpPublic '
                             'privatePort publicPort } } } }' % mid)).get("pod")
        if not d or d.get("desiredStatus") == "TERMINATED":
            return {"state": "gone", "transport": None, "detail": "pod not found"}
        port = next((p for p in ((d.get("runtime") or {}).get("ports") or [])
                     if p.get("privatePort") == 22 and p.get("isIpPublic")), None)
        if d.get("desiredStatus") == "RUNNING" and port:
            return {"state": "running", "transport": Ssh(port["ip"], port["publicPort"], "root", self.cfg["_key"]),
                    "detail": ""}
        return {"state": "booting", "transport": None, "detail": d.get("desiredStatus") or ""}

    async def _status_rest(self, mid):
        code, d = await self.req("GET", f"{self.API}/pods/{mid}")
        if code == 404 or not d or d.get("desiredStatus") == "TERMINATED":
            return {"state": "gone", "transport": None, "detail": "pod not found"}
        ip, port = d.get("publicIp"), (d.get("portMappings") or {}).get("22")
        if d.get("desiredStatus") == "RUNNING" and ip and port:
            return {"state": "running", "transport": Ssh(ip, port, "root", self.cfg["_key"]), "detail": ""}
        return {"state": "booting", "transport": None, "detail": d.get("desiredStatus") or ""}

    async def terminate(self, mid):
        await self._rest_or_gql(lambda: self.req("DELETE", f"{self.API}/pods/{mid}"),
                                lambda: self._gql('mutation { podTerminate(input: {podId: "%s"}) }' % mid))

    async def list(self, prefix):
        async def rest():
            _, d = await self.req("GET", f"{self.API}/pods")
            return [p["id"] for p in (d or []) if str(p.get("name", "")).startswith(prefix)]

        async def gql():
            pods = ((await self._gql("query { myself { pods { id name } } }")).get("myself") or {}).get("pods") or []
            return [p["id"] for p in pods if str(p.get("name", "")).startswith(prefix)]
        return await self._rest_or_gql(rest, gql)


class Vast(_Http):
    """Vast.ai instances: rents the cheapest matching verified on-demand offer."""
    API = "https://console.vast.ai/api/v0"

    def __init__(self, cfg):
        super().__init__(cfg, "VAST_API_KEY")

    async def create(self, name, gpus, image, pubkey, pull_auth=None):
        c = self.cfg
        q = {"verified": {"eq": True}, "external": {"eq": False}, "rentable": {"eq": True}, "rented": {"eq": False},
             "gpu_name": {"eq": c["gpu_type"]}, "num_gpus": {"eq": gpus},
             "disk_space": {"gte": int(c.get("disk_gb", 50))}, "order": [["dph_total", "asc"]],
             "type": "on-demand", "limit": 50}
        if c.get("max_price_per_hour"):
            q["dph_total"] = {"lte": float(c["max_price_per_hour"])}
        if c.get("min_cuda"):
            q["cuda_max_good"] = {"gte": float(c["min_cuda"])}
        rel, down = float(c.get("min_reliability", 0.97)), float(c.get("min_inet_down_mbps", 200))
        tried: set = set()
        r = None
        for search in range(2):   # listings go stale on a busy market: try many offers, then search again
            _, d = await self.req("POST", f"{self.API}/bundles/", q)
            # the cheapest offers are often unreliable hosts or slow links (the image is pulled at start)
            offers = [o for o in (d or {}).get("offers") or [] if o["id"] not in tried
                      and (o.get("reliability2") or o.get("reliability") or 0) >= rel and (o.get("inet_down") or 0) >= down]
            if not offers and search == 0:
                raise RunnerError(f"Vast.ai has no rentable offer of {gpus}x {c['gpu_type']} (reliability >= {rel}, "
                                  f"download >= {down:.0f} Mbps) right now")
            res = await self._rent(offers[:10], tried, name, image, pubkey, pull_auth)
            if isinstance(res, tuple):
                return res
            r = res
        raise RunnerError(f"Vast.ai: none of the {len(tried)} cheapest qualifying offers could be rented (last: {r})")

    async def _rent(self, offers, tried, name, image, pubkey, pull_auth):
        c = self.cfg
        onstart = ""
        if c.get("start_sshd"):   # images Vast's own ssh setup does not handle (seen: Ubuntu 24.04 CUDA images)
            onstart = (SSHD_INSTALL + f" && echo {shlex.quote(pubkey)} >> /root/.ssh/authorized_keys && "
                       "chmod 600 /root/.ssh/authorized_keys && (pgrep -x sshd >/dev/null || /usr/sbin/sshd)")
        env = {str(k): str(v) for k, v in (c.get("env") or {}).items()}   # (the CLI's -e KEY=VALUE)
        r, o = None, None
        for o in offers:   # an offer can be rented by someone else between the search and here: try the next
            tried.add(o["id"])
            try:
                body = {"client_id": "me", "image": image, "disk": int(c.get("disk_gb", 50)),
                        "label": name, "runtype": "ssh", "onstart": onstart, "env": env}
                if pull_auth:
                    body["image_login"] = f"-u {pull_auth[0]} -p {pull_auth[1]} {image.split('/')[0]}"
                _, r = await self.req("PUT", f"{self.API}/asks/{o['id']}/", body)
            except RunnerError as e:
                if "no_such_ask" not in str(e) and "not available" not in str(e):
                    raise
                r = {"error": str(e)[-300:]}
                continue
            if (r or {}).get("success"):
                break
        if not (r or {}).get("success"):
            return r
        mid = str(r["new_contract"])
        await self.req("POST", f"{self.API}/instances/{mid}/ssh/", {"ssh_key": pubkey})
        return mid, float(o.get("dph_total") or 0)

    async def status(self, mid):
        code, d = await self.req("GET", f"{self.API}/instances/{mid}/?owner=me")
        i = (d or {}).get("instances") if code != 404 else None
        if not i:
            return {"state": "gone", "transport": None, "detail": "instance not found"}
        st = i.get("actual_status") or ""
        if st in ("exited", "offline") and i.get("intended_status") == "stopped":
            return {"state": "gone", "transport": None, "detail": st}
        if st == "running" and i.get("ssh_host") and i.get("ssh_port"):
            return {"state": "running", "transport": Ssh(i["ssh_host"], i["ssh_port"], "root", self.cfg["_key"]),
                    "detail": ""}
        return {"state": "booting", "transport": None, "detail": st or i.get("status_msg") or ""}

    async def terminate(self, mid):
        await self.req("DELETE", f"{self.API}/instances/{mid}/", {})

    async def list(self, prefix):
        _, d = await self.req("GET", f"{self.API}/instances/?owner=me")
        return [str(i["id"]) for i in (d or {}).get("instances") or [] if str(i.get("label") or "").startswith(prefix)]


class DockerMachines:
    """Containers on this host standing in for rented machines: the remote path end to end, for free.
    `gpus`: local GPU indices the machines may use (empty: machines without GPUs, for tests)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.free_gpus = [str(g) for g in cfg.get("gpus") or []]

    async def _used(self, prefix):
        rc, out, _ = await sh("docker", "ps", "-a", "--filter", f"name={prefix}", "--format",
                              '{{.Label "gpucoord.machine.gpus"}}')
        return {g for line in out.split() for g in line.split(",") if g}

    async def create(self, name, gpus, image, pubkey, pull_auth=None):
        args = ["docker", "run", "-d", "--init", "--name", name, "--label", "gpucoord.machine=1",
                "--shm-size", str(self.cfg.get("shm_size", "8g"))]
        if self.free_gpus:
            used = await self._used(name.rsplit("-", 1)[0])
            rc, out, _ = await sh("nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
            for line in out.splitlines() if rc == 0 else []:   # never on a GPU someone else is using
                i, mem = (x.strip() for x in line.split(","))
                if int(float(mem)) > 1024:
                    used.add(i)
            pick = [g for g in self.free_gpus if g not in used][:gpus]
            if len(pick) < gpus:
                raise RunnerError(f"no free local GPU for a {gpus}-GPU machine")
            args += ["--gpus", f'"device={",".join(pick)}"', "--label", f"gpucoord.machine.gpus={','.join(pick)}"]
        rc, out, err = await sh(*args, "--entrypoint", "sleep", image, "infinity", timeout=300)
        if rc != 0:
            raise RunnerError(f"docker run failed: {err.strip() or out.strip()}")
        return name, 0.0

    async def status(self, mid):
        rc, out, _ = await sh("docker", "inspect", "-f", "{{.State.Running}}", mid)
        if rc != 0:
            return {"state": "gone", "transport": None, "detail": "container not found"}
        if out.strip() == "true":
            return {"state": "running", "transport": DockerExec(mid), "detail": ""}
        return {"state": "booting", "transport": None, "detail": "not running"}

    async def terminate(self, mid):
        await sh("docker", "rm", "-f", mid)

    async def list(self, prefix):
        rc, out, _ = await sh("docker", "ps", "-a", "--filter", f"name={prefix}", "--format", "{{.Names}}")
        return [n for n in out.split() if n.startswith(prefix)]


# ---------------------------------------------------------------------------- sandbox platforms (SDK, no SSH)
class ModalTransport(Transport):
    """Commands in a Modal Sandbox through the SDK: binary-safe stdin/stdout streams."""

    def __init__(self, sb):
        self.sb = sb

    def __repr__(self):
        return f"modal sandbox {self.sb.object_id}"

    async def run(self, cmd, stdin=None, stdin_file=None, stdout_file=None, timeout=120):
        try:
            return await asyncio.wait_for(self._run(cmd, stdin, stdin_file, stdout_file), timeout)
        except asyncio.TimeoutError:
            return -1, "", f"timeout after {timeout:.0f}s"
        except asyncio.CancelledError:
            raise
        except Exception as e:   # the SDK raises when the sandbox goes away: report it like a dropped connection
            return 255, "", f"{type(e).__name__}: {e}"

    async def _run(self, cmd, stdin, stdin_file, stdout_file):
        p = await self.sb.exec.aio("sh", "-c", cmd, text=False)
        data = stdin.encode() if isinstance(stdin, str) else stdin
        if stdin_file:
            with open(stdin_file, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    p.stdin.write(chunk)
                    await p.stdin.drain.aio()
        elif data:
            p.stdin.write(data)
            await p.stdin.drain.aio()
        p.stdin.write_eof()
        await p.stdin.drain.aio()
        out, err = bytearray(), bytearray()
        f = open(stdout_file, "ab") if stdout_file else None
        try:
            async def pump(stream, sink):
                async for chunk in stream:
                    if sink is None:
                        f.write(chunk)
                        f.flush()
                    else:
                        sink.extend(chunk)
            await asyncio.gather(pump(p.stdout, None if f else out), pump(p.stderr, err))
        finally:
            if f:
                f.close()
        rc = await p.wait.aio()
        return rc, out.decode(errors="replace"), err.decode(errors="replace")


class DaytonaTransport(Transport):
    """Commands in a Daytona sandbox through the SDK. Its exec returns when the command ends and has no stdin,
    so data goes through files (upload / download) and logs are polled, not followed."""
    streams = False

    def __init__(self, sb):
        self.sb = sb

    def __repr__(self):
        return f"daytona sandbox {self.sb.id}"

    async def run(self, cmd, stdin=None, stdin_file=None, stdout_file=None, timeout=120):
        import secrets as _s
        tag = _s.token_hex(6)
        fin, fout = f"/tmp/.gpucoord-in-{tag}", f"/tmp/.gpucoord-out-{tag}"
        try:
            if stdin_file is not None or stdin is not None:
                await self.sb.fs.upload_file(stdin_file if stdin_file else
                                             (stdin.encode() if isinstance(stdin, str) else stdin), fin)
                cmd = f"({cmd}) < {fin}"
            if stdout_file:
                cmd = f"({cmd}) > {fout}"
            r = await self.sb.process.exec(f"sh -c {shlex.quote(cmd + f'; rc=$?; rm -f {fin}; exit $rc')}",
                                           timeout=int(timeout))
            if stdout_file:
                data = await self.sb.fs.download_file(fout)
                with open(stdout_file, "ab") as f:
                    f.write(data or b"")
                await self.sb.process.exec(f"rm -f {fout}", timeout=30)
            return int(r.exit_code), r.result or "", ""
        except asyncio.TimeoutError:
            return -1, "", f"timeout after {timeout:.0f}s"
        except Exception as e:   # the SDK raises on transport errors: report like a failed command
            return 255, "", f"{type(e).__name__}: {e}"


# list prices, $/GPU-hour, for spend accounting where the platform does not say (override with usd_per_hour)
MODAL_PRICES = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "A10": 1.10, "L40S": 1.95, "A100": 2.10, "A100-40GB": 2.10,
                "A100-80GB": 2.50, "H100": 3.95, "H200": 4.54, "B200": 6.25}


class Modal:
    """Modal Sandboxes. token_file: the `modal token set --token-id ... --token-secret ...` line, or
    "TOKEN_ID TOKEN_SECRET"; the credentials stay in memory (no profile is written)."""

    def __init__(self, cfg):
        import re as _re
        self.cfg = cfg
        text = open(os.path.expanduser(cfg.get("token_file", "~/.gpucoord/modal"))).read()
        tid, ts = _re.search(r"--token-id\s+(\S+)", text), _re.search(r"--token-secret\s+(\S+)", text)
        parts = text.split()
        self.tid, self.ts = (tid.group(1), ts.group(1)) if tid and ts else (parts[0], parts[1])
        self._client = self._app = None
        self._lock = asyncio.Lock()

    async def _c(self):
        import modal
        async with self._lock:
            if self._client is None:
                self._client = await modal.Client.from_credentials.aio(self.tid, self.ts)
                self._app = await modal.App.lookup.aio(self.cfg.get("app", "gpucoord"), create_if_missing=True,
                                                       client=self._client)
        return modal, self._client, self._app

    def price(self, gpu_type, gpus):
        if self.cfg.get("usd_per_hour"):
            return float(self.cfg["usd_per_hour"])
        return MODAL_PRICES.get(str(gpu_type).split(":")[0].upper(), 0) * gpus

    async def create(self, name, gpus, image, pubkey, pull_auth=None):
        """Modal queues a sandbox while no GPU of the type is free, without saying so: wait `create_wait` per
        type in `gpu_type` (a list: fallbacks, like RunPod's), then try the next. An abandoned request leaves
        no sandbox behind (checked live)."""
        modal, client, app = await self._c()
        secret = modal.Secret.from_dict({"REGISTRY_USERNAME": pull_auth[0], "REGISTRY_PASSWORD": pull_auth[1]}) \
            if pull_auth else None
        img = modal.Image.from_registry(image, secret=secret, add_python=self.cfg.get("add_python"))
        t0 = time.monotonic()
        try:   # build (pull) first, so a large image's build time is not mistaken for waiting for a GPU
            img = await img.build.aio(app)
        except Exception as e:
            raise RunnerError(f"Modal could not build the image {image}: {str(e)[-300:]}") from None
        log.info("%s: image %s ready on Modal in %.0fs", self.cfg.get("_name", "modal"), image, time.monotonic() - t0)
        wait = parse_duration(self.cfg.get("create_wait", "2m"))
        kw = {k: v for k, v in (("cpu", self.cfg.get("cpu")), ("memory", self.cfg.get("memory_mb"))) if v}
        tried = []
        for t in _as_list(self.cfg["gpu_type"]):
            try:
                sb = await asyncio.wait_for(modal.Sandbox.create.aio(
                    "sleep", "infinity", app=app, image=img, gpu=str(t) + (f":{gpus}" if gpus > 1 else ""),
                    client=client, timeout=int(parse_duration(self.cfg.get("max_lifetime", "24h"))),
                    tags={"gpucoord": name}, **kw), wait)
            except asyncio.TimeoutError:
                tried.append(str(t))
                log.info("%s: no %s free on Modal within %.0fs", self.cfg.get("_name", "modal"), t, wait)
                continue
            return sb.object_id, self.price(t, gpus)
        raise RunnerError(f"Modal had no free {' / '.join(tried)} GPU within {wait:.0f}s each")

    async def status(self, mid):
        modal, client, _ = await self._c()
        try:
            sb = await modal.Sandbox.from_id.aio(mid, client=client)
            rc = await sb.poll.aio()
        except Exception as e:
            if "not found" in str(e).lower():
                return {"state": "gone", "transport": None, "detail": str(e)[:200]}
            raise RunnerError(f"Modal: {e}")
        if rc is not None:
            return {"state": "gone", "transport": None, "detail": f"sandbox exited ({rc})"}
        return {"state": "running", "transport": ModalTransport(sb), "detail": ""}

    async def terminate(self, mid):
        modal, client, _ = await self._c()
        sb = await modal.Sandbox.from_id.aio(mid, client=client)
        await sb.terminate.aio()

    async def list(self, prefix):
        modal, client, app = await self._c()
        out = []
        async for sb in modal.Sandbox.list.aio(app_id=app.app_id, client=client):
            if str((await sb.get_tags.aio()).get("gpucoord", "")).startswith(prefix):
                out.append(sb.object_id)
        return out


class Daytona:
    """Daytona sandboxes with GPUs (gpu_type: one of the SDK's GpuType values, e.g. RTX-4090, L40S, H100).
    Only sandboxes labelled by this backend are ever listed or touched."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.key = open(os.path.expanduser(cfg.get("api_key_file", "~/.gpucoord/daytona"))).read().strip()
        self._c = None

    async def client(self):
        import daytona
        if self._c is None:
            self._c = daytona.AsyncDaytona(daytona.DaytonaConfig(api_key=self.key))
        return daytona, self._c

    async def create(self, name, gpus, image, pubkey, pull_auth=None):
        d, c = await self.client()
        if pull_auth:
            raise RunnerError("Daytona pulls private images through registries configured in its dashboard; "
                              "pull credentials are not passed per sandbox")
        res = d.Resources(gpu=gpus, gpu_type=d.GpuType(str(_as_list(self.cfg["gpu_type"])[0])),
                          cpu=self.cfg.get("cpu"), memory=self.cfg.get("memory_gb"), disk=self.cfg.get("disk_gb"))
        # GPU sandboxes must be ephemeral (deleted when stopped); no auto-stop: the backend gives it back itself
        params = d.CreateSandboxFromImageParams(image=image, resources=res, labels={"gpucoord": name},
                                                os_user=self.cfg.get("os_user", "root"), auto_stop_interval=0,
                                                auto_delete_interval=0, ephemeral=True)
        sb = await c.create(params, timeout=parse_duration(self.cfg.get("boot_timeout", "15m")))
        return sb.id, float(self.cfg.get("usd_per_hour", 0)) * gpus

    async def status(self, mid):
        d, c = await self.client()
        try:
            sb = await c.get(mid)
        except Exception as e:
            if "not found" in str(e).lower() or "404" in str(e):
                return {"state": "gone", "transport": None, "detail": str(e)[:200]}
            raise RunnerError(f"Daytona: {e}")
        st = str(getattr(sb.state, "value", sb.state)).lower()
        if st == "started":
            return {"state": "running", "transport": DaytonaTransport(sb), "detail": ""}
        if st in ("destroyed", "destroying", "error", "build_failed", "stopped", "archived"):
            return {"state": "gone", "transport": None, "detail": st}
        return {"state": "booting", "transport": None, "detail": st}

    async def terminate(self, mid):
        d, c = await self.client()
        await c.delete(await c.get(mid))

    async def list(self, prefix):
        d, c = await self.client()
        out = []
        async for sb in c.list():
            st = str(getattr(sb.state, "value", sb.state)).lower()
            if st not in ("destroyed", "destroying") and \
                    str((getattr(sb, "labels", None) or {}).get("gpucoord", "")).startswith(prefix):
                out.append(sb.id)
        return out


PROVIDERS = {"runpod": RunPod, "vast": Vast, "docker": DockerMachines, "modal": Modal, "daytona": Daytona}


# Rented machines are reached over SSH, so the image needs sshd. Images often lack it, and task images may strip
# their package sources (so nothing can be installed at run time): add it in a thin layer before pushing, on this
# host, where a failure shows at once. Package sources are restored only for the install and removed again.
SSH_LAYER = r'''
FROM {base}
USER root
RUN set -e; if ! command -v sshd >/dev/null 2>&1 && ! [ -x /usr/sbin/sshd ]; then \
      command -v apt-get >/dev/null || {{ echo "gpucoord: no sshd and no apt-get in this image" >&2; exit 1; }}; \
      . /etc/os-release; added=""; \
      if ! ls /etc/apt/sources.list.d/* >/dev/null 2>&1 && ! [ -s /etc/apt/sources.list ]; then \
        mkdir -p /etc/apt/sources.list.d; added=/etc/apt/sources.list.d/gpucoord-tmp.list; \
        if [ "$ID" = ubuntu ]; then for s in "" -updates -security; do \
          echo "deb http://archive.ubuntu.com/ubuntu $VERSION_CODENAME$s main universe" >> $added; done; \
        else echo "deb http://deb.debian.org/debian $VERSION_CODENAME main" > $added; fi; fi; \
      apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        openssh-server >/dev/null && rm -rf /var/lib/apt/lists/*; [ -z "$added" ] || rm -f $added; \
    fi; mkdir -p /run/sshd
USER {user}
'''

LOST = "machine lost: "   # job errors that mean the machine failed, not the job (the coordinator may rerun it)
RETRY_DELAYS = (10, 30)    # seconds between attempts to create a machine after a transient API error
CAPACITY = ("no longer any instances", "no rentable offer", "none of the", "no free", "not available",
            "no instances", "out of capacity", "insufficient capacity", "doesn't have gpu credits")


def transient(e: BaseException) -> bool:
    """Is this provider error worth retrying at once (API hiccup), rather than a lack of capacity or a refusal?"""
    if isinstance(e, (asyncio.TimeoutError, OSError)):
        return True
    t = str(e).lower()
    if any(c in t for c in CAPACITY):
        return False
    return any(x in t for x in ("http 500", "http 502", "http 503", "http 504", "timeout", "timed out",
                                "connection", "temporarily", "try again"))


# tools agents commonly run in GPU jobs: probed on each machine (shown by `gpurun gpus`)
TOOLS = ("python3", "python", "pip", "nvcc", "ncu", "nsys", "nvidia-smi", "gcc", "g++", "make", "cmake", "ninja",
         "git", "uv", "torchrun")

_PUSHED: dict[str, asyncio.Lock] = {}   # image ref -> lock; shared by all backends (one push per image)
_DONE: set[str] = set()


class Registry:
    """Where sandbox images go so rented machines can run them (backend option `image: sandbox`).

    registry:
      repo: ghcr.io/me/gpucoord-sandbox      # images are pushed as <repo>:<image id prefix>
      push_username: me                       # optional: else this host's own docker login is used
      push_password_file: ~/.gpucoord/registry_push
      pull_username: me                       # what the provider uses to pull (a read-only token)
      pull_password_file: ~/.gpucoord/registry_pull
    """

    def __init__(self, cfg: dict, state_dir: str, name: str):
        self.repo = cfg["repo"].rstrip("/")
        self.host = self.repo.split("/")[0] if "." in self.repo.split("/")[0] or ":" in self.repo.split("/")[0] \
            else "docker.io"
        self.cfg = cfg
        self.docker_config = os.path.join(state_dir, f"docker-{name}")   # push login kept apart from the host's


    @staticmethod
    def _secret(path):
        """A credential file's first non-empty line."""
        if not path:
            return None
        return next((x.strip() for x in open(os.path.expanduser(path)) if x.strip()), None)

    def pull_auth(self) -> tuple[str, str] | None:
        pw = self._secret(self.cfg.get("pull_password_file"))
        return (self.cfg.get("pull_username", ""), pw) if pw else None

    async def push(self, image_id: str) -> str:
        """Push a local image; returns the reference a machine pulls."""
        ref = f"{self.repo}:{image_id.split(':')[-1][:16]}"
        async with _PUSHED.setdefault(ref, asyncio.Lock()):
            if ref in _DONE:
                return ref
            dc = []
            pw = self._secret(self.cfg.get("push_password_file"))
            if pw:
                os.makedirs(self.docker_config, mode=0o700, exist_ok=True)
                dc = ["--config", self.docker_config]
                p = await asyncio.create_subprocess_exec("docker", *dc, "login", self.host, "-u",
                                                         self.cfg.get("push_username", ""), "--password-stdin",
                                                         stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.PIPE)
                _, err = await p.communicate(pw.encode())
                if p.returncode != 0:
                    raise RunnerError(f"registry login to {self.host} failed: {err.decode(errors='replace').strip()}")
            rc, user, _ = await sh("docker", "image", "inspect", "-f", "{{.Config.User}}", image_id)
            base = f"gpucoord-sandbox-base:{image_id.split(':')[-1][:16]}"   # (FROM needs a name, not an id)
            rc, _, err = await sh("docker", "tag", image_id, base)
            if rc != 0:
                raise RunnerError(f"docker tag {image_id[:19]} failed: {err.strip()}")
            df = SSH_LAYER.format(base=base, user=user.strip() or "root")
            p = await asyncio.create_subprocess_exec("docker", "build", "-q", "-t", ref, "-", stdin=asyncio.subprocess.PIPE,
                                                     stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                out, err = await asyncio.wait_for(p.communicate(df.encode()), 1800)
            except asyncio.TimeoutError:
                p.kill()
                raise RunnerError("adding sshd to the sandbox image timed out") from None
            if p.returncode != 0:
                raise RunnerError("could not add sshd to the sandbox image (rented machines are reached over SSH): "
                                  + err.decode(errors="replace").strip()[-400:])
            t0 = time.monotonic()
            rc, out, err = await sh("docker", *dc, "push", "-q", ref, timeout=parse_duration(self.cfg.get("push_timeout", "1h")))
            if rc != 0:
                raise RunnerError(f"pushing the sandbox image to {self.repo} failed: {(err or out).strip()[-300:]}")
            log.info("pushed %s in %.0fs", ref, time.monotonic() - t0)
            await sh("docker", "rmi", ref, base)   # only names: the image is in the registry, its layers in the sandbox's
            _DONE.add(ref)
            return ref


def _as_list(v):
    return v if isinstance(v, (list, tuple)) else [v]


# ============================================================================ backend
@dataclass
class Machine:
    id: str
    slots: list[str]
    owner: str                    # "user/agent" it was created for (and may be reused by)
    image: str
    lease: int | None
    state: str = "booting"        # booting | ready | warm | failed
    created: float = 0.0
    ready_at: float | None = None
    idle_since: float | None = None
    cost_per_hr: float = 0.0
    error: str = ""
    synced: dict = field(default_factory=dict)   # cwd -> sha256 of the tree last copied there


@dataclass
class RJob:
    id: int
    machine: str
    lease: int
    cwd: str
    sandbox: str
    user: str
    pid: int = 0
    sync: list = field(default_factory=list)   # extra directories copied up and back, besides cwd


class PodBackend:
    """One configured remote backend (`backends.<name>` in the config)."""

    def __init__(self, name: str, cfg: dict, index_base: int, log_dir: str, state_dir: str, instance: str,
                 on_exit, stop_timeout: int = 30, provider=None, local=None):
        self.name, self.cfg = name, cfg
        self.log_dir, self.instance, self.on_exit = log_dir, instance, on_exit
        self.local = local   # the local DockerRunner: sandbox snapshots
        self.stop_timeout = stop_timeout
        self.slots = [f"{name}:{i}" for i in range(int(cfg.get("slots", 1)))]
        self.index_base = index_base
        self.image = cfg.get("image") or "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
        self.keep_warm = parse_duration(cfg.get("keep_warm", "10m"))
        self.boot_timeout = parse_duration(cfg.get("boot_timeout", "15m"))
        self.spend_limit = float(cfg.get("spend_limit_usd", 0) or 0)   # 0: no limit
        self.sync_max = int(float(cfg.get("sync_max_mb", 2048)) * 2**20)
        self.excludes = list(cfg.get("sync_exclude", [".git", "__pycache__", "*.pyc", ".venv", "node_modules"]))
        self.prefix = f"{instance}-{name}-"
        cfg = dict(cfg, _name=name, _key=self._ensure_key(state_dir))
        self.provider = provider or PROVIDERS[cfg.get("provider", name)](cfg)
        # image: sandbox -> machines run the image the agent's sandbox was created from (pushed to `registry`)
        self.sandbox_image = self.image == "sandbox"
        self.registry = Registry(cfg["registry"], state_dir, name) if cfg.get("registry") else None
        if self.sandbox_image and not self.registry and cfg.get("provider", name) != "docker":
            raise SystemExit(f"backend {name!r}: image: sandbox needs a `registry` the provider can pull from")
        self.state_path = os.path.join(state_dir, f"{instance}-{name}.json")
        self.machines: dict[str, Machine] = {}
        self.jobs: dict[int, RJob] = {}
        self.spent = 0.0                 # $ for machines already terminated
        self.gpu_static: dict[str, dict] = {}   # slot -> name / memory / compute capability, once seen
        self.util: dict[str, tuple[int, int]] = {}
        self._ready: dict[str, asyncio.Task] = {}  # machine id -> boot task
        self._transport: dict[str, Transport] = {}  # machine id -> how to reach it (asked again only on failure)
        self._terminating: set[asyncio.Task] = set()
        self._tasks: dict[int, asyncio.Task] = {}
        self._last_tick = 0.0
        self._reconciled = False
        # fault tolerance: a backend whose machines keep failing sits out for longer and longer (circuit breaker)
        self.fail_cooldown = parse_duration(cfg.get("fail_cooldown", "5m"))
        # a machine lost while running (preempted) says less about getting the next one than one that never started
        self.lost_cooldown = parse_duration(cfg.get("lost_cooldown", "1m"))
        self._last_kind = "start"
        self.max_fail_cooldown = parse_duration(cfg.get("max_fail_cooldown", "1h"))
        self._failed_at = 0.0   # last time a machine failed (to start, or while running)
        self.failures = 0       # consecutive failures (a machine coming up resets it)
        self.last_error = ""
        self.lost_after = parse_duration(cfg.get("lost_after", "3m"))       # unreachable this long: lost
        self.health_every = parse_duration(cfg.get("health_every", "60s"))  # provider status of each machine
        self.sweep_every = parse_duration(cfg.get("sweep_every", "10m"))    # orphan sweep (leaked machines)
        self.zombies: set[str] = set()    # machines a terminate has not been confirmed for: retried until it is
        self.on_lost = None               # coordinator callback (lease id, why) when a leased machine is lost
        self._last_health = 0.0
        self._next_sweep = 0.0
        self.snapshot_s: dict[int, float] = {}
        self.notes: dict[int, str] = {}
        self.boot_wait: dict[int, float] = {}   # job id -> seconds its start waited for the machine to come up
        self._phase: dict[int, tuple] = {}      # starting job -> (phase, machine id, since)
        self.tools: dict[str, list[str]] = {}   # image -> the TOOLS it has (probed on each machine's setup)
        self.ran: set[int] = set()              # job ids started on this backend
        self._abort: dict[int, tuple] = {}      # job waiting for its machine -> (event, [(move, reason)])
        self._load()

    # ------------------------------------------------------------------ state
    NO_SSH = ("modal", "daytona", "docker")   # providers reached through their SDK or docker exec

    def _ensure_key(self, state_dir) -> str:
        if self.cfg.get("provider", self.name) in self.NO_SSH and not self.cfg.get("ssh_key"):
            self.pubkey = ""
            return ""
        key = os.path.expanduser(self.cfg.get("ssh_key") or os.path.join(state_dir, "keys", f"{self.name}_ed25519"))
        if not os.path.exists(key):
            os.makedirs(os.path.dirname(key), mode=0o700, exist_ok=True)
            if shutil.which("ssh-keygen") is None:
                raise SystemExit(f"backend {self.name!r}: machines are reached over SSH, but ssh-keygen is not "
                                 f"installed here (install openssh-client, or set ssh_key to an ed25519 key file)")
            os.system(f"ssh-keygen -q -t ed25519 -N '' -C gpucoord-{self.name} -f {shlex.quote(key)}")
        self.pubkey = open(key + ".pub").read().strip()
        return key

    def _load(self):
        try:
            d = json.load(open(self.state_path))
        except (OSError, ValueError):
            return
        self.spent = d.get("spent", 0.0)
        self.zombies = set(d.get("zombies", []))
        self.failures, self._failed_at = int(d.get("failures", 0)), float(d.get("failed_at", 0.0))
        self.last_error = d.get("last_error", "")
        self.machines = {m["id"]: Machine(**m) for m in d.get("machines", [])}
        self.jobs = {int(j["id"]): RJob(**j) for j in d.get("jobs", [])}

    def _save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"spent": self.spent, "machines": [asdict(m) for m in self.machines.values()],
                       "jobs": [asdict(j) for j in self.jobs.values()], "zombies": sorted(self.zombies),
                       "failures": self.failures, "failed_at": self._failed_at, "last_error": self.last_error},
                      f, indent=1)
        os.replace(tmp, self.state_path)

    def spend(self, now=None) -> float:
        now = now or time.time()
        return self.spent + sum(m.cost_per_hr * (now - m.created) / 3600 for m in self.machines.values())

    # ------------------------------------------------------------------ inventory
    def gpus(self) -> list[GpuInfo]:
        leased = {s for m in self.machines.values() if m.lease for s in m.slots}
        out = []
        for i, s in enumerate(self.slots):
            st = self.gpu_static.get(s, {})
            util, mem = self.util.get(s, (0, 0))
            # until a machine has been seen, the config says what it will be (gpu_name, compute_cap, memory_gib)
            out.append(GpuInfo(s, self.index_base + i,
                               st.get("name") or self.cfg.get("gpu_name") or
                               (str(_as_list(self.cfg["gpu_type"])[0]) if self.cfg.get("gpu_type")
                                else f"({self.name}: model known once a machine starts)"),
                               mem if s in leased else 0,
                               st.get("mem_total") or int(float(self.cfg.get("memory_gib", 0)) * 1024),
                               util if s in leased else 0,
                               compute_cap=st.get("cc") or str(self.cfg.get("compute_cap", "")),
                               max_sm_clock_mhz=st.get("clk") or 0))
        return out

    # typical time from rent to reachable, seen live (for the agent's expectations)
    BOOT_TYPICAL = {"runpod": "30-90 s", "vast": "1-3 min", "modal": "a few seconds to 2 min", "daytona": "about 1 min",
                    "docker": "a few seconds"}

    def tools_of(self) -> list[str] | None:
        """Tools on this backend's machines: probed (most recent image), or None before any machine started."""
        if self.cfg.get("tools"):
            return sorted(self.cfg["tools"])
        return next(reversed(self.tools.values()), None) if self.tools else None

    def exit_note(self, job_id, argv, code) -> str | None:
        """Explain a 'command not found' (127) on a machine, whose image is not the sandbox's."""
        if code != 127 or not argv:
            return None
        img = "your sandbox's image" if self.sandbox_image else f"image {self.image}"
        have = self.tools_of()
        return (f"exit 127 (command not found) on the {self.name} machine, which runs {img}: "
                f"{os.path.basename(argv[0])} may not be there"
                + (f" (it has: {', '.join(have)})" if have else "")
                + ", or a file the command runs was not built yet. `--backend local` runs on this host.")

    def booting_since(self, job_id) -> float | None:
        """When a starting job began waiting for its machine to boot (monotonic), if it still is."""
        ph = self._phase.get(job_id)
        return ph[2] if ph and ph[0] == "machine" else None

    def abort_start(self, job_id, reason: str, move: bool = False) -> bool:
        """Stop waiting for the machine of a starting job: move=True raises MachineUnavailable (the coordinator
        puts the job back in the queue for other GPUs), else RunnerError (the job is cancelled)."""
        ab = self._abort.get(job_id)
        if not ab or self.booting_since(job_id) is None:
            return False
        ab[1].append((move, reason))
        ab[0].set()
        return True

    def ready_for(self, l: dict, uuid: str) -> bool:
        """Is a machine for this slot up right now, kept for this lease's agent (no boot to wait for)?"""
        owner = f"{l['user']}/{l['agent']}"
        return any(uuid in m.slots and m.lease is None and m.state == "warm" and m.owner == owner
                   for m in self.machines.values())

    def start_note(self, job_id) -> str | None:
        ph = self._phase.get(job_id)
        if not ph:
            return None
        phase, mid, since = ph
        if self.jobs.get(job_id) or not any(m.id == mid for m in self.machines.values()):
            self._phase.pop(job_id, None)
            return None
        m = next(m for m in self.machines.values() if m.id == mid)
        prov = self.cfg.get("provider", self.name)
        if phase == "machine":
            age = time.time() - m.created if m.created else time.monotonic() - since
            limit = self.boot_timeout / 60
            return (f"its {prov} machine is starting ({age:.0f} s so far; usually {self.BOOT_TYPICAL.get(prov, '1-3 min')}"
                    f"). Your lease's clock starts when it is up. If it is not up within {limit:.0f} min the job is "
                    f"put back in the queue for another machine.")
        return (f"copying your working directory to the {prov} machine ({time.monotonic() - since:.0f} s so far); "
                f"later jobs on the same machine copy only when the directory changed")

    def owns(self, uuid: str) -> bool:
        return uuid in self.slots

    def preference(self, l: dict, uuid: str) -> int:
        """0: a machine still warm for this agent holds the GPU; 2: one warm for another agent (taking it ends
        that machine); 1: no machine."""
        owner = f"{l['user']}/{l['agent']}"
        for m in self.machines.values():
            if uuid in m.slots and m.lease is None and m.state in ("warm", "booting"):
                return 0 if m.owner == owner else 2
        return 1

    def cooldown(self) -> float:
        """How long the backend sits out after its latest failure: fail_cooldown, doubling with each consecutive
        failure, up to max_fail_cooldown. After it, one new machine is tried (and a success resets the count)."""
        base = self.lost_cooldown if self._last_kind == "lost" else self.fail_cooldown
        return min(base * 2 ** max(self.failures - 1, 0), self.max_fail_cooldown) if self.failures else 0

    def record_failure(self, why: str, kind: str = "start"):
        self.failures += 1
        self._last_kind = kind
        self._failed_at, self.last_error = time.time(), why
        log.warning("%s: failure %d in a row (%s); no new machines for %.0f min", self.name, self.failures,
                    why[:200], self.cooldown() / 60)
        self._save()

    def record_success(self):
        if self.failures:
            log.info("%s: healthy again after %d failure(s)", self.name, self.failures)
        self.failures = 0

    def health(self) -> dict:
        until = self._failed_at + self.cooldown()
        over = bool(self.spend_limit and self.spend() >= self.spend_limit)
        return {"ok": not over and time.time() >= until, "failures": self.failures,
                "last_error": self.last_error or None, "spend_limit_reached": over,
                "unavailable_until": until if self.failures and time.time() < until else None,
                "unterminated_machines": sorted(self.zombies)}

    def allocatable(self) -> bool:
        """False while no new machine can be had: spend limit reached, or cooling down after failures."""
        if self.spend_limit and self.spend() >= self.spend_limit:
            return False
        return time.time() - self._failed_at >= self.cooldown()

    def set_on_lost(self, cb):
        self.on_lost = cb

    def _machine_lost(self, m: Machine, why: str):
        """A machine that was up is gone or unreachable (preempted, host failure): count it against the backend,
        give it back (it may still bill), and tell the coordinator so the lease gets other GPUs."""
        if self.machines.get(m.id) is not m:
            return
        lease = m.lease
        m.state, m.error = "failed", why
        self.record_failure(f"machine {m.id} lost: {why}", kind="lost")
        self._terminate(m, f"lost: {why}")
        if lease is not None and self.on_lost:
            try:
                self.on_lost(lease, f"its {self.name} machine was lost ({why})")
            except Exception:
                log.exception("on_lost callback failed")

    # ------------------------------------------------------------------ machines
    def lease_granted(self, l: dict):
        """Start getting a machine for this lease now, so it is (nearly) ready when the first job comes."""
        if l["gpu_uuids"] and all(self.owns(u) for u in l["gpu_uuids"]):
            self._machine_for(l)

    def _machine_for(self, l: dict) -> Machine:
        owner = f"{l['user']}/{l['agent']}"
        for m in self.machines.values():
            if m.lease == l["id"]:
                return m
        want = sorted(l["gpu_uuids"])
        for m in self.machines.values():
            if m.state == "warm" and sorted(m.slots) == want and m.owner == owner:
                m.lease, m.state, m.idle_since = l["id"], "ready", None
                log.info("%s: L%d reuses warm machine %s", self.name, l["id"], m.id)
                self._save()
                return m
        for m in list(self.machines.values()):   # another agent's warm machine on these slots: gone
            if m.lease is None and set(m.slots) & set(want):
                self._terminate(m, "its GPUs went to another agent")
        m = Machine(id=f"pending-L{l['id']}", slots=want, owner=owner, image=self.image, lease=l["id"],
                    created=time.time())
        self.machines[m.id] = m
        t = self._ready[m.id] = asyncio.get_running_loop().create_task(self._boot(m, l))
        t.add_done_callback(lambda t: t.cancelled() or t.exception())   # failures surface at the job's start
        return m

    async def _boot(self, m: Machine, l: dict):
        try:
            if self.spend_limit and self.spend() >= self.spend_limit:
                raise RunnerError(f"{self.name}: spend limit ${self.spend_limit:.2f} reached "
                                  f"(spent ~${self.spend():.2f}); no new machines")
            name = f"{self.prefix}L{l['id']}"
            pull_auth = None
            if self.sandbox_image:   # the sandbox's own image: push it where the provider can pull it
                sb = await self.local.inspect(l.get("sandbox") or "") if l.get("sandbox") else None
                if sb is None:
                    raise MachineUnavailable("image: sandbox, but the lease's sandbox container is gone")
                m.image = await self.registry.push(sb.image) if self.registry else sb.image
                pull_auth = self.registry.pull_auth() if self.registry else None
            if self._terminating:   # machines being given up first (their GPUs may be the ones we get)
                await asyncio.gather(*self._terminating, return_exceptions=True)
            for attempt in range(3):   # a transient API error (5xx, timeout) is retried; no capacity is not
                try:
                    mid, cost = await asyncio.wait_for(
                        self.provider.create(name, len(m.slots), m.image, self.pubkey, pull_auth), self.boot_timeout)
                    break
                except (RunnerError, OSError, asyncio.TimeoutError) as e:
                    if attempt == 2 or not transient(e):
                        raise
                    log.info("%s: creating a machine failed (%s); retrying", self.name, str(e)[:200])
                    await asyncio.sleep(RETRY_DELAYS[attempt])
            if self.machines.get(m.id) is not m:   # dropped while it was being created
                log.info("%s: machine %s no longer needed; terminating", self.name, mid)
                await self._terminate_retry(mid)
                raise RunnerError("the lease ended before its machine started")
            self.machines.pop(m.id, None)
            self._ready[mid] = self._ready.pop(m.id, None)
            m.id, m.cost_per_hr, m.created = mid, cost, time.time()
            self.machines[mid] = m
            self._save()
            log.info("%s: L%d: created machine %s ($%.2f/h)", self.name, l["id"], mid, cost)
            t = await self._wait_running(m)
            await self._setup(m, t)
            m.state, m.ready_at = "ready" if m.lease else "warm", time.time()
            self.record_success()
            self._save()
            log.info("%s: machine %s ready after %.0fs", self.name, m.id, m.ready_at - m.created)
            return t
        except Exception as e:
            m.state, m.error = "failed", str(e) or type(e).__name__
            if not isinstance(e, asyncio.CancelledError) and "lease ended before" not in m.error:
                self.record_failure(m.error)
            log.warning("%s: machine for L%d failed: %s", self.name, l["id"], m.error)
            if not m.id.startswith("pending-") and m.id in self.machines:
                self._terminate(m, "failed to start")
            self._save()
            raise MachineUnavailable(m.error) from None

    async def _wait_running(self, m: Machine) -> Transport:
        deadline = time.monotonic() + self.boot_timeout
        detail = ""
        while time.monotonic() < deadline:
            try:
                s = await self.provider.status(m.id)
            except RunnerError as e:   # a provider API hiccup (rate limit, 5xx) is not the machine failing
                detail = str(e)[-200:]
                await asyncio.sleep(30)
                continue
            if s["state"] == "gone":
                raise RunnerError(f"{self.name} machine {m.id} disappeared while starting ({s['detail']})")
            if s["state"] == "running":
                rc, _, err = await s["transport"].run("true", timeout=30)
                if rc == 0:
                    return s["transport"]
                detail = err.strip()[-200:]
            else:
                detail = s["detail"]
            await asyncio.sleep(15)   # providers rate-limit their APIs (RunPod: per minute and per hour)
        raise RunnerError(f"{self.name} machine {m.id} not reachable after {self.boot_timeout / 60:.0f} min "
                          f"({detail})")

    async def _setup(self, m: Machine, t: Transport):
        rc, out, err = await t.run(f"mkdir -p {WORK} && chmod 700 {WORK} && (nvidia-smi --query-gpu=name,"
                                   f"memory.total,compute_cap,clocks.max.sm --format=csv,noheader,nounits 2>/dev/null"
                                   f" || true)")
        if rc != 0:
            raise RunnerError(f"setting up {m.id} failed: {err.strip()}")
        for s, line in zip(m.slots, [x for x in out.splitlines() if x.strip()]):
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 3:
                clk = p[3] if len(p) > 3 and p[3].isdigit() else "0"
                self.gpu_static[s] = {"name": p[0], "mem_total": int(float(p[1])), "cc": p[2], "clk": int(clk)}
        # which common tools the machine's image has (agents see this in `gpurun gpus` before they submit)
        probe = " ".join(TOOLS)
        rc, out, _ = await t.run(IMAGE_ENV + f"for x in {probe}; do command -v $x >/dev/null 2>&1 && echo $x; done; "
                                 "true", timeout=60)
        if rc == 0:
            self.tools[m.image] = sorted(set(out.split()))
        if self.cfg.get("setup"):   # once per machine, e.g. tools the image lacks
            t0 = time.monotonic()
            rc, out, err = await t.run(self.cfg["setup"], timeout=parse_duration(self.cfg.get("setup_timeout", "15m")))
            if rc != 0:
                raise RunnerError(f"the machine setup command failed (rc {rc}): {(err or out).strip()[-400:]}")
            log.info("%s: setup of %s took %.0fs", self.name, m.id, time.monotonic() - t0)

    async def transport(self, m: Machine) -> Transport:
        task = self._ready.get(m.id)
        if task is not None and not task.done():
            return await asyncio.shield(task)
        if m.state == "failed":
            raise MachineUnavailable(m.error)
        if m.id in self._transport:   # providers rate-limit their APIs: don't ask for every command
            return self._transport[m.id]
        s = await self.provider.status(m.id)
        if s["state"] != "running":
            raise MachineUnavailable(f"{self.name} machine {m.id} is {s['state']} ({s['detail']})")
        self._transport[m.id] = s["transport"]
        return s["transport"]

    def lease_ended(self, l: dict):
        for m in list(self.machines.values()):
            if m.lease == l["id"]:
                m.lease, m.idle_since = None, time.time()
                if m.state == "failed" or self.keep_warm <= 0:
                    self._terminate(m, "lease ended")
                elif m.state == "ready":
                    m.state = "warm"
                self._save()

    def _terminate(self, m: Machine, why: str):
        self.machines.pop(m.id, None)
        self._transport.pop(m.id, None)
        self.spent += m.cost_per_hr * (time.time() - m.created) / 3600
        task = self._ready.pop(m.id, None)
        if task and not task.done() and not m.id.startswith("pending-"):   # (pending: _boot cleans up)
            task.cancel()
        self._save()
        if not m.id.startswith("pending-"):
            log.info("%s: terminating machine %s (%s)", self.name, m.id, why)
            t = asyncio.get_running_loop().create_task(self._terminate_retry(m.id))
            self._terminating.add(t)
            t.add_done_callback(self._terminating.discard)

    async def _terminate_retry(self, mid: str, tries: int = 5) -> bool:
        for k in range(tries):
            try:
                await self.provider.terminate(mid)
                if mid in self.zombies:
                    self.zombies.discard(mid)
                    self._save()
                    log.info("%s: machine %s finally terminated", self.name, mid)
                return True
            except Exception as e:
                if "404" in str(e) or "not found" in str(e).lower():   # already gone
                    self.zombies.discard(mid)
                    return True
                log.warning("%s: terminate %s failed (%s); retrying", self.name, mid, e)
                if k + 1 < tries:
                    await asyncio.sleep(10 * (k + 1))
        if mid not in self.zombies:   # keep trying from tick() (and after a restart): it may still be billing
            self.zombies.add(mid)
            self._save()
            log.error("%s: could not terminate machine %s yet; it may still be billing: retrying every minute",
                      self.name, mid)
        return False

    async def shutdown(self):
        """The coordinator is stopping: give back every machine not running a job (a warm machine is only a cache;
        one running a job is kept, so a restarted coordinator can re-attach to the job)."""
        busy = {j.machine for j in self.jobs.values()}
        for m in list(self.machines.values()):
            if m.id not in busy:
                self._terminate(m, "coordinator stopping")
        if self._terminating:
            await asyncio.gather(*self._terminating, return_exceptions=True)

    async def tick(self):
        now = time.time()
        if now - self._last_tick < 10:
            return
        self._last_tick = now
        if self._reconciled and now >= self._next_sweep:
            self._reconciled = False   # periodically: a machine can leak (a create that timed out but happened)
        if not self._reconciled:
            self._next_sweep = now + self.sweep_every
            try:
                if any(mid.startswith("pending-") for mid in self.machines):
                    raise _Later()   # one being created now would look like an orphan: sweep later
                listed = await self.provider.list(self.prefix)
                if any(mid.startswith("pending-") for mid in self.machines):
                    raise _Later()
                self._reconciled = True
                for mid in listed:
                    if mid not in self.machines:
                        log.info("%s: terminating orphaned machine %s", self.name, mid)
                        await self._terminate_retry(mid)
            except _Later:
                pass
            except Exception as e:
                self._reconciled = True
                log.warning("%s: listing machines failed: %s", self.name, e)
        for m in list(self.machines.values()):
            if m.lease is None and m.state in ("warm", "failed", "ready") and \
                    now - (m.idle_since or now) >= self.keep_warm:
                self._terminate(m, f"idle for {self.keep_warm / 60:.0f} min")
        for mid in list(self.zombies):
            await self._terminate_retry(mid, tries=1)
        if now - self._last_health >= self.health_every:
            self._last_health = now
            for m in list(self.machines.values()):   # a machine can vanish (preempted, host failure)
                if m.state not in ("ready", "warm") or m.id.startswith("pending-"):
                    continue
                try:
                    s = await self.provider.status(m.id)
                except Exception:
                    continue                          # the provider's API, not the machine: ask again later
                if s["state"] == "gone":
                    self._machine_lost(m, s.get("detail") or "the provider no longer has it")
        for m in list(self.machines.values()):
            if m.lease and m.state == "ready":
                try:
                    await self._poll_util(m)
                except Exception:
                    pass

    async def _poll_util(self, m: Machine):
        t = await self.transport(m)
        rc, out, _ = await t.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits",
                                 timeout=20)
        if rc == 0:
            for s, line in zip(m.slots, out.splitlines()):
                u, mem = (int(float(x)) for x in line.split(","))
                self.util[s] = (u, mem)

    # ------------------------------------------------------------------ jobs
    def job_name(self, job_id: int) -> str:
        return f"{self.name}/j{job_id}"

    def log_path(self, job_id: int) -> str:
        return os.path.join(self.log_dir, f"j{job_id}.log")

    def following(self, job_id: int) -> bool:
        return job_id in self._tasks

    def snap_path(self, job_id: int) -> str:
        return os.path.join(self.log_dir, f"j{job_id}.snap.tar")

    async def tar_cwd(self, sb: Sandbox, cwd: str, path: str):
        """The sandbox's cwd, as it is now, into a tar file. (Not from a `docker commit` snapshot: that leaves
        out the sandbox's volumes, and an agent's work is often on one.)"""
        ex = []
        for e in self.excludes:
            ex += ["--exclude", e]
        with open(path, "wb") as f:
            p = await asyncio.create_subprocess_exec("docker", "exec", "-u", "0", sb.id, "tar", "-C", cwd, *ex,
                                                     "-cf", "-", ".", stdout=f, stderr=asyncio.subprocess.PIPE)
            _, err = await p.communicate()
        if p.returncode not in (0, 1):   # 1: a file changed while it was read
            raise RunnerError(f"could not read {cwd} from the sandbox: {err.decode(errors='replace').strip()[-300:]}")

    async def _pack(self, job_id: int, sb: Sandbox, cwd: str, snapshot: bool, pretaken: bool) -> tuple[str, str]:
        """The job's working directory as a tar file: as it was at submit time (--snapshot, taken then by
        presnapshot), else as it is now."""
        path = os.path.join(self.log_dir, f"j{job_id}.up.tar")
        snap = self.snap_path(job_id)
        if snapshot and self.local is not None:   # the local snapshot image taken at submit time is not used here
            await self.local._drop_snapshot(job_id)
        if snapshot and os.path.exists(snap):
            os.replace(snap, path)
        else:
            await self.tar_cwd(sb, cwd, path)
        size = os.path.getsize(path)
        if size > self.sync_max:
            os.unlink(path)
            raise RunnerError(f"{cwd} is {size / 2**20:.0f} MiB; jobs on {self.name} GPUs copy their working "
                              f"directory to the machine, up to {self.sync_max / 2**20:.0f} MiB. Run the job from "
                              f"a smaller directory (cwd), or keep large files (models, datasets) out of it")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return path, h.hexdigest()

    async def start(self, job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user, snapshot=False,
                    pretaken=False, sync=()) -> str:
        m = next((x for x in self.machines.values() if x.lease == lease_id), None)
        if m is None:
            raise RunnerError(f"no {self.name} machine for L{lease_id}")
        tb = time.monotonic()
        self._phase[job_id] = ("machine", m.id, tb)
        ev = self._abort.setdefault(job_id, (asyncio.Event(), []))
        try:
            tt = asyncio.ensure_future(self.transport(m))   # immediate unless the machine is still starting
            et = asyncio.ensure_future(ev[0].wait())
            await asyncio.wait({tt, et}, return_when=asyncio.FIRST_COMPLETED)
            et.cancel()
            if not tt.done():   # aborted while the machine boots (the boot itself goes on: the machine stays
                tt.cancel()     # warm for this agent, or is given back)
                move, reason = ev[1][0]
                raise (MachineUnavailable if move else RunnerError)(reason)
            t = tt.result()
        except BaseException:
            self._phase.pop(job_id, None)
            raise
        finally:
            self._abort.pop(job_id, None)
        self.boot_wait[job_id] = time.monotonic() - tb
        t0 = time.monotonic()
        self._phase[job_id] = ("copy", m.id, t0)
        tar, digest = await self._pack(job_id, sb, cwd, snapshot, pretaken)
        try:
            if m.synced.get(cwd) != digest:
                rc, _, err = await t.run(f"mkdir -p {shlex.quote(cwd)} && tar --no-same-owner -C {shlex.quote(cwd)} -xf -",
                                         stdin_file=tar, timeout=1800)
                if rc in (255, -1):   # the connection, not tar: the machine may be gone (lets the job be requeued)
                    self._machine_lost(m, f"unreachable while copying the working directory ({err.strip()[-120:]})")
                    raise MachineUnavailable(f"{self.name} machine {m.id} became unreachable while copying {cwd}")
                if rc != 0:
                    raise RunnerError(f"copying {cwd} to the machine failed: {err.strip()[-300:]}")
                m.synced[cwd] = digest
        finally:
            os.unlink(tar)
        extra = [x for x in sync if x != cwd and not x.startswith(cwd.rstrip("/") + "/")]
        for d in extra:   # e.g. a grader's /tests (up) and /logs/verifier (back): copied as they are now
            await self._upload_dir(job_id, sb, t, d)
        self.snapshot_s[job_id] = time.monotonic() - t0
        envs = "".join(f"export {k}={shlex.quote(v)}\n"
                       for k, v in remote_env(env, self.cfg.get("pass_env") or ()).items())
        j = f"{WORK}/j{job_id}"
        # umask 022 as for a job on this host (the launcher's 077 protects the env file only): files the job writes
        # are copied back with their modes, and e.g. a Harbor grader's reward must be readable by Harbor
        script = (IMAGE_ENV + f"umask 022\ncd {shlex.quote(cwd)} || exit 97\n. {j}.env\nrm -f {j}.env\n"
                  f"export CUDA_DEVICE_ORDER=PCI_BUS_ID\n"
                  f"exec {' '.join(shlex.quote(a) for a in argv)}\n")
        launch = (f"umask 077; mkdir -p {WORK}; cat > {j}.env; printf %s {shlex.quote(script)} > {j}.sh; touch {j}.start; "
                  f"rm -f {j}.rc; nohup sh -c 'setsid sh {j}.sh > {j}.log 2>&1 < /dev/null & echo $! > {j}.pid; "
                  f"wait $!; echo $? > {j}.rc' > /dev/null 2>&1 < /dev/null & "
                  f"for i in 1 2 3 4 5 6 7 8 9 10; do [ -s {j}.pid ] && break; sleep 0.2; done; cat {j}.pid")
        rc, out, err = await t.run(launch, stdin=envs)
        if rc in (255, -1):
            self._machine_lost(m, f"unreachable while starting a job ({err.strip()[-120:]})")
            raise MachineUnavailable(f"{self.name} machine {m.id} became unreachable while starting the job")
        if rc != 0 or not out.strip().isdigit():
            raise RunnerError(f"starting the job on {m.id} failed: {(err or out).strip()[-300:]}")
        self._phase.pop(job_id, None)
        self.jobs[job_id] = RJob(job_id, m.id, lease_id, cwd, sb.id, user or "", int(out.strip()), extra)
        self.ran.add(job_id)
        self._save()
        open(self.log_path(job_id), "wb").close()
        self.notes[job_id] = (f"runs on a rented {self.name} machine: {cwd} was copied there, and the files the "
                              f"job creates or changes in it are copied back when it exits; other paths and your "
                              f"localhost are not shared")
        self._tasks[job_id] = asyncio.get_running_loop().create_task(self._wait(job_id))
        return self.job_name(job_id)

    async def _wait(self, job_id: int):
        code, error = None, None
        rj = self.jobs.get(job_id)
        try:
            m = self.machines.get(rj.machine)
            j = f"{WORK}/j{job_id}"
            lp = self.log_path(job_id)
            last_ok = time.monotonic()
            while True:
                if m is None or rj.machine not in self.machines:
                    error = LOST + (m.error if m is not None and m.error else
                                    f"the {self.name} machine running the job is gone")
                    break
                if time.monotonic() - last_ok > self.lost_after:
                    error = LOST + f"the {self.name} machine {m.id} was unreachable for {self.lost_after / 60:.0f} min"
                    self._machine_lost(m, f"unreachable for {self.lost_after / 60:.0f} min")
                    break
                try:
                    t = await self.transport(m)
                except RunnerError as e:
                    if isinstance(e, MachineUnavailable) or "gone" in str(e):
                        error = LOST + str(e)
                        self._machine_lost(m, str(e))
                        break
                    await asyncio.sleep(5)            # the provider's API failed, not necessarily the machine
                    continue
                off = os.path.getsize(lp) if os.path.exists(lp) else 0
                if t.streams:
                    await t.run(f"tail -c +{off + 1} -F {j}.log 2>/dev/null & T=$!; "
                                f"while [ ! -f {j}.rc ]; do sleep 1; done; sleep 1; kill $T",
                                stdout_file=lp, timeout=7 * 86400)
                else:   # no streaming: fetch what is new every few seconds until the job has ended
                    done = False
                    while not done:
                        rc0, o0, _ = await t.run(f"[ -f {j}.rc ] && echo done", timeout=60)
                        done = rc0 == 0 and "done" in o0
                        off = os.path.getsize(lp) if os.path.exists(lp) else 0
                        await t.run(f"tail -c +{off + 1} {j}.log 2>/dev/null", stdout_file=lp, timeout=300)
                        if rc0 == 255:
                            break
                        if not done:
                            await asyncio.sleep(3)
                rc, out, _ = await t.run(f"cat {j}.rc 2>/dev/null", timeout=30)
                if rc not in (255, -1):
                    last_ok = time.monotonic()        # the machine answered
                if rc == 0 and out.strip().lstrip("-").isdigit():
                    code = int(out.strip())
                    break
                self._transport.pop(m.id, None)   # connection dropped: look the machine up again,
                await asyncio.sleep(3)            # and follow from where we were
            if code is not None:
                await self._copy_back(job_id, m, t)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # pragma: no cover - defensive
            log.exception("%s job %s watcher failed", self.name, job_id)
            error = str(e)
            m = self.machines.get(rj.machine) if rj else None
            try:   # was it the machine? then the job is not at fault and may be rerun
                gone = m is None or (await self.provider.status(m.id))["state"] != "running"
            except Exception:
                gone = False
            if gone:
                error = LOST + error
                if m is not None:
                    self._machine_lost(m, str(e)[:200])
        finally:
            self._tasks.pop(job_id, None)
            self.jobs.pop(job_id, None)
            self._save()
            self.on_exit(job_id, code, error)

    async def _upload_dir(self, job_id: int, sb: Sandbox, t: Transport, d: str):
        q = shlex.quote(d)
        rc, _, _ = await sh("docker", "exec", sb.id, "test", "-d", d, timeout=20)
        if rc != 0:   # not in the sandbox (yet): an empty directory on the machine, for the job to write into
            await t.run(f"mkdir -p {q}", timeout=60)
            return
        tmp = os.path.join(self.log_dir, f"j{job_id}.up-extra.tar")
        try:
            await self.tar_cwd(sb, d, tmp)
            if os.path.getsize(tmp) > self.sync_max:
                raise RunnerError(f"{d} is over the {self.sync_max >> 20} MiB a job may copy to {self.name}")
            rc, _, err = await t.run(f"mkdir -p {q} && tar --no-same-owner -C {q} -xf -", stdin_file=tmp, timeout=1800)
            if rc != 0:
                raise RunnerError(f"copying {d} to the machine failed: {err.strip()[-300:]}")
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    async def _copy_back(self, job_id: int, m: Machine, t: Transport):
        rj = self.jobs[job_id]
        for d in [rj.cwd] + list(rj.sync or []):
            await self._copy_back_dir(job_id, m, t, rj, d)

    async def _copy_back_dir(self, job_id: int, m: Machine, t: Transport, rj, d: str):
        j = f"{WORK}/j{job_id}"
        path = os.path.join(self.log_dir, f"j{job_id}.down.tar")
        ex = " ".join(f"! -path {shlex.quote('*/' + e + '/*')} ! -name {shlex.quote(e)}" for e in self.excludes)
        rc, _, err = await t.run(f"cd {shlex.quote(d)} && find . -type f -newer {j}.start {ex} -print0 | "
                                 f"tar --null -T - -cf -", stdout_file=path, timeout=1800)
        try:
            size = os.path.getsize(path)
            if rc != 0 or size > self.sync_max:
                with open(self.log_path(job_id), "a") as f:
                    f.write(f"\n[gpucoord] files the job wrote were NOT copied back to the sandbox: "
                            f"{'%d MiB, over the limit' % (size >> 20) if rc == 0 else err.strip()[-200:]}\n")
                return
            cmd = ["docker", "exec", "-i"] + (["-u", rj.user] if rj.user else []) + \
                  [rj.sandbox, "sh", "-c", 'mkdir -p "$1" && tar --no-same-owner -C "$1" -xf -', "sh", d]
            with open(path, "rb") as f:
                p = await asyncio.create_subprocess_exec(*cmd, stdin=f, stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.PIPE)
                _, e = await p.communicate()
            if p.returncode != 0:
                log.warning("J%d: copying files back failed: %s", job_id, e.decode(errors="replace")[-300:])
            m.synced.pop(d, None)   # the machine's copy now differs from what we sent
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    async def _kill(self, name: str, sig: str) -> bool:
        jid = int(name.rsplit("/j", 1)[1])
        rj = self.jobs.get(jid)
        m = self.machines.get(rj.machine) if rj else None
        if not rj or not m or not rj.pid:
            return False
        try:
            t = await self.transport(m)
        except RunnerError:
            return False
        await t.run(f"kill -{sig} -{rj.pid} 2>/dev/null || kill -{sig} {rj.pid} 2>/dev/null", timeout=30)
        return True

    async def signal(self, name: str, sig: str):
        await self._kill(name, sig.removeprefix("SIG"))

    async def stop(self, name: str):
        jid = int(name.rsplit("/j", 1)[1])
        if not await self._kill(name, "TERM"):
            return
        for _ in range(self.stop_timeout):
            if jid not in self.jobs:
                return
            await asyncio.sleep(1)
        await self._kill(name, "KILL")

    async def list_job_containers(self) -> dict[int, tuple[str, bool]]:
        return {jid: (self.job_name(jid), rj.machine in self.machines) for jid, rj in self.jobs.items()}

    async def reattach(self, job_id: int, name: str):
        if job_id in self.jobs:
            self._tasks[job_id] = asyncio.get_running_loop().create_task(self._wait(job_id))

    async def remove(self, name: str):
        jid = int(name.rsplit("/j", 1)[1])
        if jid in self.jobs and jid not in self._tasks:
            await self._kill(name, "KILL")
            self.jobs.pop(jid, None)
            self._save()
