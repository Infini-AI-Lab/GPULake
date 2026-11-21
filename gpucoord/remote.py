"""Remote GPU machines (RunPod, Vast.ai; Modal and Daytona sandboxes; GPU servers you own, reached over SSH; or a
local Docker container standing in for one) behind the runner interface the coordinator uses for local GPUs.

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
The transport runs shell commands there: SSH (RunPod, Vast.ai), docker exec (docker), docker exec over SSH (ssh:
an owned server), or the platform's SDK (Modal, Daytona). A transport that cannot follow a growing file (Daytona)
has the job's log polled instead.

An owned server (provider `ssh`) differs from a rented machine: its GPUs are fixed (slot i is the server's GPU
`gpus[i]`), a "machine" is a container there with exactly the leased GPUs, nothing is billed, and the server may
be shared with other people. So the backend watches all of its GPUs (observe(): every GPU's memory, utilization and
processes, each process attributed to its container), and the coordinator treats a GPU used by anyone else as busy,
exactly as for a local GPU.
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
    def __init__(self, container: str, user: str = ""):
        self.container, self.user = container, user

    def argv(self, cmd):
        return ["docker", "exec", "-i", *(["-u", self.user] if self.user else []), self.container, "sh", "-c", cmd]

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

    def root_transport(self, mid):
        return DockerExec(mid, user="0")

    async def snapshot(self, mid, tag, ttl=None):
        ref = f"gpucoord-env:{tag}"
        rc, _, err = await sh("docker", "commit", "--pause=false", mid, ref, timeout=1800)
        if rc != 0:
            raise RunnerError(f"docker commit failed: {err.strip()[-200:]}")
        return ref

    async def drop_snapshot(self, ref):
        await sh("docker", "rmi", ref)

    async def terminate(self, mid):
        await sh("docker", "rm", "-f", mid)

    async def list(self, prefix):
        rc, out, _ = await sh("docker", "ps", "-a", "--filter", f"name={prefix}", "--format", "{{.Names}}")
        return [n for n in out.split() if n.startswith(prefix)]


# ---------------------------------------------------------------------------- owned servers (SSH)
class SshHostConn:
    """How to reach an owned server: the user's own SSH setup (~/.ssh/config, agent, known_hosts), plus one shared
    connection per server (ControlMaster) so the frequent small commands (log follow, polls) skip the handshake."""

    def __init__(self, cfg: dict, state_dir: str):
        self.host = cfg.get("host") or cfg["_name"]
        self.user = cfg.get("user") or ""
        self.port = cfg.get("port")
        self.key = os.path.expanduser(cfg["ssh_key"]) if cfg.get("ssh_key") else ""
        cm = os.path.join(state_dir or os.path.expanduser("~/.gpucoord"), "ssh")
        os.makedirs(cm, mode=0o700, exist_ok=True)
        self.opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                     "-o", "ServerAliveCountMax=4", "-o", "StrictHostKeyChecking=accept-new", "-o", "LogLevel=ERROR",
                     "-o", "ControlMaster=auto", "-o", f"ControlPath={cm}/%C", "-o", "ControlPersist=10m"]
        if self.key:
            self.opts += ["-i", self.key, "-o", "IdentitiesOnly=yes"]
        if self.port:
            self.opts += ["-p", str(self.port)]

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host

    def argv(self, cmd: str) -> list[str]:
        return ["ssh", *self.opts, self.target, cmd]

    async def run(self, cmd: str, timeout: float = 120, stdin_file: str | None = None) -> tuple[int, str, str]:
        return await _HostTransport(self).run(cmd, stdin_file=stdin_file, timeout=timeout)

    def __repr__(self):
        return f"ssh {self.target}"


class _HostTransport(Transport):
    """Commands on the server itself (docker, nvidia-smi), not in a machine container."""
    def __init__(self, conn: SshHostConn):
        self.conn = conn

    def argv(self, cmd):
        return self.conn.argv(cmd)


class SshDockerExec(Transport):
    """Commands in a machine container on an owned server: ssh <server> docker exec -i <container> sh -c <cmd>."""
    def __init__(self, conn: SshHostConn, container: str, user: str = ""):
        self.conn, self.container, self.user = conn, container, user

    def argv(self, cmd):
        u = f"-u {shlex.quote(self.user)} " if self.user else ""
        return self.conn.argv(f"docker exec -i {u}{shlex.quote(self.container)} sh -c {shlex.quote(cmd)}")

    def __repr__(self):
        return f"{self.conn!r}: docker exec {self.container}"


# One round trip: every GPU, every GPU process with the container it runs in (from its cgroup; "-": a host
# process; "?": exited), and this coordinator's machine containers (full id, name).
OBSERVE = r"""nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,compute_cap,clocks.max.sm \
  --format=csv,noheader,nounits || exit 3
echo '#apps'
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
while IFS=, read -r u pid mem; do pid=$(echo $pid); c=$(grep -oE '(docker-|/docker/)[0-9a-f]{64}' /proc/$pid/cgroup 2>/dev/null |
  grep -oE '[0-9a-f]{64}' | head -1); [ -r /proc/$pid ] || c='?'; echo "$u,$pid,$mem,${c:--}"; done
echo '#ours'
docker ps --no-trunc --filter label=gpucoord.machine=1 --filter name=%s --format '{{.ID}} {{.Names}}'
"""


class SshHost:
    """A GPU server you own (or may use), reached over SSH, running Docker with the NVIDIA runtime.
    Settings: host (default: the backend name), user, port, ssh_key (default: your SSH config / agent),
    gpus (server GPU indices this backend may use; default all), image (default: `sandbox`, the image of the
    agent's own sandbox, as for a local GPU), docker_args (extra `docker run`
    arguments, e.g. ["--network", "host", "--cpus", "32"]), shm_size, usd_per_hour (default 0)."""
    slot_aware = True   # create() is told which slots (so which of the server's GPUs) the lease has
    owned = True

    def __init__(self, cfg, state_dir: str = ""):
        self.cfg = cfg
        self.conn = SshHostConn(cfg, state_dir)
        self.prefix = ""
        g = cfg.get("gpus", "all")
        if g == "all" or g is None:
            rc, out, err = _sync_run(self.conn.argv("nvidia-smi --query-gpu=index --format=csv,noheader"), 60)
            if rc != 0:
                raise SystemExit(f"backend {cfg['_name']!r}: could not list the GPUs of {self.conn.target} over SSH "
                                 f"({(err or out).strip()[-200:]}); check `ssh {self.conn.target} nvidia-smi`, "
                                 f"or set `gpus:` to the GPU indices to use")
            g = [int(x) for x in out.split() if x.strip().isdigit()]
        self.gpus = [int(x) for x in _as_list(g)]
        if not self.gpus:
            raise SystemExit(f"backend {cfg['_name']!r}: no GPUs on {self.conn.target}")

    def physical(self, slots: list[str]) -> list[int]:
        return [self.gpus[int(s.rsplit(":", 1)[1])] for s in slots]

    async def _host(self, cmd, timeout=120, stdin_file=None):
        return await self.conn.run(cmd, timeout=timeout, stdin_file=stdin_file)

    CACHE_REPO = "gpucoord-cache"   # sandbox images copied here (by id) are tagged gpucoord-cache:<id>, newest kept

    async def _ensure_image(self, image: str, pull_auth):
        await self._get_image(image, pull_auth)
        if image.startswith("sha256:"):   # a sandbox's image: mark it as ours and in use now, drop old ones
            await self._host(f"docker tag {shlex.quote(image)} {self.CACHE_REPO}:{image[7:19]}", timeout=60)
            await self._prune_images()

    async def _prune_images(self):
        """Keep the `image_cache` (default 3) sandbox images used last; older ones go unless a container uses them."""
        keep = int(self.cfg.get("image_cache", 3))
        rc, out, _ = await self._host(f"docker image ls {self.CACHE_REPO} --format '{{{{.Tag}}}}' | xargs -r -I@ "
                                      f"docker image inspect -f '{{{{.Metadata.LastTagTime}}}} @' {self.CACHE_REPO}:@",
                                      timeout=60)
        tags = [l.split()[-1] for l in sorted(out.splitlines(), reverse=True) if l.strip()] if rc == 0 else []
        old = " ".join(f"{self.CACHE_REPO}:{t}" for t in tags[keep:])
        if old:   # (docker refuses to remove an image a container still uses)
            await self._host(f"for i in {old}; do docker rmi $i >/dev/null 2>&1; done; true", timeout=300)

    async def _get_image(self, image: str, pull_auth):
        rc, _, _ = await self._host(f"docker image inspect {shlex.quote(image)} >/dev/null 2>&1", timeout=60)
        if rc == 0:
            return
        if rc == 255:
            raise RunnerError(f"{self.conn.target} is unreachable over SSH")
        # an image this host has (e.g. the sandbox's own) is copied over: no registry needed, and the LAN is fast
        lrc, _, _ = await sh("docker", "image", "inspect", image)
        if lrc == 0 and self.cfg.get("copy_images", True):
            t0 = time.monotonic()
            cmd = f"docker save {shlex.quote(image)} | {' '.join(shlex.quote(a) for a in self.conn.argv('docker load'))}"
            rc, out, err = await sh("sh", "-c", cmd, timeout=parse_duration(self.cfg.get("copy_timeout", "1h")))
            if rc == 0:
                log.info("%s: copied image %s to %s in %.0fs", self.cfg["_name"], image, self.conn.target,
                         time.monotonic() - t0)
                return
            log.warning("%s: copying image %s failed (%s); pulling it there instead", self.cfg["_name"], image,
                        (err or out).strip()[-200:])
        login = ""
        if pull_auth:   # a private registry: a throwaway docker config on the server, removed after the pull
            user, pw = pull_auth
            reg = image.split("/")[0] if "." in image.split("/")[0] else "docker.io"
            login = (f"export DOCKER_CONFIG=$(mktemp -d); trap 'rm -rf $DOCKER_CONFIG' EXIT; "
                     f"printf %s {shlex.quote(pw)} | docker login -u {shlex.quote(user)} --password-stdin {reg} >/dev/null && ")
        rc, out, err = await self._host(login + f"docker pull -q {shlex.quote(image)}",
                                        timeout=parse_duration(self.cfg.get("copy_timeout", "1h")))
        if rc != 0:
            raise RunnerError(f"image {image} is not on {self.conn.target} and pulling it failed: "
                              f"{(err or out).strip()[-300:]}")

    async def create(self, name, gpus, image, pubkey, pull_auth=None, slots=None):
        phys = self.physical(slots) if slots else self.gpus[:gpus]
        # never on a GPU someone else is using right now (the coordinator checks too; this closes the gap)
        rc, out, err = await self._host("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits",
                                        timeout=60)
        if rc != 0:
            raise RunnerError(f"{self.conn.target}: nvidia-smi failed ({(err or out).strip()[-200:]})")
        used = {int(i): int(float(m)) for i, m in (l.split(",") for l in out.splitlines() if "," in l)}
        busy = [i for i in phys if used.get(i, 0) > int(self.cfg.get("busy_mem_mib", 1024))]
        if busy:
            raise RunnerError(f"no free GPU: {self.conn.target} GPU {busy} in use by someone else")
        await self._ensure_image(image, pull_auth)
        dev = ",".join(map(str, phys))
        args = ["docker", "run", "-d", "--init", "--name", name, "--label", "gpucoord.machine=1",
                "--label", f"gpucoord.machine.gpus={dev}", "--gpus", f'"device={dev}"',   # quoted: "4,5" is one value
                "--shm-size", str(self.cfg.get("shm_size", "16g")), *map(str, self.cfg.get("docker_args") or []),
                "--entrypoint", "sleep", image, "infinity"]
        await self._host(f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1", timeout=60)   # a leftover of a crash
        rc, out, err = await self._host(" ".join(shlex.quote(a) for a in args), timeout=300)
        if rc != 0:
            raise RunnerError(f"docker run on {self.conn.target} failed: {(err or out).strip()[-300:]}")
        return name, float(self.cfg.get("usd_per_hour", 0) or 0)

    async def status(self, mid):
        rc, out, err = await self._host(f"docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(mid)}", timeout=60)
        if rc == 255 or rc == -1:
            raise RunnerError(f"{self.conn.target} unreachable: {err.strip()[-200:]}")
        if rc != 0:
            return {"state": "gone", "transport": None, "detail": "container not found"}
        if out.strip() == "true":
            return {"state": "running", "transport": SshDockerExec(self.conn, mid), "detail": ""}
        return {"state": "gone", "transport": None, "detail": "container stopped"}

    def root_transport(self, mid):
        return SshDockerExec(self.conn, mid, user="0")

    async def snapshot(self, mid, tag, ttl=None):
        """The machine container's filesystem as an image on the server (a later machine starts from it)."""
        ref = f"gpucoord-env:{tag}"
        rc, out, err = await self._host(f"docker commit --pause=false {shlex.quote(mid)} {ref}", timeout=1800)
        if rc != 0:
            raise RunnerError(f"docker commit on {self.conn.target} failed: {(err or out).strip()[-200:]}")
        return ref

    async def drop_snapshot(self, ref):
        await self._host(f"docker rmi {shlex.quote(ref)} >/dev/null 2>&1; true", timeout=120)

    async def terminate(self, mid):
        rc, out, err = await self._host(f"docker rm -f {shlex.quote(mid)}", timeout=120)
        if rc != 0 and "No such container" not in err:
            raise RunnerError(f"docker rm on {self.conn.target} failed: {(err or out).strip()[-200:]}")

    async def list(self, prefix):
        rc, out, err = await self._host(f"docker ps -a --filter name={shlex.quote(prefix)} --format '{{{{.Names}}}}'",
                                        timeout=60)
        if rc != 0:
            raise RunnerError(f"docker ps on {self.conn.target} failed: {(err or out).strip()[-200:]}")
        return [n for n in out.split() if n.startswith(prefix)]

    async def observe(self, prefix: str) -> dict:
        """The server's GPUs right now: {index: {...}}, each with its processes as (pid, MiB, container id or
        None for a host process), plus {container id: name} of this coordinator's machines there."""
        rc, out, err = await self._host(OBSERVE % shlex.quote(prefix), timeout=60)
        if rc != 0:
            raise RunnerError(f"observing {self.conn.target} failed: {(err or out).strip()[-200:]}")
        gpus, ours, part = {}, {}, "gpus"
        by_uuid = {}
        for line in out.splitlines():
            if line.startswith("#"):
                part = line[1:]
                continue
            if not line.strip():
                continue
            if part == "gpus":
                p = [x.strip() for x in line.split(",")]
                if len(p) < 6 or not p[0].isdigit():
                    continue
                num = lambda x: int(float(x)) if x.replace(".", "", 1).isdigit() else 0
                g = {"index": int(p[0]), "uuid": p[1], "name": p[2], "mem_used": num(p[3]), "mem_total": num(p[4]),
                     "util": num(p[5]), "cc": p[6] if len(p) > 6 else "", "clk": num(p[7]) if len(p) > 7 else 0,
                     "procs": []}
                gpus[g["index"]] = g
                by_uuid[g["uuid"]] = g
            elif part == "apps":
                p = [x.strip() for x in line.split(",")]
                if len(p) == 4 and p[1].isdigit() and p[0] in by_uuid and p[3] != "?":
                    mem = int(float(p[2])) if p[2].replace(".", "", 1).isdigit() else -1
                    by_uuid[p[0]]["procs"].append((int(p[1]), mem, None if p[3] == "-" else p[3]))
            elif part == "ours":
                p = line.split()
                if len(p) == 2:
                    ours[p[0]] = p[1]
        return {"gpus": gpus, "ours": ours}


def _sync_run(argv, timeout):
    import subprocess
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except (subprocess.TimeoutExpired, OSError) as e:
        return -1, "", str(e)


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
        t0 = time.monotonic()
        if image.startswith(self.SNAP):   # a sandbox's filesystem saved earlier (snapshot()): no build
            try:
                img = modal.Image.from_id(image[len(self.SNAP):], client=client)   # (no I/O)
            except Exception as e:
                raise RunnerError(f"Modal could not load the saved environment {image}: {str(e)[-200:]}") from None
        else:
            secret = modal.Secret.from_dict({"REGISTRY_USERNAME": pull_auth[0], "REGISTRY_PASSWORD": pull_auth[1]}) \
                if pull_auth else None
            img = modal.Image.from_registry(image, secret=secret, add_python=self.cfg.get("add_python"))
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

    SNAP = "modal-image:"

    async def snapshot(self, mid, tag, ttl=None):
        """The sandbox's filesystem as a Modal image (kept `ttl` seconds) a later sandbox starts from."""
        modal, client, _ = await self._c()
        sb = await modal.Sandbox.from_id.aio(mid, client=client)
        img = await sb.snapshot_filesystem.aio(timeout=int(parse_duration(self.cfg.get("env_timeout", "10m"))),
                                               ttl=int(ttl) if ttl else None)
        return self.SNAP + img.object_id

    async def drop_snapshot(self, ref):
        pass   # Modal keeps a snapshot image for its ttl, then drops it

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
        # GPU sandboxes must be ephemeral (deleted when stopped); no auto-stop: the backend gives it back itself
        common = dict(labels={"gpucoord": name}, os_user=self.cfg.get("os_user", "root"), auto_stop_interval=0,
                      auto_delete_interval=0, ephemeral=True)
        if image.startswith(self.SNAP):   # a sandbox's filesystem saved earlier (snapshot()), with its resources
            params = d.CreateSandboxFromSnapshotParams(snapshot=image[len(self.SNAP):], **common)
        else:
            res = d.Resources(gpu=gpus, gpu_type=d.GpuType(str(_as_list(self.cfg["gpu_type"])[0])),
                              cpu=self.cfg.get("cpu"), memory=self.cfg.get("memory_gb"), disk=self.cfg.get("disk_gb"))
            params = d.CreateSandboxFromImageParams(image=image, resources=res, **common)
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

    SNAP = "daytona-snapshot:"

    async def snapshot(self, mid, tag, ttl=None):
        """The sandbox's filesystem as a Daytona snapshot a later sandbox starts from."""
        d, c = await self.client()
        sb = await c.get(mid)
        await sb.create_snapshot(tag, timeout=parse_duration(self.cfg.get("env_timeout", "10m")))
        for _ in range(60):   # the sandbox leaves its 'snapshotting' state a little later; until then it can't be deleted
            st = str(getattr((await c.get(mid)).state, "value", "")).lower()
            if "snapshot" not in st:
                break
            await asyncio.sleep(1)
        return self.SNAP + tag

    async def drop_snapshot(self, ref):
        d, c = await self.client()
        try:
            await c.snapshot.delete(await c.snapshot.get(ref[len(self.SNAP):]))
        except Exception as e:
            if "not found" not in str(e).lower() and "404" not in str(e):
                raise RunnerError(f"Daytona: deleting snapshot {ref} failed: {e}") from None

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


PROVIDERS = {"runpod": RunPod, "vast": Vast, "docker": DockerMachines, "modal": Modal, "daytona": Daytona,
             "ssh": SshHost}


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
                                "connection", "temporarily", "try again", "unexpected error"))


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


# ============================================================================ sandbox file trees
# Paths of the sandbox's own filesystem a --snapshot leaves out: Docker's per-container files, pseudo filesystems,
# and package caches (never needed by a job). Patterns relative to /, matched against each path and its parents.
SNAPSHOT_EXCLUDE = ["proc", "sys", "dev", "run/secrets", "etc/hosts", "etc/hostname", "etc/resolv.conf",
                    "root/.cache/pip", "home/*/.cache/pip", "var/cache/apt", "var/lib/apt/lists"]
# Where agents and tools keep logins (the agent's Claude / Codex tokens, the coordinator token, cloud and git
# credentials, SSH keys): never copied to a machine or baked into an image, whatever the config says.
SECRET_PATHS = [f"{h}/{p}" for h in ("root", "home/*") for p in (
    ".claude", ".claude.json", ".codex", ".config/gpucoord", ".gpucoord.yaml", ".ssh", ".netrc", ".git-credentials",
    ".docker", ".aws", ".azure", ".config/gcloud", ".config/gh", ".huggingface", ".cache/huggingface/token",
    ".kaggle", ".npmrc", ".pypirc")]
_SIG = "%y %m %s %T@ %C@ "   # type, mode, size, mtime, ctime: an entry changed if any of these did


async def _cexec(container: str, script: str, *args: str, stdin: bytes | None = None,
                 stdout_file: str | None = None, timeout: float = 600) -> tuple[int, bytes, str]:
    """sh -c script, as root, in a container on this host."""
    out = open(stdout_file, "wb") if stdout_file else asyncio.subprocess.PIPE
    try:
        p = await asyncio.create_subprocess_exec("docker", "exec", "-i", "-u", "0", container, "sh", "-c", script,
                                                 "sh", *args, stdin=asyncio.subprocess.PIPE, stdout=out,
                                                 stderr=asyncio.subprocess.PIPE)
        try:
            o, e = await asyncio.wait_for(p.communicate(stdin or b""), timeout)
        except asyncio.TimeoutError:
            p.kill()
            await p.wait()
            return -1, b"", f"timeout after {timeout:.0f}s"
        return p.returncode, o or b"", (e or b"").decode(errors="replace")
    finally:
        if stdout_file:
            out.close()


def _parse_sigs(out: bytes) -> dict[str, str]:
    r = {}
    for rec in out.decode(errors="surrogateescape").split("\0"):
        p = rec.split(" ", 5)
        if len(p) == 6 and p[5] and p[0] in ("f", "d", "l"):   # sockets, fifos, devices: not copied
            r[p[5]] = " ".join(p[:5])
    return r


async def list_tree(container: str, base: str, excludes=()) -> dict[str, str] | None:
    """Every file, directory and symlink under `base` in the container: relative path -> signature.
    None if it can't be listed this way (no GNU find): the caller copies the whole tree instead."""
    ex = []
    for e in excludes:
        ex += (["-o"] if ex else []) + ["-name", e]
    expr = ["(", *ex, ")", "-prune", "-o"] if ex else []
    rc, out, _ = await _cexec(container, 'cd "$1" || exit 3; shift; exec find . "$@"', base, *expr,
                              "-printf", _SIG + "%P\\0", timeout=600)
    if rc not in (0, 1) or (rc == 1 and not out):
        return None
    return _parse_sigs(out)


async def stat_paths(container: str, base: str, paths: list[str]) -> dict[str, str] | None:
    """The signature of each of these paths (relative to base) in the container; missing ones are left out."""
    if not paths:
        return {}
    rc, out, _ = await _cexec(container, 'cd "$1" && xargs -0 sh -c \'exec find "$@" -maxdepth 0 -printf "$0"\' '
                              f'"{_SIG}%p\\0"', base, stdin="\0".join(paths).encode(), timeout=600)
    if rc not in (0, 1, 123):   # 123: some path vanished
        return None
    return {os.path.normpath(k): v for k, v in _parse_sigs(out).items()}


async def tar_paths(container: str, base: str, paths: list[str], out_path: str):
    """These entries (relative to base; directories without their contents) into a tar file."""
    rc, _, err = await _cexec(container, 'cd "$1" && exec tar --null --no-recursion --ignore-failed-read -T - -cf -',
                              base, stdin="\0".join(paths).encode(), stdout_file=out_path, timeout=3600)
    if rc not in (0, 1):   # 1: a file changed while it was read
        raise RunnerError(f"could not read {base} from the sandbox: {err.strip()[-300:]}")


def _under(path: str, roots) -> bool:
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


async def rootfs_changes(sb: Sandbox, cwd: str, exclude=()) -> dict[str, str] | None:
    """What the agent changed in its sandbox's own filesystem (not its volumes, not cwd): `docker diff`, with each
    added or changed path's signature; deleted paths map to "D". Paths are relative to /."""
    import fnmatch
    rc, out, _ = await sh("docker", "diff", sb.id, timeout=300)
    if rc != 0:
        return None
    skip = [m for m in sb.mounts] + [cwd]
    exclude = list(SNAPSHOT_EXCLUDE) + list(exclude or []) + SECRET_PATHS
    now, present = {}, []
    for line in out.splitlines():
        k, _, p = line.partition(" ")
        if not p.startswith("/") or p == "/" or _under(p, skip):
            continue
        rel = p[1:]
        parts = rel.split("/")
        if any(fnmatch.fnmatch("/".join(parts[:i]), pat) for pat in exclude for i in range(1, len(parts) + 1)):
            continue
        if k == "D":
            now[rel] = "D"
        else:
            present.append(rel)
    sigs = await stat_paths(sb.id, "/", present)
    if sigs is None:
        return None
    now.update(sigs)
    return now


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
    base: str = ""                # the image its environment builds on (image: sandbox: the sandbox's, by local id)
    env: str = ""                 # the saved environment it was started from (envs), if any
    used: bool = False            # a job ran on it (so its filesystem may be worth saving)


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
        self.index_base = index_base
        kind = cfg.get("provider", name)
        # an owned server runs the agent's own sandbox image by default, as a local GPU does
        self.image = cfg.get("image") or ("sandbox" if kind == "ssh" else
                                          "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
        self.keep_warm = parse_duration(cfg.get("keep_warm", "10m"))
        self.boot_timeout = parse_duration(cfg.get("boot_timeout", "15m"))
        self.spend_limit = float(cfg.get("spend_limit_usd", 0) or 0)   # 0: no limit
        # how much one job may copy to its machine (only what changed is copied): a server on the LAN takes more
        self.sync_max = int(float(cfg.get("sync_max_mb", 16384 if kind == "ssh" else 2048)) * 2**20)
        # On the sandbox's own image a workspace venv or node_modules works on the machine too (same paths, same
        # interpreter), so it is copied like any other file; on another image it would not run, so it is left out.
        same = cfg.get("image", "sandbox" if kind == "ssh" else "") == "sandbox"
        self.excludes = list(cfg.get("sync_exclude", ["__pycache__", "*.pyc"] if same else
                                     [".git", "__pycache__", "*.pyc", ".venv", "node_modules"]))
        self._trees: dict[tuple[str, str], dict[str, str]] = {}   # (machine, dir) -> path -> stat of what it has
        # Saved environments, one per agent ("user/agent"): a machine's filesystem saved when it is given back
        # (providers with snapshots), or the sandbox's own changes baked into an image in `registry` (others).
        # The agent's next machine starts from it, so its installs, builds and caches are there at once.
        self.reuse_env = bool(cfg.get("reuse_env", True))
        self.env_ttl = parse_duration(cfg.get("env_ttl", "24h"))
        self.env_max = int(cfg.get("env_max", 8))
        self.env_push_min = int(float(cfg.get("env_push_min_mb", 256)) * 2**20)
        self.env_depth = int(cfg.get("env_depth", 16))   # saves on top of saves before starting from the image again
        self.envs: dict[str, dict] = {}   # owner -> {ref, base, kind: machine | sandbox, created, file}
        self.env_dir = os.path.join(state_dir, "envs")
        self._baking: set[str] = set()
        self.prefix = f"{instance}-{name}-"
        cfg = dict(cfg, _name=name, _key=self._ensure_key(state_dir), _state_dir=state_dir)
        self.provider = provider or PROVIDERS[cfg.get("provider", name)](cfg)
        # an owned server's slots default to the GPUs it lets us use; a rented backend's to one machine's worth
        self.slots = [f"{name}:{i}" for i in range(int(cfg.get("slots") or len(getattr(self.provider, "gpus", [])) or 1))]
        self.owned = bool(getattr(self.provider, "owned", False))
        self.observed: dict[str, dict] = {}     # owned server: slot -> its GPU as last seen (all slots, leased or not)
        self.observed_at = 0.0
        self.pid_lease: dict[int, int | None] = {}   # owned server: namespaced pid -> lease id of our machine running it
        self.observe_every = parse_duration(cfg.get("observe_every", "10s"))
        # image: sandbox -> machines run the image the agent's sandbox was created from (pushed to `registry`)
        self.sandbox_image = self.image == "sandbox"
        self.registry = Registry(cfg["registry"], state_dir, name) if cfg.get("registry") else None
        if self.sandbox_image and not self.registry and cfg.get("provider", name) not in ("docker", "ssh"):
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
    # providers reached through their SDK or docker exec, or (ssh: an owned server) with your own SSH setup
    NO_SSH = ("modal", "daytona", "docker", "ssh")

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
        self.envs = d.get("envs", {})

    def _save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"spent": self.spent, "machines": [asdict(m) for m in self.machines.values()],
                       "jobs": [asdict(j) for j in self.jobs.values()], "zombies": sorted(self.zombies),
                       "failures": self.failures, "failed_at": self._failed_at, "last_error": self.last_error,
                       "envs": self.envs},
                      f, indent=1)
        os.replace(tmp, self.state_path)

    def spend(self, now=None) -> float:
        now = now or time.time()
        return self.spent + sum(m.cost_per_hr * (now - m.created) / 3600 for m in self.machines.values())

    # ------------------------------------------------------------------ inventory
    PID_NS = 32   # an owned server's pids are reported as (index_base << 32) | pid: never mistaken for this host's

    def ns_pid(self, pid: int) -> int:
        return (self.index_base << self.PID_NS) | pid

    def owns_pid(self, key: int) -> bool:
        return key >> self.PID_NS == self.index_base

    def attribute(self, keys: list[int]) -> dict[int, int | None]:
        """Namespaced pid -> lease id of the machine container running it (None: anyone else's process)."""
        return {k: self.pid_lease.get(k) for k in keys}

    def gpus(self) -> list[GpuInfo]:
        leased = {s for m in self.machines.values() if m.lease for s in m.slots}
        out = []
        stale = time.time() - self.observed_at > max(6 * self.observe_every, 120)
        for i, s in enumerate(self.slots):
            o = self.observed.get(s)
            if o is not None:   # an owned server: what its GPU is doing now, whoever is using it
                procs = [(self.ns_pid(p), mem) for p, mem, _ in o["procs"]]
                g = GpuInfo(s, self.index_base + i, o["name"], o["mem_used"], o["mem_total"], o["util"],
                            sorted(p for p, _ in procs), sorted(procs), o["cc"], o["clk"])
                if stale:   # the server stopped answering: not handed out until it does again
                    g.mem_used_mib = max(g.mem_used_mib, 10**9)
                out.append(g)
                continue
            if self.owned:   # not seen yet (just started, or unreachable since): unknown, so not handed out
                out.append(GpuInfo(s, self.index_base + i, self.cfg.get("gpu_name") or f"({self.name}: not seen yet)",
                                   10**9, 0, 0))
                continue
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
                    "docker": "a few seconds", "ssh": "a few seconds (minutes the first time an image is copied there)"}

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
                self._terminate(m, "its GPUs went to another lease", keep_env=True)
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
                m.base = sb.image
                pull_auth = self.registry.pull_auth() if self.registry else None
            else:
                m.base = self.image
            if self._terminating:   # machines being given up first (their GPUs may be the ones we get, and the
                await asyncio.gather(*self._terminating, return_exceptions=True)   # agent's environment is saved)
            env = self._env_for(m.owner, m.base)
            kw = {"slots": m.slots} if getattr(self.provider, "slot_aware", False) else {}
            mid = None
            if env:   # the agent's saved environment; if it can't be had (expired, deleted), the plain image
                try:
                    mid, cost = await asyncio.wait_for(
                        self.provider.create(name, len(m.slots), env["ref"], self.pubkey, pull_auth, **kw),
                        self.boot_timeout)
                    m.env = env["ref"]
                except (RunnerError, OSError, asyncio.TimeoutError) as e:
                    log.warning("%s: starting from the saved environment %s failed (%s); using %s", self.name,
                                env["ref"], str(e)[:200], m.image)
                    await self._drop_env(m.owner)
            for attempt in range(0 if mid else 3):   # a transient API error (5xx, timeout) is retried; no capacity is not
                try:
                    mid, cost = await asyncio.wait_for(
                        self.provider.create(name, len(m.slots), m.image, self.pubkey, pull_auth, **kw),
                        self.boot_timeout)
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
            if m.env:
                self._restore_trees(m)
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
                    self._terminate(m, "lease ended", keep_env=True)
                elif m.state == "ready":
                    m.state = "warm"
                self._save()

    def _terminate(self, m: Machine, why: str, keep_env: bool = False):
        """keep_env: a healthy machine given back in the normal course: save its filesystem first (if the provider
        can), as the agent's environment for its next machine."""
        trees = {d: v for (mid, d), v in self._trees.items() if mid == m.id}
        for d in trees:
            self._trees.pop((m.id, d), None)
        save = (keep_env and self.reuse_env and m.used and m.state in ("ready", "warm") and
                callable(getattr(self.provider, "snapshot", None)) and not m.id.startswith("pending-"))
        self.machines.pop(m.id, None)
        transport = self._transport.pop(m.id, None)
        self.spent += m.cost_per_hr * (time.time() - m.created) / 3600
        task = self._ready.pop(m.id, None)
        if task and not task.done() and not m.id.startswith("pending-"):   # (pending: _boot cleans up)
            task.cancel()
        self._save()
        if not m.id.startswith("pending-"):
            log.info("%s: terminating machine %s (%s)%s", self.name, m.id, why,
                     "; saving its environment first" if save else "")
            work = self._save_env_then_terminate(m, trees, transport) if save else self._terminate_retry(m.id)
            t = asyncio.get_running_loop().create_task(work)
            self._terminating.add(t)
            t.add_done_callback(self._terminating.discard)

    # --------------------------------------------------------------- saved environments
    def _env_for(self, owner: str, base: str) -> dict | None:
        e = self.envs.get(owner)
        if not self.reuse_env or not e or e.get("base") != base or time.time() - e.get("created", 0) > self.env_ttl:
            return None
        if e.get("depth", 1) >= self.env_depth:   # each save adds a layer (images have at most ~127): start over
            return None
        return e

    def _env_file(self, owner: str) -> str:
        return os.path.join(self.env_dir, f"{self.prefix}{hashlib.sha256(owner.encode()).hexdigest()[:16]}.json")

    def _restore_trees(self, m: Machine):
        e = next((e for e in self.envs.values() if e.get("ref") == m.env), None)
        try:
            with open(e["file"]) as f:
                for d, listing in json.load(f).items():
                    self._trees[(m.id, d)] = listing
        except (TypeError, KeyError, OSError, ValueError):
            pass   # unknown: the first job copies its directories whole

    async def _record_env(self, owner: str, ref: str, base: str, kind: str, trees: dict, depth: int = 1,
                          drop_old: bool = True) -> dict | None:
        """Returns the environment it replaces (dropped already unless drop_old is false)."""
        os.makedirs(self.env_dir, exist_ok=True)
        path = self._env_file(owner)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(trees, f)
        old = self.envs.get(owner)
        os.replace(tmp, path)
        self.envs[owner] = {"ref": ref, "base": base, "kind": kind, "created": time.time(), "file": path,
                            "depth": depth}
        self._save()
        log.info("%s: saved the environment of %s as %s", self.name, owner, ref)
        if old and old.get("ref") == ref:
            old = None
        if old and drop_old:
            await self._drop_ref(old)
        while len(self.envs) > self.env_max:   # the oldest go first
            await self._drop_env(min(self.envs, key=lambda o: self.envs[o].get("created", 0)))
        return old

    async def _drop_ref(self, e: dict):
        try:
            if e.get("kind") == "machine" and hasattr(self.provider, "drop_snapshot"):
                await self.provider.drop_snapshot(e["ref"])
        except Exception as ex:
            log.warning("%s: dropping saved environment %s failed: %s", self.name, e.get("ref"), ex)

    async def _drop_env(self, owner: str):
        e = self.envs.pop(owner, None)
        if not e:
            return
        self._save()
        await self._drop_ref(e)
        try:
            os.unlink(e.get("file", ""))
        except OSError:
            pass

    async def _save_env_then_terminate(self, m: Machine, trees: dict, t: Transport | None):
        t0 = time.time()
        try:
            if t is not None:   # the jobs' scripts and logs are not part of an environment
                await t.run(f"rm -rf {WORK}/j*", timeout=60)
            tag = f"{self.prefix}{hashlib.sha256(m.owner.encode()).hexdigest()[:10]}-{int(t0)}"
            ref = await asyncio.wait_for(self.provider.snapshot(m.id, tag, ttl=self.env_ttl),
                                         parse_duration(self.cfg.get("env_timeout", "10m")) + 60)
            prev = next((e for e in self.envs.values() if e.get("ref") == m.env), None) if m.env else None
            old = await self._record_env(m.owner, ref, m.base or m.image, "machine", trees,
                                         depth=(prev or {}).get("depth", 0) + 1, drop_old=False)
        except Exception as e:
            old = None
            log.warning("%s: saving the environment of machine %s failed (%s)", self.name, m.id, str(e)[:300])
        self.spent += m.cost_per_hr * (time.time() - t0) / 3600
        await self._terminate_retry(m.id)
        if old:   # (after the machine: it may have been started from it)
            await self._drop_ref(old)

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
                self._terminate(m, f"idle for {self.keep_warm / 60:.0f} min", keep_env=True)
        for mid in list(self.zombies):
            await self._terminate_retry(mid, tries=1)
        for owner, e in list(self.envs.items()):
            if now - e.get("created", 0) > self.env_ttl:
                await self._drop_env(owner)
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
        if hasattr(self.provider, "observe"):
            if now - self.observed_at >= self.observe_every - 1:
                await self._observe()
            return
        for m in list(self.machines.values()):
            if m.lease and m.state == "ready":
                try:
                    await self._poll_util(m)
                except Exception:
                    pass

    async def _observe(self):
        """An owned server: every GPU this backend may use, and whose processes run on it (ours: by container)."""
        try:
            o = await self.provider.observe(self.prefix)
        except Exception as e:
            log.warning("%s: %s", self.name, str(e)[:200])
            return
        lease_of = {}
        for cid, cname in o["ours"].items():
            m = self.machines.get(cname)
            lease_of[cid] = m.lease if m else None
        phys = self.provider.gpus
        pid_lease = {}
        for i, s in enumerate(self.slots):
            g = o["gpus"].get(phys[i]) if i < len(phys) else None
            if g is None:
                continue
            self.observed[s] = g
            self.gpu_static[s] = {"name": g["name"], "mem_total": g["mem_total"], "cc": g["cc"], "clk": g["clk"]}
            self.util[s] = (g["util"], g["mem_used"])
            for pid, _, cid in g["procs"]:
                pid_lease[self.ns_pid(pid)] = lease_of.get(cid) if cid else None
        self.pid_lease = pid_lease
        self.observed_at = time.time()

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

    # --------------------------------------------------------------- what a job sees of the sandbox
    # A machine keeps what it was sent (per directory: path -> type, mode, size, mtime, ctime), so each job copies
    # only what changed in the sandbox since, and removes there what the sandbox removed.
    def rootfs_path(self, job_id: int) -> str:
        return os.path.join(self.log_dir, f"j{job_id}.rootfs")

    async def _sync_cwd(self, job_id, m: Machine, t: Transport, sb: Sandbox, cwd: str, snapshot: bool,
                        pretaken: bool):
        if snapshot and self.local is not None:   # the local snapshot image taken at submit time is not used here
            await self.local._drop_snapshot(job_id)
        if not (snapshot and os.path.exists(self.snap_path(job_id))):
            now = await list_tree(sb.id, cwd, self.excludes)
            if now is not None:
                await self._push_tree(job_id, m, t, sb, cwd, now)
                return
        # the whole directory: as it was at submit time (--snapshot), or a sandbox without GNU find
        self._trees.pop((m.id, cwd), None)
        tar, digest = await self._pack(job_id, sb, cwd, snapshot, pretaken)
        try:
            if m.synced.get(cwd) != digest:
                rc, _, err = await t.run(f"mkdir -p {shlex.quote(cwd)} && tar --no-same-owner -C {shlex.quote(cwd)} -xf -",
                                         stdin_file=tar, timeout=1800)
                self._check_copy(m, rc, err, cwd)
                m.synced[cwd] = digest
        finally:
            os.unlink(tar)

    def _check_copy(self, m: Machine, rc: int, err: str, what: str):
        if rc in (255, -1):   # the connection, not tar: the machine may be gone (lets the job be requeued)
            self._machine_lost(m, f"unreachable while copying {what} ({err.strip()[-120:]})")
            raise MachineUnavailable(f"{self.name} machine {m.id} became unreachable while copying {what}")
        if rc != 0:
            raise RunnerError(f"copying {what} to the machine failed: {err.strip()[-300:]}")

    async def _push_tree(self, job_id, m: Machine, t: Transport, sb: Sandbox, base: str, now: dict[str, str],
                         root: bool = False, tar_file: str | None = None):
        """Make `base` on the machine what `now` says the sandbox has: send the entries that changed, remove the
        ones the sandbox no longer has. root: the sandbox's own filesystem (paths relative to /), written as root.
        tar_file: these entries already packed (a submit-time snapshot): sent whole."""
        key = (m.id, base)
        prev = self._trees.get(key, {})
        send = [p for p, sig in now.items() if sig != "D" and prev.get(p) != sig]
        gone = sorted({p for p in prev if p not in now} |
                      {p for p, sig in now.items() if sig == "D" and prev.get(p) != "D"} |
                      {p for p in send if p in prev and prev[p][:1] != now[p][:1]})   # file <-> directory
        rt = t
        if root:
            mk = getattr(self.provider, "root_transport", None)
            rt = mk(m.id) if mk else t
        q = shlex.quote(base)
        what = "your sandbox's changes outside the workspace" if root else base
        if gone:
            rc, _, err = await rt.run(f"cd {q} && xargs -0 rm -rf --", stdin="\0".join(gone), timeout=600)
            self._check_copy(m, rc, err, what)
        if not (send or tar_file or gone) and key not in self._trees and not root:   # an empty directory
            rc, _, err = await rt.run(f"mkdir -p {q}", timeout=120)
            self._check_copy(m, rc, err, what)
        if send or tar_file:
            path = tar_file or os.path.join(self.log_dir, f"j{job_id}.up{'-root' if root else ''}.tar")
            try:
                if not tar_file:
                    await tar_paths(sb.id, base, send, path)
                size = os.path.getsize(path)
                if size > self.sync_max:
                    hint = ("keep large files (models, datasets, caches) in the workspace or on the server, or "
                            "remove them from your sandbox" if root else
                            f"run the job from a smaller directory (cwd), or keep large files (models, datasets) "
                            f"out of it")
                    raise RunnerError(f"{what}: {size / 2**20:.0f} MiB changed since {m.id} last got it; a job may "
                                      f"copy up to {self.sync_max / 2**20:.0f} MiB to {self.name}. {hint}")
                x = "tar -C / -xpf -" if root else f"mkdir -p {q} && tar --no-same-owner -C {q} -xf -"
                rc, _, err = await rt.run(x, stdin_file=path, timeout=3600)
                self._check_copy(m, rc, err, what)
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
        self._trees[key] = now
        if send or gone:
            log.info("%s: J%d: %s: sent %d entries, removed %d", self.name, job_id, what, len(send), len(gone))

    async def _sync_rootfs(self, job_id, m: Machine, t: Transport, sb: Sandbox, cwd: str, pretaken: bool):
        """--snapshot: the sandbox's own filesystem changes (what `docker commit` captures for a local job) applied
        to the machine. Only where the machine runs the sandbox's image: the changes are relative to it.
        Returns a note when they could not be applied."""
        if not self.sandbox_image:
            return (f"--snapshot: the machine runs {self.image}, not your sandbox's image, so only {cwd} was copied; "
                    f"your installs and patched libraries elsewhere are not there")
        if m.base and m.base != sb.image:
            return "--snapshot: the machine runs another sandbox's image, so only your working directory was copied"
        pre = self.rootfs_path(job_id)
        if pretaken and os.path.exists(pre + ".json") and os.path.exists(pre + ".tar"):
            with open(pre + ".json") as f:
                now = json.load(f)
            os.unlink(pre + ".json")
            await self._push_tree(job_id, m, t, sb, "/", now, root=True, tar_file=pre + ".tar")
            return None
        now = await rootfs_changes(sb, cwd, self.cfg.get("snapshot_exclude"))
        if now is not None:
            self._maybe_bake(m, sb, now)
        if now is None:
            return ("--snapshot: your sandbox's changes could not be listed (it needs GNU find and tar), so only "
                    f"{cwd} was copied")
        await self._push_tree(job_id, m, t, sb, "/", now, root=True)
        return None

    def _maybe_bake(self, m: Machine, sb: Sandbox, now: dict[str, str]):
        """A provider without snapshots (RunPod, Vast) gets a large set of sandbox changes as an image in the
        registry, so the agent's next machine pulls it (from the registry, near the machine) instead of this host
        uploading it to every machine."""
        if not (self.reuse_env and self.registry and not callable(getattr(self.provider, "snapshot", None))) \
                or m.owner in self._baking:
            return
        e = self._env_for(m.owner, sb.image)
        have = {}
        if e:
            try:
                with open(e["file"]) as f:
                    have = json.load(f).get("/", {})
            except (OSError, ValueError):
                pass
        new = sum(int(sig.split()[2]) for p, sig in now.items() if sig[:1] == "f" and have.get(p) != sig)
        if new < self.env_push_min:
            return
        self._baking.add(m.owner)
        t = asyncio.get_running_loop().create_task(self._bake_env(m.owner, sb, now))
        t.add_done_callback(lambda t: t.cancelled() or t.exception())

    async def _bake_env(self, owner: str, sb: Sandbox, now: dict[str, str]):
        d = os.path.join(self.log_dir, f"env-{hashlib.sha256(owner.encode()).hexdigest()[:12]}")
        t0 = time.monotonic()
        try:
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            await tar_paths(sb.id, "/", [p for p, sig in now.items() if sig != "D"], os.path.join(d, "env.tar"))
            with open(os.path.join(d, "del"), "wb") as f:
                f.write("\0".join(p for p, sig in now.items() if sig == "D").encode())
            rc, user, _ = await sh("docker", "image", "inspect", "-f", "{{.Config.User}}", sb.image)
            base = f"gpucoord-env-base:{os.path.basename(d)}"   # (FROM needs a name, not an id)
            await sh("docker", "tag", sb.image, base)
            with open(os.path.join(d, "Dockerfile"), "w") as f:
                f.write(f"FROM {base}\nUSER root\nADD env.tar /\nCOPY del /tmp/.gpucoord-del\n"
                        f"RUN cd / && xargs -0 rm -rf -- < /tmp/.gpucoord-del; rm -f /tmp/.gpucoord-del\n"
                        f"USER {user.strip() or 'root'}\n")
            rc, out, err = await sh("docker", "build", "-q", d, timeout=3600)
            await sh("docker", "rmi", base)   # only the name
            if rc != 0:
                raise RunnerError(f"building the environment image failed: {(err or out).strip()[-300:]}")
            image_id = out.strip().splitlines()[-1]
            ref = await self.registry.push(image_id)
            await sh("docker", "rmi", image_id)   # its layers are in the registry now
            await self._record_env(owner, ref, sb.image, "sandbox", {"/": now})
            log.info("%s: baked %s's sandbox changes into %s in %.0fs", self.name, owner, ref, time.monotonic() - t0)
        except Exception as e:
            log.warning("%s: saving the environment of %s in the registry failed: %s", self.name, owner, str(e)[:300])
        finally:
            self._baking.discard(owner)
            shutil.rmtree(d, ignore_errors=True)

    async def capture_rootfs(self, job_id: int, sb: Sandbox, cwd: str):
        """Submit-time --snapshot for a job that may run here: the sandbox's filesystem changes, as they are now."""
        now = await rootfs_changes(sb, cwd, self.cfg.get("snapshot_exclude"))
        if now is None:
            return
        pre = self.rootfs_path(job_id)
        await tar_paths(sb.id, "/", [p for p, sig in now.items() if sig != "D"], pre + ".tar")
        with open(pre + ".json", "w") as f:
            json.dump(now, f)

    def drop_rootfs(self, job_id: int):
        for ext in (".tar", ".json"):
            try:
                os.unlink(self.rootfs_path(job_id) + ext)
            except OSError:
                pass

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
        m.used = True
        t0 = time.monotonic()
        self._phase[job_id] = ("copy", m.id, t0)
        await self._sync_cwd(job_id, m, t, sb, cwd, snapshot, pretaken)
        snap_note = await self._sync_rootfs(job_id, m, t, sb, cwd, pretaken) if snapshot else None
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
        where = f"your server {self.name}" if self.owned else f"a rented {self.name} machine"
        img = "in your sandbox's image" if self.sandbox_image else f"in image {self.image}"
        snap = ("; your sandbox's changes outside the workspace (installs, patched libraries) were applied there "
                "too (--snapshot)" if snapshot and not snap_note else "")
        self.notes[job_id] = (f"runs on {where} {img}: {cwd} was copied there (what changed since the last job), "
                              f"and the files the job creates or changes in it are copied back when it exits{snap}; "
                              f"other paths and your localhost are not shared" + (f". {snap_note}" if snap_note else ""))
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
                self._trees.pop((m.id, d), None)   # the machine's copy differs from the sandbox's: send it whole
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
                self._trees.pop((m.id, d), None)
            elif (m.id, d) in self._trees:   # the files that came back are now the same on both sides
                await self._note_back(m, rj, d, path)
            m.synced.pop(d, None)   # the machine's copy now differs from what we sent
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    async def _note_back(self, m: Machine, rj, d: str, tar_path: str):
        import tarfile
        try:
            with tarfile.open(tar_path) as tf:
                names = [os.path.normpath(n) for n in tf.getnames()]
        except (tarfile.TarError, OSError):
            names = None
        sigs = await stat_paths(rj.sandbox, d, [n for n in names if n != "."]) if names is not None else None
        if sigs is None:
            self._trees.pop((m.id, d), None)
            return
        self._trees[(m.id, d)].update(sigs)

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
