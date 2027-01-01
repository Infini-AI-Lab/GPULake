"""Remote GPU machines (RunPod, Vast.ai, Lium; Modal and Daytona sandboxes; GPU servers you own, reached over SSH; or a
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
import math
import os
import re
import shlex
import shutil
import time
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, field

from . import market
from .config import parse_duration, parse_images
from .inventory import GpuInfo
from .endpoints import bracket
from .runner import DROP_ENV, MachineUnavailable, RunnerError, Sandbox, sh

log = logging.getLogger("gpulake.remote")

WORK = "/gpulake"   # job scripts, logs and exit codes on a machine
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
             "done > /tmp/.gpulake-image-env; . /tmp/.gpulake-image-env; fi\n"
             "export PATH=\"$PATH:/usr/local/cuda/bin:/usr/local/nvidia/bin\"\n")
# A job on a named image (a model server: `images:` of a backend) gets ALL of the environment the image declares
# (Dockerfile ENV: where its weights and caches live, its preset, ...), as `docker run IMAGE` would give its entry
# point; only the session's own variables and the provider's login plumbing are left out.
IMAGE_ENV_ALL = ("if [ -r /proc/1/environ ]; then tr '\\0' '\\n' < /proc/1/environ | while IFS= read -r kv; do\n"
                 "  case \"$kv\" in HOME=*|HOSTNAME=*|PWD=*|OLDPWD=*|SHLVL=*|TERM=*|_=*|USER=*|LOGNAME=*|SHELL=*|"
                 "MAIL=*|SSH_*|PUBLIC_KEY=*|JUPYTER_PASSWORD=*|*\\'*) ;;\n"
                 "  [A-Za-z_]*=*) n=\"${kv%%=*}\"; case \"$n\" in *[!A-Za-z0-9_]*) ;; *) printf \"export %s='%s'\\n\" "
                 "\"$n\" \"${kv#*=}\";; esac;; esac\n"
                 "done > /tmp/.gpulake-image-env.$$; . /tmp/.gpulake-image-env.$$; rm -f /tmp/.gpulake-image-env.$$; fi\n"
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

    def forward_argv(self, bind: str, lport: int, host: str, port: int) -> list[str]:
        """A long-lived `ssh -N -L bind:lport:host:port` to this machine (a job endpoint): exits if the port can't
        be had, and notices a dead connection within a minute."""
        a = self.argv("")[:-2]   # (without the target and command)
        return [a[0], "-N", *a[1:], "-o", "ExitOnForwardFailure=yes",
                "-L", f"{bracket(bind)}:{lport}:{bracket(host)}:{port}", f"{self.user}@{self.host}"]


class DockerExec(Transport):
    def __init__(self, container: str, user: str = ""):
        self.container, self.user = container, user

    def argv(self, cmd):
        return ["docker", "exec", "-i", *(["-u", self.user] if self.user else []), self.container, "sh", "-c", cmd]

    def __repr__(self):
        return f"docker exec {self.container}"


# ============================================================================ providers
NO_CAPACITY = "no capacity: "   # starts the error of a job or lease no machine could be rented for (nothing broke)


class NoCapacity(RunnerError):
    """The provider has no machine of the GPU types asked for (within the limits) right now. Not a failure of the
    backend: other types are still tried, and these ones again soon. types: the ones that were tried."""

    def __init__(self, msg, types=()):
        super().__init__(msg)
        self.types = [str(t) for t in types]


def _types(cfg: dict, o: dict | None) -> list[str]:
    """the GPU types to try, in order: the lease's choice (opts gpu_type: names of this backend), else the config's and
    the image's own (opts any_gpu_type)"""
    return [str(t) for t in (o or {}).get("gpu_type") or (o or {}).get("any_gpu_type") or _as_list(cfg["gpu_type"])]


def _rented(prov, mid, gpu_type: str, host=None):
    """remember what a machine was rented as (and on which of the provider's hosts), until PodBackend takes it"""
    prov.__dict__.setdefault("rented", {})[str(mid)] = str(gpu_type)
    if host:
        prov.__dict__.setdefault("hosts", {})[str(mid)] = str(host)


def _min_cuda(c: dict, o: dict | None):
    """the CUDA version a host's driver must support: the higher of the backend's and the image's"""
    return max((x for x in (c.get("min_cuda"), (o or {}).get("min_cuda")) if x), key=float, default=None)


# what sshd answers when it runs but does not know our key
LOGIN_REFUSED = "Permission denied"


class _Http:
    guard_s = 0.0   # a machine whose coordinator is silent this long ends itself (set by PodBackend)

    def __init__(self, cfg: dict, key_env: str):
        self.cfg = cfg
        kf = os.path.expanduser(cfg.get("api_key_file") or "")
        self.key = (open(kf).read().strip() if kf and os.path.exists(kf) else os.environ.get(key_env, ""))
        if not self.key:
            raise SystemExit(f"backend {cfg['_name']!r}: no API key (set api_key_file, or {key_env})")

    def auth(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"}

    async def req(self, method: str, url: str, body=None, ok=(200, 201, 202, 204), headers=None):
        import aiohttp
        for attempt in range(6):
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as s:
                async with s.request(method, url, json=body, headers={**self.auth(), **(headers or {})}) as r:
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
ALIVE = "/tmp/.gpulake-alive"   # touched by the coordinator every minute; not touched for guard_s: the machine ends itself


def guard(after_s: float, end: str) -> str:
    """Shell for a rented machine's start: it ends itself (`end`, with the provider's own key for just this machine)
    once its coordinator has been silent for after_s. Nothing on our side can do that when the computer that rented it
    was shut down, lost its network or crashed, and the machine would bill until somebody noticed. "" when off."""
    if not after_s:
        return ""
    loop = (f"touch {ALIVE}; while sleep 60; do [ -e {ALIVE} ] || touch {ALIVE}; n=$(date +%s); "
            f"t=$(stat -c %Y {ALIVE} 2>/dev/null || echo $n); [ $((n-t)) -le {int(after_s)} ] || {{ {end}; }}; done")
    return f"(nohup sh -c {shlex.quote(loop)} >/dev/null 2>&1 &)"


# (the key goes to curl on stdin, never on a command line)
VAST_END = ('K="${CONTAINER_API_KEY:-$(cat "$HOME/.vast_api_key" /root/.vast_api_key 2>/dev/null | head -n 1)}"; '
            'I="${CONTAINER_ID:-$(cat "$HOME/.vast_containerlabel" /root/.vast_containerlabel 2>/dev/null | head -n 1 | '
            'tr -cd 0-9)}"; U="https://console.vast.ai/api/v0/instances/$I/"; '
            'if command -v curl >/dev/null; then printf \'header = "Authorization: Bearer %s"\\n\' "$K" | '
            'curl -s -m 30 -K - -X DELETE -H "Content-Type: application/json" -d "{}" "$U"; else K="$K" U="$U" python3 -c '
            '"import os,urllib.request as r;r.urlopen(r.Request(os.environ[\\"U\\"],b\\"{}\\",{\\"Authorization\\":'
            '\\"Bearer \\"+os.environ[\\"K\\"],\\"Content-Type\\":\\"application/json\\"},method=\\"DELETE\\"),timeout=30)"; fi')
RUNPOD_END = ('printf \'header = "Authorization: Bearer %s"\\n\' "$RUNPOD_API_KEY" | curl -s -m 30 -K - -X DELETE '
              '"https://api.runpod.io/v2/pods/$RUNPOD_POD_ID"; runpodctl remove pod "$RUNPOD_POD_ID"')
RUNPOD_SSHD = (SSHD_INSTALL + " && echo \"$PUBLIC_KEY\" >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys"
               " && /usr/sbin/sshd && ")   # + guard + sleep infinity


RUNPOD_DRIVER_CAPS = "compute,utility,video,graphics"


class RunPod(_Http):
    """RunPod pods (REST API v2; v1 at rest.runpod.io was retired 2026-11-15). The pod image must run sshd with
    PUBLIC_KEY, as RunPod's own images do."""
    API = "https://api.runpod.io/v2"

    def __init__(self, cfg):
        super().__init__(cfg, "RUNPOD_API_KEY")

    def _body(self, name, gpu_type, gpus, image, pubkey, o) -> dict:
        c = self.cfg
        gpu = {"id": gpu_type, "count": gpus}
        cuda = _min_cuda(c, o)
        if cuda:                # the host's CUDA version (driver), compared numerically by RunPod
            gpu["minCudaVersion"] = str(cuda)
        # host RAM (a named image may need more: weights streamed from pinned host memory)
        ram = market.ram_need(o.get("min_ram_gb") or c.get("min_ram_gb"), market.card(gpu_type)[0])
        if ram:
            gpu["minRamPerGpu"] = -(-int(ram) // max(gpus, 1))
        if c.get("min_vcpu_per_gpu"):
            gpu["minVcpuCountPerGpu"] = int(c["min_vcpu_per_gpu"])
        body = {"name": name, "image": image, "gpu": gpu,
                "disk": int(o.get("disk_gb") or c.get("disk_gb", 50)), "ports": ["22/tcp"],
                # RunPod's runtime mounts the driver's NVENC/NVDEC and OptiX libraries only when the POD's env asks
                # (the image's own ENV is not read for it): without this, h264_nvenc failed with "Cannot load
                # libnvidia-encode.so.1" (2026-12-24, RTX A4000); with it the same image encoded
                "env": dict({"NVIDIA_DRIVER_CAPABILITIES": RUNPOD_DRIVER_CAPS}, **(c.get("env") or {}),
                            **(o.get("env") or {}), PUBLIC_KEY=pubkey)}
        if c.get("data_centers"):
            body["dataCenterIds"] = list(_as_list(c["data_centers"]))
        if not image.startswith("runpod/"):   # RunPod's own images start sshd with PUBLIC_KEY; others need help
            body["entrypoint"] = ["bash", "-c"]   # (an image's own ENTRYPOINT would get the command as args)
            g = guard(self.guard_s, RUNPOD_END)
            body["cmd"] = [RUNPOD_SSHD + (g + "; " if g else "") + "sleep infinity"]
        return body

    async def gpu_prices(self) -> dict[str, dict[str, float]]:
        """RunPod's on-demand price per GPU-hour by GPU type id and cloud ({id: {"SECURE": $, "COMMUNITY": $}}),
        from its GraphQL API (`gpuTypes`: securePrice, communityPrice). {} when it cannot be read."""
        try:
            d = await self._gql("query { gpuTypes { id securePrice communityPrice } }")
        except (RunnerError, OSError, asyncio.TimeoutError) as e:
            log.warning("%s: RunPod prices could not be read (%s); max_price_per_hour is checked against the "
                        "price of the pod once created", self.cfg.get("_name", "runpod"), str(e)[:200])
            return {}
        out = {}
        for g in d.get("gpuTypes") or []:
            p = {cl: float(g[k]) for cl, k in (("SECURE", "securePrice"), ("COMMUNITY", "communityPrice"))
                 if isinstance(g.get(k), (int, float)) and not isinstance(g.get(k), bool) and g[k] > 0}
            if g.get("id") and p:
                out[str(g["id"])] = p
        return out

    async def offers(self, gpus: int, opts=None) -> list[dict]:
        """The configured GPU types with RunPod's price (the cheaper of the allowed clouds) and stock now. The stock
        is RunPod's own estimate over all its data centers: a request may still find nothing (create tries)."""
        c, o = self.cfg, opts or {}
        d = await self._gql("query { gpuTypes { id memoryInGb securePrice communityPrice "
                            "lowestPrice(input: {gpuCount: %d}) { stockStatus } } }" % int(gpus))
        by = {str(g.get("id")): g for g in d.get("gpuTypes") or []}
        cap, out = float(c.get("max_price_per_hour") or 0), []
        clouds = [str(x).upper() for x in _as_list(c.get("cloud_type", "SECURE"))]
        for t in _types(c, o):
            g = by.get(t)
            if g is None:
                out.append({"gpu_type": t, "available": False, "usd_per_hour": None,
                            "note": "RunPod has no GPU type of this name"})
                continue
            prices = [float(g[k]) * gpus for cl, k in (("SECURE", "securePrice"), ("COMMUNITY", "communityPrice"))
                      if cl in clouds and g.get(k)]
            stock, vram = (g.get("lowestPrice") or {}).get("stockStatus"), g.get("memoryInGb")
            r = {"gpu_type": t, "available": bool(stock) and bool(prices), "vram_gb": vram,
                 "usd_per_hour": round(min(prices), 4) if prices else None, "compute_capability": market.card(t)[1],
                 "note": f"stock: {stock}" if stock else "RunPod shows no stock"}
            if o.get("min_vram_gb") and vram and vram < o["min_vram_gb"]:
                r.update(available=False, note=f"its {vram} GB of memory are too small for this image")
            elif cap and prices and min(prices) > cap + PRICE_EPS:
                r.update(available=False, note=f"above the price limit ${cap:.2f}/h")
            out.append(r)
        return out

    async def create(self, name, gpus, image, pubkey, pull_auth=None, opts=None):
        c, o = self.cfg, opts or {}   # opts: a named image's env / disk_gb (backend `images`), the lease's gpu_type
        types = _types(c, o)
        small = [t for t in types if o.get("min_vram_gb") and (market.card(t)[0] or 1e9) < o["min_vram_gb"]]
        types = [t for t in types if t not in small]
        cap = float(c.get("max_price_per_hour") or 0)
        prices = await self.gpu_prices() if cap else {}
        over = []
        reg = await self._registry_auth(*pull_auth) if pull_auth else None
        err = None
        # a pod takes one GPU type (v2): try each type in order, each in each cloud, until one has capacity
        for gpu_type in types:
            for cloud in _as_list(c.get("cloud_type", "SECURE")):   # e.g. [COMMUNITY, SECURE]: the next when one is out
                p = (prices.get(str(gpu_type)) or {}).get(str(cloud).upper())
                if cap and p is not None and p * gpus > cap + PRICE_EPS:   # never rent above the cap
                    over.append(f"{gpu_type} ({cloud}) ${p * gpus:.2f}/h")
                    continue
                body = dict(self._body(name, gpu_type, gpus, image, pubkey, o), cloud=cloud)
                if reg:
                    body["registry"] = reg
                try:
                    _, d = await self.req("POST", f"{self.API}/pods", body)
                    _rented(self, str(d["id"]), gpu_type)
                    return d["id"], float(d.get("cost") or d.get("costPerHr") or 0)
                except RunnerError as e:
                    if not _rp_no_capacity(str(e)):
                        raise
                    err = e
        filt = [f"{k} {v}" for k, v in (("host CUDA >=", _min_cuda(c, o)),
                                        ("host RAM GB >=", o.get("min_ram_gb") or c.get("min_ram_gb"))) if v]
        if over and err is None:
            raise NoCapacity(f"RunPod: no {gpus}x {' / '.join(types)} within "
                             f"max_price_per_hour ${cap:.2f}: {', '.join(over)}", types)
        if over:
            filt.append(f"above max_price_per_hour ${cap:.2f}: {', '.join(over)}")
        if small:
            filt.append(f"too small for this image: {', '.join(small)}")
        raise NoCapacity(f"RunPod has no {gpus}x {' / '.join(types or small)} available right now "
                         f"({' or '.join(_as_list(c.get('cloud_type', 'SECURE')))} cloud"
                         f"{'; ' + ', '.join(filt) if filt else ''})", types or small) from err

    async def _registry_auth(self, user, password) -> str:
        """RunPod pulls private images with a stored credential: create it once (named after its content)."""
        name = "gpulake-" + hashlib.sha256(f"{user}:{password}".encode()).hexdigest()[:12]
        _, d = await self.req("GET", f"{self.API}/registries")
        for a in (d or {}).get("registries") or []:
            if a.get("name") == name:
                return a["id"]
        _, d = await self.req("POST", f"{self.API}/registries", {"name": name, "username": user, "password": password})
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
        except (OSError, asyncio.TimeoutError) as e:   # REST host unreachable (seen: v1's host retired, NXDOMAIN):
            log.info("RunPod REST API unreachable (%s); using GraphQL", str(e)[:120])   # still give machines back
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
        st = (d or {}).get("status") or ""
        if code == 404 or not d or st == "TERMINATED":
            return {"state": "gone", "transport": None, "detail": "pod not found"}
        if st == "ERROR":
            return {"state": "gone", "transport": None, "detail": "pod is in ERROR"}
        direct = ((d.get("ssh") or {}).get("direct") or {})   # sshd on the pod's published 22/tcp (not the proxy:
        if st == "RUNNING" and direct.get("host") and direct.get("port"):   # no port forwards through it)
            return {"state": "running", "transport": Ssh(direct["host"], direct["port"], "root", self.cfg["_key"]),
                    "detail": ""}
        return {"state": "booting", "transport": None, "detail": st}

    async def terminate(self, mid):
        await self._rest_or_gql(lambda: self.req("DELETE", f"{self.API}/pods/{mid}"),
                                lambda: self._gql('mutation { podTerminate(input: {podId: "%s"}) }' % mid))

    async def exists(self, mid) -> bool:
        """the account still has it, in whatever state (a stopped pod bills its disk)"""
        code, d = await self._rest_or_gql(
            lambda: self.req("GET", f"{self.API}/pods/{mid}"),
            lambda: self._gql_pod(mid))
        return not (code == 404 or (isinstance(d, dict) and d.get("status") == "TERMINATED"))

    async def _gql_pod(self, mid):
        d = await self._gql('query { pod(input: {podId: "%s"}) { id } }' % mid)
        return (200, {"status": ""}) if d.get("pod") else (404, None)

    async def list(self, prefix):
        async def rest():
            ids, cursor = [], None
            for _ in range(100):   # paginated (up to 1000 per page)
                _, d = await self.req("GET", f"{self.API}/pods?limit=1000" + (f"&cursor={cursor}" if cursor else ""))
                if not isinstance(d, dict) or not isinstance(d.get("pods"), list):   # never read as "no machines"
                    raise RunnerError("RunPod's list of pods could not be read")
                ids += [p["id"] for p in d["pods"] if str(p.get("name", "")).startswith(prefix)]
                pg = (d or {}).get("pagination") or {}
                cursor = pg.get("nextCursor")
                if not pg.get("hasNextPage") or not cursor:
                    return ids
            return ids

        async def gql():
            pods = ((await self._gql("query { myself { pods { id name } } }")).get("myself") or {}).get("pods") or []
            return [p["id"] for p in pods if str(p.get("name", "")).startswith(prefix)]
        return await self._rest_or_gql(rest, gql)


def _rp_no_capacity(text: str) -> bool:
    t = text.lower()
    return any(x in t for x in ("no instances", "not available", "no available", "unavailable", "capacity",
                                "could not find", "no gpu", "not enough", "instances available", "no longer any"))


def _with_opts(cfg: dict, opts: dict | None) -> dict:
    """the config with a named image's env / disk_gb / host needs (backend `images`) and the lease's GPU types"""
    c = dict(cfg)
    if opts:
        c["env"] = dict(c.get("env") or {}, **(opts.get("env") or {}))
        for k in ("disk_gb", "min_disk_gb", "min_ram_gb", "min_vram_gb", "download_gb"):
            if opts.get(k):
                c[k] = opts[k]
        if _min_cuda(c, opts):
            c["min_cuda"] = _min_cuda(c, opts)
        c["avoid_hosts"] = opts.get("avoid_hosts") or ()
    c["gpu_type"] = _types(cfg, opts)
    return c


class Vast(_Http):
    """Vast.ai instances: rents the cheapest matching verified on-demand offer."""
    API = "https://console.vast.ai/api/v0"

    def __init__(self, cfg):
        super().__init__(cfg, "VAST_API_KEY")

    offers_exact = True   # offers() asks the same question as create(): none there means none can be rented

    async def _search(self, c: dict, gpus: int) -> list[dict]:
        """Vast.ai's rentable offers that meet every limit, cheapest first."""
        q = {"verified": {"eq": True}, "external": {"eq": False}, "rentable": {"eq": True}, "rented": {"eq": False},
             # a list: any of these cards ("eq" with a list matches nothing: every search came back empty)
             "gpu_name": {"in": c["gpu_type"]}, "num_gpus": {"eq": gpus},
             "disk_space": {"gte": int(c.get("min_disk_gb") or c.get("disk_gb", 50))}, "order": [["dph_total", "asc"]],
             "type": "on-demand", "limit": 100 if len(c["gpu_type"]) == 1 else 500}
        if c.get("max_price_per_hour"):
            q["dph_total"] = {"lte": float(c["max_price_per_hour"])}
        if c.get("min_cuda"):
            q["cuda_max_good"] = {"gte": float(c["min_cuda"])}
        if c.get("min_vram_gb"):   # (MB in the API; a 24 GB card lists 24564, 22 GB ones of the same name exist)
            q["gpu_ram"] = {"gte": float(c["min_vram_gb"]) * 1000}
        ram = c.get("min_ram_gb")
        if ram and not isinstance(ram, dict):   # host RAM (MB in the API; hosts list a little under the nominal size)
            q["cpu_ram"] = {"gte": float(ram) * 1000}
        if c.get("min_disk_bw"):   # MB/s: a model server reads tens of GB at start
            q["disk_bw"] = {"gte": float(c["min_disk_bw"])}
        if c.get("max_tb_cost") is not None:   # $/TB downloaded (some hosts charge $20-50/TB: $1-3 per 60 GB boot)
            q["inet_down_cost"] = {"lte": float(c["max_tb_cost"]) / 1024}
        rel, down = float(c.get("min_reliability", 0.97)), float(c.get("min_inet_down_mbps", 200))
        _, d = await self.req("POST", f"{self.API}/bundles/", q)
        # the cheapest offers are often unreliable hosts or slow links (the image is pulled at start)
        return [o for o in (d or {}).get("offers") or []
                if (o.get("reliability2") or o.get("reliability") or 0) >= rel and (o.get("inet_down") or 0) >= down
                and str(o.get("machine_id")) not in (c.get("avoid_hosts") or ())
                and not _excluded_country(o, c) and (not isinstance(ram, dict) or float(o.get("cpu_ram") or 0) >=
                                                     market.ram_need(ram, (o.get("gpu_ram") or 0) / 1024) * 1000)]

    async def offers(self, gpus: int, opts=None) -> list[dict]:
        """What Vast.ai has now for each GPU type, under the same limits a machine is rented with."""
        c = _with_opts(self.cfg, opts)
        found: dict[str, list[dict]] = {}
        for o in await self._search(c, gpus):
            found.setdefault(market.norm(o.get("gpu_name")), []).append(o)
        out = []
        for t in c["gpu_type"]:
            os_ = found.get(market.norm(t)) or []
            if not os_:
                out.append({"gpu_type": t, "available": False, "count": 0, "usd_per_hour": None,
                            "vram_gb": market.card(t)[0], "compute_capability": market.card(t)[1],
                            "note": "none on offer now within the limits"})
                continue
            best, prices = vast_rank(os_, c)[0], sorted(float(o.get("dph_total") or 0) for o in os_)
            cc = best.get("compute_cap")
            out.append({"gpu_type": t, "available": True, "count": len(os_),
                        "usd_per_hour": round(float(best.get("dph_total") or 0), 4),
                        "usd_typical": round(prices[len(prices) // 2], 4),
                        "once_usd": round(_download_cost(best, c), 2),
                        "vram_gb": round(best["gpu_ram"] / 1024) if best.get("gpu_ram") else market.card(t)[0],
                        "compute_capability": f"{int(cc) // 100}.{int(cc) % 100 // 10}" if cc else market.card(t)[1]})
        return out

    async def create(self, name, gpus, image, pubkey, pull_auth=None, opts=None):
        c = _with_opts(self.cfg, opts)
        chosen = bool((opts or {}).get("gpu_type"))   # a lease's choice is an order of preference; the config's
        types = " / ".join(c["gpu_type"])             # list is a set: the best price of all of them
        tried: set = set()
        r = None
        for search in range(2):   # listings go stale on a busy market: try many offers, then search again
            offers = [o for o in await self._search(c, gpus) if o["id"] not in tried]
            if not offers and search == 0:
                raise NoCapacity(f"Vast.ai has no rentable offer of {gpus}x {types} (reliability >= "
                                 f"{float(c.get('min_reliability', 0.97))}, download >= "
                                 f"{float(c.get('min_inet_down_mbps', 200)):.0f} Mbps{_vast_filters_text(c)}) right now",
                                 c["gpu_type"])
            if chosen:
                pick = []
                for t in c["gpu_type"]:
                    pick += vast_rank([o for o in offers if market.norm(o.get("gpu_name")) == market.norm(t)], c)[:6]
            else:
                pick = vast_rank(offers, c)[:10]
            res = await self._rent(pick, tried, name, image, pubkey, pull_auth, c)
            if isinstance(res, tuple):
                return res
            r = res or r
        raise NoCapacity(f"Vast.ai: none of the {len(tried)} best qualifying offers of {types} could be rented "
                         f"(last: {r})", c["gpu_type"])

    async def _rent(self, offers, tried, name, image, pubkey, pull_auth, c=None):
        c = c or self.cfg
        # Vast's .bashrc starts tmux at every login that finds one in the image, also for `ssh host COMMAND`: the command
        # never runs ("open terminal failed: not a terminal") and the machine looks unreachable until boot_timeout, at
        # full price (2026-12-28, astra-gpu-tools). This file is its opt-out; HOME may not be /root in an image.
        onstart = 'touch "$HOME/.no_auto_tmux" /root/.no_auto_tmux 2>/dev/null; true'
        if self.guard_s:
            onstart += "; " + guard(self.guard_s, VAST_END)
        if c.get("start_sshd"):   # images Vast's own ssh setup does not handle (seen: Ubuntu 24.04 CUDA images)
            onstart += ("; " + SSHD_INSTALL + f" && echo {shlex.quote(pubkey)} >> /root/.ssh/authorized_keys && "
                       "chmod 600 /root/.ssh/authorized_keys && (pgrep -x sshd >/dev/null || /usr/sbin/sshd)")
        env = {str(k): str(v) for k, v in (c.get("env") or {}).items()}   # (the CLI's -e KEY=VALUE)
        r, o = None, None
        for o in offers:   # an offer can be rented by someone else between the search and here: try the next
            tried.add(o["id"])
            try:
                disk = int(c.get("disk_gb", 50))
                if c.get("min_disk_gb") and o.get("disk_space"):      # a host with less room gives what it has
                    disk = max(int(c["min_disk_gb"]), min(disk, int(float(o["disk_space"]))))
                body = {"client_id": "me", "image": image, "disk": disk,
                        "label": name, "onstart": onstart, "env": env,
                        # direct SSH to the host's mapped 22/tcp as well as Vast's proxy: job endpoints (ssh -L)
                        # through the proxy moved 0.3-0.4 MB/s (a 1.6 MB PNG: +4-6 s per image, 2026-12-24)
                        "runtype": "ssh_direc ssh_proxy" if c.get("direct_ssh", True) else "ssh"}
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
        _rented(self, mid, str(o.get("gpu_name") or ""), o.get("machine_id"))
        try:
            await self.add_key(mid, pubkey)
        except Exception:   # it bills already, and the caller will never learn its id: give it back
            try:
                await self.terminate(mid)
            except Exception as e:
                log.warning("vast: machine %s, whose setup failed, could not be given back (%s): the next sweep "
                            "does it", mid, str(e)[:200])
            raise
        return mid, float(o.get("dph_total") or 0), _download_cost(o, c)

    async def add_key(self, mid, pubkey):
        """let us log in to this machine (asked again when a machine refuses our key: the first one can get lost)"""
        await self.req("POST", f"{self.API}/instances/{mid}/ssh/", {"ssh_key": pubkey})

    async def status(self, mid):
        code, d = await self.req("GET", f"{self.API}/instances/{mid}/?owner=me")
        i = (d or {}).get("instances") if code != 404 else None
        if not i:
            return {"state": "gone", "transport": None, "detail": "instance not found"}
        st = i.get("actual_status") or ""
        if st in ("exited", "offline") and i.get("intended_status") == "stopped":
            return {"state": "gone", "transport": None, "detail": st}
        direct = _vast_direct_ssh(i) if self.cfg.get("direct_ssh", True) else None
        if st == "running" and direct:
            return {"state": "running", "transport": Ssh(direct[0], direct[1], "root", self.cfg["_key"]), "detail": ""}
        if st == "running" and i.get("ssh_host") and i.get("ssh_port"):
            return {"state": "running", "transport": Ssh(i["ssh_host"], i["ssh_port"], "root", self.cfg["_key"]),
                    "detail": ""}
        return {"state": "booting", "transport": None, "detail": st or i.get("status_msg") or ""}

    async def terminate(self, mid):
        code, d = await self.req("DELETE", f"{self.API}/instances/{mid}/", {})
        if code != 404 and isinstance(d, dict) and d.get("success") is False:   # HTTP 200, and yet refused
            raise RunnerError(f"Vast.ai did not destroy instance {mid}: {str(d.get('msg') or d.get('error'))[:200]}")

    async def exists(self, mid) -> bool:
        """the account still has it, in whatever state (a stopped instance bills its disk)"""
        code, d = await self.req("GET", f"{self.API}/instances/{mid}/?owner=me")
        if code == 404:
            return False
        if not isinstance(d, dict) or "instances" not in d:
            raise RunnerError(f"Vast.ai's answer about instance {mid} could not be read")
        return bool(d["instances"])

    async def list(self, prefix):
        _, d = await self.req("GET", f"{self.API}/instances/?owner=me")
        if not isinstance(d, dict) or not isinstance(d.get("instances"), list):   # never read as "no machines"
            raise RunnerError("Vast.ai's list of instances could not be read")
        return [str(i["id"]) for i in d["instances"] if str(i.get("label") or "").startswith(prefix)]


def _vast_direct_ssh(i: dict):
    """(public IP, host port) of an instance's 22/tcp when the host maps it (direct SSH), else None (proxy only)."""
    ip = str(i.get("public_ipaddr") or "").strip()
    m = ((i.get("ports") or {}).get("22/tcp") or [])
    port = next((p.get("HostPort") for p in m if isinstance(p, dict) and p.get("HostPort")), None)
    return (ip, int(port)) if ip and port and str(port).isdigit() else None


def _excluded_country(o: dict, c: dict) -> bool:
    """Hosts in countries to skip (default: mainland China, where huggingface.co and Docker Hub are unreachable)."""
    ex = {str(x).upper() for x in _as_list(c.get("exclude_countries", ["CN"]))}
    geo = str(o.get("geolocation") or "")
    return bool(ex) and geo.rsplit(",", 1)[-1].strip().upper() in ex


def _download_cost(o: dict, c: dict) -> float:
    """One-time $ for what the machine downloads (image + weights: `download_gb`) at the host's $/GB."""
    return float(o.get("inet_down_cost") or 0) * float(c.get("download_gb") or 0)


def vast_rank(offers: list[dict], c: dict) -> list[dict]:
    """Order Vast.ai offers by what a machine costs: the hourly price plus the host's download charge for
    `download_gb` spread over `rank_hours` (default 2); then prefer a fast link (>= `prefer_fast_mbps`, default
    2000) when it costs at most `prefer_fast_within` (default 15 %) more than the cheapest: a model server's boot
    is mostly its download, so a 4x faster link saves more minutes than it costs."""
    hours = max(float(c.get("rank_hours", 2)), 0.1)
    eff = {o["id"]: float(o.get("dph_total") or 0) + _download_cost(o, c) / hours for o in offers}
    ranked = sorted(offers, key=lambda o: eff[o["id"]])
    fast = float(c.get("prefer_fast_mbps", 2000) or 0)
    if not ranked or not fast:
        return ranked
    limit = eff[ranked[0]["id"]] * (1 + float(c.get("prefer_fast_within", 0.15)))
    pick = [o for o in ranked if (o.get("inet_down") or 0) >= fast and eff[o["id"]] <= limit]
    return pick + [o for o in ranked if o not in pick]


def _vast_filters_text(c: dict) -> str:
    parts = [f"{k} {c[k]}" for k in ("min_vram_gb", "min_ram_gb", "min_disk_bw", "max_tb_cost", "min_cuda", "max_price_per_hour")
             if c.get(k) is not None]
    ex = _as_list(c.get("exclude_countries", ["CN"]))
    if ex:
        parts.append("not in " + "/".join(map(str, ex)))
    return (", " + ", ".join(parts)) if parts else ""


# Lium's refusals of one node (or of the rent we asked it for): the next node may do. The codes are its API's own
LIUM_NEXT = ("node_", "executor_", "price_changed", "gpu_count_invalid", "gpu_split_not_allowed", "provider_banned",
             "own_rent_in_progress", "image_needs_newer_driver")
LIUM_ENDED = ("DELETING", "CREATION_FAILED", "BROKEN", "FAILED")     # not a machine (any more), and not charged


class Lium(_Http):
    """Lium pods: rents the cheapest matching node, billed by the second. Its API key never goes onto a machine: one
    whose coordinator went silent is removed by Lium itself, at a time that every keepalive moves further away."""
    API = "https://lium.io/api"
    offers_exact = True
    EXTEND_EVERY = 300.0

    def __init__(self, cfg):
        super().__init__(cfg, "LIUM_API_KEY")
        self._templates: dict[str, str] = {}    # content hash -> template id
        self._extended: dict[str, float] = {}   # pod -> when its removal was last moved

    def auth(self):
        return {"X-API-Key": self.key}

    def _result(self, status, text, method, url, ok):
        code = _lium_code(text) if status not in ok else ""
        if status in (402, 403) or (status == 404 and method == "POST"):   # (no credit is a 403 too: say what it said)
            raise RunnerError(f"{self.cfg['_name']}: {method} {url.split('?')[0]}: HTTP {status}: {code}: {text[:400]}")
        return super()._result(status, text, method, url, ok)

    # ---- what is on offer
    async def _search(self, c: dict, gpus: int) -> list[dict]:
        """The nodes that meet every limit, as offers with the names vast_rank uses."""
        names = {market.norm(t) for t in c["gpu_type"]}
        url = f"{self.API}/executors?view=summary&reliable_only=true&machine_names=" + \
            urllib.parse.quote(",".join(c["gpu_type"]))
        code, d = await self.req("GET", url)
        if not isinstance(d, list):
            raise RunnerError(f"{c['_name']}: Lium's list of nodes could not be read")
        return [o for o in (_lium_offer(n, gpus) for n in d) if o and market.norm(o["gpu_name"]) in names
                and self._fits(o, c)]

    @staticmethod
    def _fits(o: dict, c: dict) -> bool:
        cap, rel, vram = float(c.get("max_price_per_hour") or 0), float(c.get("min_reliability", 0.97)), o["vram_gb"]
        return ((o["tier"] in ("secure", "flex") or (o["tier"] == "spot" and bool(c.get("allow_spot"))))
                and (not cap or o["dph_total"] <= cap + PRICE_EPS)
                and (o["reliability"] is None or o["reliability"] >= rel)        # (None: a new node)
                and o["inet_down"] >= float(c.get("min_inet_down_mbps", 200))
                and (not c.get("min_cuda") or o["cuda"] >= float(c["min_cuda"]))
                and (not c.get("min_vram_gb") or vram + .9 >= float(c["min_vram_gb"]))
                and o["ram_gb"] >= .95 * market.ram_need(c.get("min_ram_gb"), vram)
                and o["disk_gb"] >= float(c.get("min_disk_gb") or c.get("disk_gb", 50))
                and o["id"] not in (c.get("avoid_hosts") or ())
                and o["country"] not in {str(x).upper() for x in _as_list(c.get("exclude_countries", ["CN"]))})

    async def offers(self, gpus: int, opts=None) -> list[dict]:
        """What Lium has now for each GPU type, under the same limits a machine is rented with."""
        c = _with_opts(self.cfg, opts)
        found: dict[str, list[dict]] = {}
        for o in await self._search(c, gpus):
            found.setdefault(market.norm(o["gpu_name"]), []).append(o)
        out = []
        for t in c["gpu_type"]:
            os_ = found.get(market.norm(t)) or []
            r = {"gpu_type": t, "available": bool(os_), "count": len(os_), "usd_per_hour": None,
                 "vram_gb": market.card(t)[0], "compute_capability": market.card(t)[1]}
            if os_:
                prices = sorted(o["dph_total"] for o in os_)
                best = vast_rank(os_, c)[0]
                r.update(usd_per_hour=round(best["dph_total"], 4), usd_typical=round(prices[len(prices) // 2], 4),
                         vram_gb=round(best["vram_gb"]))
            else:
                r["note"] = "none on offer now within the limits"
            out.append(r)
        return out

    # ---- renting
    async def _template(self, image, pubkey, pull_auth, c) -> str:
        """The id of our private template for this image (Lium starts pods from templates): made once, found again by
        its name, which says what is in it."""
        name, _, tag = image.partition("@")[0].rpartition(":") if ":" in image.rsplit("/", 1)[-1] else (image, "", "latest")
        start = (SSHD_INSTALL + f" && echo {json.dumps(pubkey)} >> /root/.ssh/authorized_keys && chmod 600 "
                 "/root/.ssh/authorized_keys && (pgrep -x sshd >/dev/null || /usr/sbin/sshd); exec sleep infinity")
        body = {"docker_image": name, "docker_image_tag": tag or "latest", "category": "DOCKER", "is_private": True,
                "docker_image_digest": image.partition("@")[2],
                # the image's own entrypoint would get the command as its arguments, and start its server; (Lium takes a
                # shell command in this form only)
                "entrypoint": "/usr/bin/env", "startup_commands": "bash -c " + shlex.quote(start), "internal_ports": [22],
                # its default, /root, would hide what an image keeps there
                "volumes": ["/lium-disk"], "environment": {str(k): str(v) for k, v in (c.get("env") or {}).items()}}
        if pull_auth:
            body["docker_credential_id"] = await self._credential(image, *pull_auth)
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
        if key not in self._templates:
            label = f"gpulake-{key}"
            _, d = await self.req("GET", f"{self.API}/templates")
            mine = next((t for t in d or [] if isinstance(t, dict) and t.get("name") == label and t.get("is_private")), None)
            if not mine:
                _, mine = await self.req("POST", f"{self.API}/templates", dict(body, name=label))
            if not (mine or {}).get("id"):
                raise RunnerError(f"{c['_name']}: Lium's answer about the template of {image} could not be read")
            self._templates[key] = str(mine["id"])
        return self._templates[key]

    async def _credential(self, image, user, password) -> str:
        first = image.split("/")[0]
        reg = first if "/" in image and ("." in first or ":" in first) else "docker.io"
        _, d = await self.req("GET", f"{self.API}/docker-credentials/")
        for a in d or []:
            if a.get("username") == user and (a.get("registry") or "docker.io") == reg:
                await self.req("PUT", f"{self.API}/docker-credentials/{a['id']}",      # (its password may have changed)
                               {"docker_username": user, "docker_password": password, "registry": reg})
                return a["id"]
        _, d = await self.req("POST", f"{self.API}/docker-credentials/",
                              {"docker_username": user, "docker_password": password, "registry": reg})
        return d["id"]

    async def create(self, name, gpus, image, pubkey, pull_auth=None, opts=None):
        c = _with_opts(self.cfg, opts)
        types, last = " / ".join(c["gpu_type"]), ""
        offers = await self._search(c, gpus)
        if (opts or {}).get("gpu_type"):          # a lease's choice is an order of preference
            pick = [o for t in c["gpu_type"] for o in
                    vast_rank([o for o in offers if market.norm(o["gpu_name"]) == market.norm(t)], c)[:5]]
        else:
            pick = vast_rank(offers, c)[:8]
        if not pick:
            raise NoCapacity(f"Lium has no {gpus}x {types} to rent within the limits right now", c["gpu_type"])
        template = await self._template(image, pubkey, pull_auth, c)
        for o in pick:
            body = {"pod_name": name, "template_id": template, "gpu_count": gpus, "user_public_key": pubkey,
                    "expected_price_per_gpu_hour": o["price_per_gpu"], "enable_jupyter": False,
                    "enable_backups": False, "enable_volume_encryption": False, "skip_add_agent_ssh_key": True,
                    "move_on_failed_start": False}      # (a node that fails is avoided here, and the next one chosen)
            if self.guard_s:                            # until the first keepalive sets the exact time
                body["termination_hours"] = max(1, -(-int(self.guard_s) // 3600))
            # one key per rent: asked again after an answer that never came, Lium returns the same pod, not a second
            idem = {"Idempotency-Key": uuid.uuid4().hex}
            for again in range(3):
                try:
                    _, r = await self.req("POST", f"{self.API}/executors/{o['id']}/rent", body, headers=idem)
                    break
                except (OSError, asyncio.TimeoutError):
                    if again == 2:
                        raise
                except RunnerError as e:
                    if "idempotency_in_progress" in str(e) and again < 2:
                        await asyncio.sleep(3)
                        continue
                    if not any(f": {x}" in str(e) or f'"{x}' in str(e) for x in LIUM_NEXT):
                        raise
                    r, last = None, str(e)[-250:]
                    break
            if r is None:
                continue
            mid = str((r or {}).get("pod_id") or (r or {}).get("id") or "") if isinstance(r, dict) else ""
            if not mid:
                mid = next(iter(await self.list(name)), "")
            if not mid:
                raise RunnerError(f"{c['_name']}: Lium took the rent of node {o['id']} and named no pod")
            _rented(self, mid, o["gpu_name"], o["id"])
            return mid, o["dph_total"]
        raise NoCapacity(f"Lium: none of the {len(pick)} best nodes of {types} could be rented (last: {last})",
                         c["gpu_type"])

    # ---- a pod's life
    async def status(self, mid):
        code, d = await self.req("GET", f"{self.API}/pods/{mid}")
        st = str((d or {}).get("status") or "") if isinstance(d, dict) else ""
        if code == 404 or st in LIUM_ENDED or st in ("STOPPED", "STOP_PENDING"):
            return {"state": "gone", "transport": None, "detail": f"pod {st or 'not found'}"}
        cmd = str((d or {}).get("ssh_connect_cmd") or "")             # "ssh root@1.2.3.4 -p 41201"
        who, port = re.search(r"([\w.-]+)@([\w.:-]+)", cmd), re.search(r"-p\s*(\d+)", cmd)
        if st == "RUNNING" and who:
            return {"state": "running", "detail": "",
                    "transport": Ssh(who[2], int(port[1]) if port else 22, who[1], self.cfg["_key"])}
        return {"state": "booting", "transport": None, "detail": str((d or {}).get("phase") or st)}

    async def extend(self, mid):
        """(keepalive) Lium removes the pod guard_s from now, unless this is called again before that"""
        now = time.monotonic()
        if not self.guard_s or now - self._extended.get(mid, -1e9) < self.EXTEND_EVERY:
            return
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + self.guard_s))
        await self.req("POST", f"{self.API}/pods/{mid}/schedule-removal", {"removal_scheduled_at": at})
        self._extended[mid] = now

    async def terminate(self, mid):
        await self.req("DELETE", f"{self.API}/pods/{mid}")
        self._extended.pop(mid, None)

    async def exists(self, mid) -> bool:
        """the account still has it (a pod being deleted is not charged: charging stops at the request)"""
        code, d = await self.req("GET", f"{self.API}/pods/{mid}")
        if code == 404:
            return False
        if not isinstance(d, dict) or not d.get("status"):
            raise RunnerError(f"Lium's answer about pod {mid} could not be read")
        return d["status"] != "DELETING"

    async def list(self, prefix):
        try:
            _, d = await self.req("GET", f"{self.API}/pods")
        except RunnerError as e:
            if "BALANCE_REQUIRED" in str(e):      # its answer to an account with no balance AND no pods
                return []
            raise
        if not isinstance(d, list):               # never read as "no machines"
            raise RunnerError("Lium's list of pods could not be read")
        return [str(p["id"]) for p in d if str(p.get("pod_name") or "").startswith(prefix)
                and p.get("status") != "DELETING"]


def _lium_code(text: str) -> str:
    """the error code in an answer of Lium's API ({"error": {"code"}}, {"detail": {"code"}}, {"code"})"""
    try:
        d = json.loads(text)
    except ValueError:
        return ""
    for x in (d, *((d.get("error"), d.get("detail")) if isinstance(d, dict) else ())):
        if isinstance(x, dict) and isinstance(x.get("code") or x.get("error_code"), str):
            return x.get("code") or x["error_code"]
    return ""


def _lium_offer(n: dict, gpus: int) -> dict | None:
    """a node of GET /executors as an offer of `gpus` of its GPUs; None when it cannot be rented like that"""
    s, total, free = n.get("specs") or {}, int(n.get("gpu_count") or 0), int(n.get("available_gpu_count") or 0)
    least = n.get("min_gpu_count_for_ssh_only_rental") or n.get("min_gpu_count_for_rental") or total   # (else: whole only)
    limit, stock = n.get("gpu_power_limit_w"), n.get("gpu_power_limit_default_w")
    if (not total or not least <= gpus <= free or not n.get("price_per_gpu") or n.get("scheduled_notice")
            or n.get("removal_at") or n.get("frequent_rent_failures") or n.get("disk_health_ok") is False
            or "GB10" in str(n.get("machine_name")) or s.get("machine_arch") == "aarch64"       # (our images are x86)
            or (limit and stock and limit < .6 * stock)):                                       # (a throttled card)
        return None
    share, gpu = gpus / total, s.get("gpu") or {}
    rel = n.get("node_reliability_pct")
    loc, ram = n.get("location") or {}, s.get("ram") or {}
    return {"id": str(n["id"]), "gpu_name": str(n.get("machine_name")), "price_per_gpu": float(n["price_per_gpu"]),
            "dph_total": float(n["price_per_gpu"]) * gpus, "tier": str(n.get("tier") or ""),
            "reliability": None if rel is None else float(rel) / 100,
            "inet_down": float(n.get("effective_download_speed_mbps") or 0), "cuda": float(n.get("max_cuda_version") or 0),
            "vram_gb": min((float(g.get("capacity") or 0) for g in gpu.get("details") or []), default=0) / 1024,
            "ram_gb": max(0.0, float(ram.get("total") or 0) - float(ram.get("pod_reserve") or 0)) / 2**20 * share,   # (kB)
            "disk_gb": float((s.get("hard_disk") or {}).get("free") or 0) / 2**20 * share,
            "country": str(loc.get("country_code") or "").upper()}


class DockerMachines:
    """Containers on this host standing in for rented machines: the remote path end to end, for free.
    `gpus`: local GPU indices the machines may use (empty: machines without GPUs, for tests)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.free_gpus = [str(g) for g in cfg.get("gpus") or []]

    async def _used(self, prefix):
        rc, out, _ = await sh("docker", "ps", "-a", "--filter", f"name={prefix}", "--format",
                              '{{.Label "gpulake.machine.gpus"}}')
        return {g for line in out.split() for g in line.split(",") if g}

    async def create(self, name, gpus, image, pubkey, pull_auth=None, opts=None):
        args = ["docker", "run", "-d", "--init", "--name", name, "--label", "gpulake.machine=1",
                "--shm-size", str(self.cfg.get("shm_size", "8g"))]
        for k, v in ((opts or {}).get("env") or {}).items():   # a named image's env and docker_args
            args += ["-e", f"{k}={v}"]
        args += list((opts or {}).get("docker_args") or [])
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
            args += ["--gpus", f'"device={",".join(pick)}"', "--label", f"gpulake.machine.gpus={','.join(pick)}"]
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
        ref = f"gpulake-env:{tag}"
        rc, _, err = await sh("docker", "commit", "--pause=false", mid, ref, timeout=1800)
        if rc != 0:
            raise RunnerError(f"docker commit failed: {err.strip()[-200:]}")
        return ref

    async def drop_snapshot(self, ref):
        await sh("docker", "rmi", ref)

    async def terminate(self, mid):
        await sh("docker", "rm", "-f", mid)

    async def endpoint(self, mid, port, hub, key):
        """The machine container's IP on its Docker network (a stand-in for tests: reachable from this host)."""
        rc, out, err = await sh("docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}",
                                mid)
        ip = (out.split() or [""])[0] if rc == 0 else ""
        if not ip:
            raise RunnerError(f"machine container {mid} has no IP address ({(err or out).strip()[-200:]})")
        return {"kind": "direct", "url": f"http://{bracket(ip)}:{port}"}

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
        cm = os.path.join(state_dir or os.path.expanduser("~/.gpulake"), "ssh")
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

    def control_argv(self, op: str, forward: str) -> list[str]:
        """Add (op "forward") or remove ("cancel") a local port forward on the shared connection (ControlMaster)."""
        return ["ssh", *self.opts, "-O", op, "-L", forward, self.target]

    async def control(self, op: str, forward: str) -> tuple[int, str, str]:
        return await sh(*self.control_argv(op, forward), timeout=60)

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
docker ps --no-trunc --filter label=gpulake.machine=1 --filter name=%s --format '{{.ID}} {{.Names}}'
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

    CACHE_REPO = "gpulake-cache"   # sandbox images copied here (by id) are tagged gpulake-cache:<id>, newest kept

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

    async def create(self, name, gpus, image, pubkey, pull_auth=None, slots=None, opts=None):
        """opts: a named image's docker_args (e.g. host weight directories mounted read-only) and env."""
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
        args = ["docker", "run", "-d", "--init", "--name", name, "--label", "gpulake.machine=1",
                "--label", f"gpulake.machine.gpus={dev}", "--gpus", f'"device={dev}"',   # quoted: "4,5" is one value
                "--shm-size", str(self.cfg.get("shm_size", "16g")), *map(str, self.cfg.get("docker_args") or []),
                *[f"--env={k}={v}" for k, v in ((opts or {}).get("env") or {}).items()],
                *map(str, (opts or {}).get("docker_args") or []),
                "--entrypoint", "sleep", image, "infinity"]
        await self._host(f"docker rm -f {shlex.quote(name)} >/dev/null 2>&1", timeout=60)   # a leftover of a crash
        rc, out, err = await self._host(" ".join(shlex.quote(a) for a in args), timeout=300)
        if rc != 0:
            raise RunnerError(f"docker run on {self.conn.target} failed: {(err or out).strip()[-300:]}")
        if self.cfg.get("usd_per_gpu_hour") is not None:
            return name, float(self.cfg["usd_per_gpu_hour"]) * len(phys)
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
        ref = f"gpulake-env:{tag}"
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

    async def endpoint(self, mid, port, hub, key):
        """An SSH local forward on the server's shared connection: bind:<free port> here -> the machine container's
        IP:port there (127.0.0.1:port for a container on the host network)."""
        rc, out, err = await self._host("docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}' "
                                        + shlex.quote(mid), timeout=60)
        if rc != 0:
            raise RunnerError(f"{self.conn.target}: cannot find machine {mid} ({(err or out).strip()[-200:]})")
        ip = (out.split() or ["127.0.0.1"])[0]
        rc, out, err = await self._host("true", timeout=60)   # the shared connection must be up to take a forward
        if rc != 0:
            raise RunnerError(f"{self.conn.target} is unreachable over SSH ({(err or out).strip()[-200:]})")
        for _ in range(3):
            lport = hub.free_port(key)
            fwd = f"{bracket(hub.bind)}:{lport}:{bracket(ip)}:{port}"
            rc, out, err = await self.conn.control("forward", fwd)
            if rc == 0:
                return {"kind": "ssh-mux", "url": hub.url(lport), "lport": lport, "forward": fwd}
            hub.forget(key)
        raise RunnerError(f"SSH port forward to {self.conn.target} failed: {(err or out).strip()[-200:]}")

    async def close_endpoint(self, rec, hub):
        if rec.get("forward"):
            await self.conn.control("cancel", rec["forward"])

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
        fin, fout = f"/tmp/.gpulake-in-{tag}", f"/tmp/.gpulake-out-{tag}"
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


PRICE_EPS = 1e-6   # $/hour: a price equal to max_price_per_hour is within it


def _quoted(prov, gpus: int, opts, note: str) -> list[dict]:
    """offers() of a provider that only has prices: whether a card is free is known when one is asked for"""
    cap, out = float(prov.cfg.get("max_price_per_hour") or 0), []
    price = dict(prov.quotes(gpus))
    for t in _types(prov.cfg, opts):
        p, (vram, cc) = price.get(t), market.card(t)
        r = {"gpu_type": t, "available": None, "usd_per_hour": p, "vram_gb": vram, "compute_capability": cc, "note": note}
        if cap and p is not None and p > cap + PRICE_EPS:
            r.update(available=False, note=f"above the price limit ${cap:.2f}/h")
        elif vram and vram < ((opts or {}).get("min_vram_gb") or 0):
            r.update(available=False, note=f"its {vram} GB of memory are too small for this image")
        out.append(r)
    return out


def over_cap_text(who: str, quotes, cap: float) -> str:
    return (f"{who}: no GPU type within max_price_per_hour ${cap:.2f}: "
            + ", ".join(f"{t} ${p:.2f}/h" for t, p in quotes if p is not None))


# list prices, $/GPU-hour, for spend accounting where the platform does not say (override with usd_per_hour)
MODAL_PRICES = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "A10": 1.10, "L40S": 1.95, "A100": 2.10, "A100-40GB": 2.10,
                "A100-80GB": 2.50, "H100": 3.95, "H200": 4.54, "B200": 6.25}


class Modal:
    """Modal Sandboxes. token_file: the `modal token set --token-id ... --token-secret ...` line, or
    "TOKEN_ID TOKEN_SECRET"; the credentials stay in memory (no profile is written).
    Job endpoints: the ports a lease declares are opened as tunnels when its sandbox is created: TLS (https URLs) by
    default, plain TCP (http://host:port) with `port_tls: false`."""
    declare_ports = True

    def __init__(self, cfg):
        import re as _re
        self.cfg = cfg
        text = open(os.path.expanduser(cfg.get("token_file", "~/.gpulake/modal"))).read()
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
                self._app = await modal.App.lookup.aio(self.cfg.get("app", "gpulake"), create_if_missing=True,
                                                       client=self._client)
        return modal, self._client, self._app

    def price(self, gpu_type, gpus):
        if self.cfg.get("usd_per_hour"):
            return float(self.cfg["usd_per_hour"])
        return MODAL_PRICES.get(str(gpu_type).split(":")[0].upper(), 0) * gpus

    def quotes(self, gpus: int) -> list[tuple[str, float | None]]:
        """(GPU type, $/hour for a machine of `gpus` GPUs, None: unknown) known before renting (list prices)"""
        return [(str(t), self.price(t, gpus) or None) for t in _as_list(self.cfg["gpu_type"])]

    async def offers(self, gpus: int, opts=None) -> list[dict]:
        return _quoted(self, gpus, opts, "list price; Modal does not say what is free")

    async def create(self, name, gpus, image, pubkey, pull_auth=None, ports=(), opts=None):
        """Modal queues a sandbox while no GPU of the type is free, without saying so: wait `create_wait` per
        type in `gpu_type` (a list: fallbacks, like RunPod's), then try the next. An abandoned request leaves
        no sandbox behind (checked live). ports: tunnelled into the sandbox (job endpoints). max_price_per_hour:
        GPU types whose list price (MODAL_PRICES, or usd_per_hour) is above it are not tried."""
        cap = float(self.cfg.get("max_price_per_hour") or 0)
        o = opts or {}
        quotes = [(t, self.price(t, gpus) or None) for t in _types(self.cfg, o)
                  if not o.get("min_vram_gb") or (market.card(t)[0] or 1e9) >= o["min_vram_gb"]]
        types = [t for t, p in quotes if not (cap and p is not None and p > cap + PRICE_EPS)]
        if not types:
            raise RunnerError(over_cap_text("Modal", quotes or self.quotes(gpus), cap))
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
        if ports:
            kw["encrypted_ports" if self.cfg.get("port_tls", True) else "unencrypted_ports"] = list(ports)
        if (opts or {}).get("env"):   # a named image's env (backend `images`); disk_gb does not apply on Modal
            kw["secrets"] = [modal.Secret.from_dict(dict(opts["env"]))]
        tried = []
        for t in types:
            try:
                sb = await asyncio.wait_for(modal.Sandbox.create.aio(
                    "sleep", "infinity", app=app, image=img, gpu=str(t) + (f":{gpus}" if gpus > 1 else ""),
                    client=client, timeout=int(parse_duration(self.cfg.get("max_lifetime", "24h"))),
                    tags={"gpulake": name}, **kw), wait)
            except asyncio.TimeoutError:
                tried.append(str(t))
                log.info("%s: no %s free on Modal within %.0fs", self.cfg.get("_name", "modal"), t, wait)
                continue
            _rented(self, sb.object_id, str(t))
            return sb.object_id, self.price(t, gpus)
        raise NoCapacity(f"Modal had no free {' / '.join(tried)} GPU within {wait:.0f}s each", tried)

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

    async def endpoint(self, mid, port, hub, key):
        """The tunnel Modal opened for this port when it created the sandbox."""
        modal, client, _ = await self._c()
        sb = await modal.Sandbox.from_id.aio(mid, client=client)
        tunnels = await sb.tunnels.aio(timeout=60)
        t = tunnels.get(port)
        if t is None:
            raise RunnerError(f"port {port} was not opened when this Modal sandbox was created (open: "
                              f"{sorted(tunnels) or 'none'}): declare it on the lease (ports)")
        if self.cfg.get("port_tls", True):
            return {"kind": "modal", "url": t.url}
        h, p = t.tcp_socket
        return {"kind": "modal", "url": f"http://{bracket(h)}:{p}"}

    async def list(self, prefix):
        modal, client, app = await self._c()
        out = []
        async for sb in modal.Sandbox.list.aio(app_id=app.app_id, client=client):
            if str((await sb.get_tags.aio()).get("gpulake", "")).startswith(prefix):
                out.append(sb.object_id)
        return out


class Daytona:
    """Daytona sandboxes with GPUs (gpu_type: one of the SDK's GpuType values, e.g. RTX-4090, L40S, H100).
    Only sandboxes labelled by this backend are ever listed or touched.
    Job endpoints: a signed preview URL per port (works without headers; valid `preview_ttl`, default 24h, and
    expired when the endpoint closes). Leases declare their ports, as on Modal."""
    declare_ports = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.key = open(os.path.expanduser(cfg.get("api_key_file", "~/.gpulake/daytona"))).read().strip()
        self._c = None

    async def client(self):
        import daytona
        if self._c is None:
            self._c = daytona.AsyncDaytona(daytona.DaytonaConfig(api_key=self.key))
        return daytona, self._c

    def quotes(self, gpus: int) -> list[tuple[str, float | None]]:
        """Daytona's price cannot be read: the rate the config states (usd_per_hour per GPU), None without one"""
        r = float(self.cfg.get("usd_per_hour", 0) or 0) * gpus
        return [(str(t), r or None) for t in _as_list(self.cfg["gpu_type"])]

    async def offers(self, gpus: int, opts=None) -> list[dict]:
        return _quoted(self, gpus, opts, "the price you stated; Daytona does not say what is free")

    async def create(self, name, gpus, image, pubkey, pull_auth=None, ports=(), opts=None):
        cap = float(self.cfg.get("max_price_per_hour") or 0)
        q = self.quotes(gpus)
        if cap and q[0][1] is not None and q[0][1] > cap + PRICE_EPS:
            raise RunnerError(over_cap_text("Daytona", q, cap))
        d, c = await self.client()   # (ports: Daytona opens a preview for any port on demand; see endpoint())
        o = opts or {}   # a named image's env / disk_gb (backend `images`)
        if pull_auth:
            raise RunnerError("Daytona pulls private images through registries configured in its dashboard; "
                              "pull credentials are not passed per sandbox")
        # GPU sandboxes must be ephemeral (deleted when stopped); no auto-stop: the backend gives it back itself
        common = dict(labels={"gpulake": name}, os_user=self.cfg.get("os_user", "root"), auto_stop_interval=0,
                      auto_delete_interval=0, ephemeral=True)
        if o.get("env"):
            common["env_vars"] = dict(o["env"])
        if image.startswith(self.SNAP):   # a sandbox's filesystem saved earlier (snapshot()), with its resources
            params = d.CreateSandboxFromSnapshotParams(snapshot=image[len(self.SNAP):], **common)
        else:
            res = d.Resources(gpu=gpus, gpu_type=d.GpuType(_types(self.cfg, o)[0]),
                              cpu=self.cfg.get("cpu"), memory=self.cfg.get("memory_gb"),
                              disk=o.get("disk_gb") or self.cfg.get("disk_gb"))
            params = d.CreateSandboxFromImageParams(image=image, resources=res, **common)
        sb = await c.create(params, timeout=parse_duration(self.cfg.get("boot_timeout", "15m")))
        _rented(self, sb.id, _types(self.cfg, o)[0])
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

    async def endpoint(self, mid, port, hub, key):
        d, c = await self.client()
        sb = await c.get(mid)
        s = await sb.create_signed_preview_url(port, expires_in_seconds=int(parse_duration(
            self.cfg.get("preview_ttl", "24h"))))
        return {"kind": "daytona", "url": s.url, "token": s.token}

    async def close_endpoint(self, rec, hub):
        d, c = await self.client()
        try:
            sb = await c.get(rec["machine"])
        except Exception:
            return   # the sandbox is gone, and its previews with it
        await sb.expire_signed_preview_url(rec["port"], rec["token"])

    async def list(self, prefix):
        d, c = await self.client()
        out = []
        async for sb in c.list():
            st = str(getattr(sb.state, "value", sb.state)).lower()
            if st not in ("destroyed", "destroying") and \
                    str((getattr(sb, "labels", None) or {}).get("gpulake", "")).startswith(prefix):
                out.append(sb.id)
        return out


PROVIDERS = {"runpod": RunPod, "vast": Vast, "lium": Lium, "docker": DockerMachines, "modal": Modal, "daytona": Daytona,
             "ssh": SshHost}


# Rented machines are reached over SSH, so the image needs sshd. Images often lack it, and task images may strip
# their package sources (so nothing can be installed at run time): add it in a thin layer before pushing, on this
# host, where a failure shows at once. Package sources are restored only for the install and removed again.
SSH_LAYER = r'''
FROM {base}
USER root
RUN set -e; if ! command -v sshd >/dev/null 2>&1 && ! [ -x /usr/sbin/sshd ]; then \
      command -v apt-get >/dev/null || {{ echo "gpulake: no sshd and no apt-get in this image" >&2; exit 1; }}; \
      . /etc/os-release; added=""; \
      if ! ls /etc/apt/sources.list.d/* >/dev/null 2>&1 && ! [ -s /etc/apt/sources.list ]; then \
        mkdir -p /etc/apt/sources.list.d; added=/etc/apt/sources.list.d/gpulake-tmp.list; \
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


# the account is out of money: nothing is broken, and it works again the moment the owner adds credit
NO_CREDIT = re.compile(r"insufficient[_ ](credit|balance|funds)|lacks credit|account_unfunded|BUDGET_EXCEEDED|not enough (credit|balance|funds)", re.I)
CREDIT_RETRY_S = 60.0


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
      repo: ghcr.io/me/gpulake-sandbox      # images are pushed as <repo>:<image id prefix>
      push_username: me                       # optional: else this host's own docker login is used
      push_password_file: ~/.gpulake/registry_push
      pull_username: me                       # what the provider uses to pull (a read-only token)
      pull_password_file: ~/.gpulake/registry_pull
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
            base = f"gpulake-sandbox-base:{image_id.split(':')[-1][:16]}"   # (FROM needs a name, not an id)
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
    ".claude", ".claude.json", ".codex", ".config/gpulake", ".gpulake.yaml", ".ssh", ".netrc", ".git-credentials",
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
    cost_once: float = 0.0        # one-time charges expected (Vast.ai: $/TB downloaded x the image's download_gb)
    error: str = ""
    synced: dict = field(default_factory=dict)   # cwd -> sha256 of the tree last copied there
    base: str = ""                # the image its environment builds on (image: sandbox: the sandbox's, by local id)
    env: str = ""                 # the saved environment it was started from (envs), if any
    used: bool = False            # a job ran on it (so its filesystem may be worth saving)
    ports: list = field(default_factory=list)    # ports opened when it was created (providers that declare_ports)
    image_name: str = ""          # the named image (backend `images`) it runs; "": the backend's default image
    gpu_type: str = ""            # the GPU type it was rented as (the provider's name for it)
    once_lease: int | None = None # the lease it was created for: that one is charged cost_once
    host: str = ""                # the provider's own id of the computer it runs on (Vast.ai machine_id), if known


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
    workspace: bool = True                     # False: no sandbox files copied either way (gpulake.files)
    outputs: list = field(default_factory=list)   # paths (relative to cwd) packed for download when it exits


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
        self.outputs_max_mb = 4096   # (runner.outputs_max_mb, set by build(); a backend may set its own)
        # On the sandbox's own image a workspace venv or node_modules works on the machine too (same paths, same
        # interpreter), so it is copied like any other file; on another image it would not run, so it is left out.
        same = cfg.get("image", "sandbox" if kind == "ssh" else "") == "sandbox"
        self.excludes = list(cfg.get("sync_exclude", ["__pycache__", "*.pyc"] if same else
                                     [".git", "__pycache__", "*.pyc", ".venv", "node_modules"]))
        # (a machine on a named image is on another image than the sandbox's)
        self.excludes_other = list(cfg.get("sync_exclude", [".git", "__pycache__", "*.pyc", ".venv", "node_modules"]))
        # named images a lease may ask for (`image: NAME`), instead of the default image above
        self.images = parse_images(cfg.get("images"), f"backend {name!r}", docker_args_ok=kind in ("ssh", "docker"))
        # what a GPU-hour costs leases on this backend (USD caps): set here, it is what leases are charged; else a
        # rented machine's own price (estimated until the machine exists), and nothing for an owned server
        self.usd_per_gpu_hour = None if cfg.get("usd_per_gpu_hour") is None else float(cfg["usd_per_gpu_hour"])
        # the most one rented machine may cost per hour (0: no cap). Each provider applies it when it picks what to
        # rent (Vast.ai offers, RunPod GPU types and clouds by RunPod's prices, Modal GPU types by list price,
        # Daytona's stated rate); a machine that still comes out dearer is given back at once (_boot)
        self.max_price = float(cfg.get("max_price_per_hour") or 0)
        self.rate_seen = 0.0   # $/GPU-hour of the last machine created (estimates before the next one exists)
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
        self.idle_usd: dict[str, float] = {}   # owner -> $ its machines cost while no lease held them (kept warm)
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
        g = parse_duration(cfg.get("self_destroy_after", "20m"))
        if g and hasattr(self.provider, "guard_s"):   # never shorter than a normal start may take
            self.provider.guard_s = g = max(g, self.boot_timeout + 300 + (
                parse_duration(cfg.get("setup_timeout", "15m")) if cfg.get("setup") else 0))
        self._alive_at, self._alive_task = 0.0, None
        self.zombies: set[str] = set()    # machines a terminate has not been confirmed for: retried until it is
        # what a machine given up was (price, GPU, owner), until its terminate is confirmed: the billing report
        # names a machine that still bills after it left self.machines (a zombie) in plain words
        self.gone: dict[str, dict] = {}
        self.listed: list[str] | None = None   # the provider's machines under our prefix at the last listing
        self.listed_at = 0.0
        self.list_error = ""
        self._sweep_lock = asyncio.Lock()     # forced sweeps (billing): one at a time per backend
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
        # GPU types that can be rented, one or several: what is on offer (market, by image and GPUs per machine), and
        # types that could not be had just now: type -> (tried again from, times in a row, why)
        self.types = [str(t) for t in _as_list(cfg["gpu_type"])] if cfg.get("gpu_type") and not self.owned else []
        self.market: dict[tuple, tuple[float, list | None, str]] = {}   # -> (when, offers or None: unreadable, error)
        self._looking: dict[tuple, asyncio.Task] = {}
        self.market_every = parse_duration(cfg.get("market_every", "60s"))
        self.out: dict[str, tuple[float, int, str]] = {}
        self.capacity_retry = parse_duration(cfg.get("capacity_retry", "1m"))
        self.on_market = None             # coordinator callback: what is on offer was read again
        # computers that did not work (refused our login, an old driver, too little memory, a server that would not
        # start there): not rented again for avoid_for. The cheapest offer stays the cheapest: without this the same
        # broken computer came back three times in a row (2026-12-29)
        self.avoid: dict[str, tuple[float, str]] = {}      # host -> (until, why)
        self.avoid_for = parse_duration(cfg.get("avoid_for", "12h"))
        self.troubles: list[dict] = []    # the last machines that failed, for the agents they were rented for
        self.login_timeout = parse_duration(cfg.get("login_timeout", "4m"))   # a login still refused after this: give up
        self.login_retry_key = parse_duration(cfg.get("login_retry_key", "1m"))
        self._load()

    # ------------------------------------------------------------------ GPU types and the market
    def types_of(self, image: str | None = "") -> list[str]:
        """the GPU types rented here for a named image: the backend's and the image's own (more_gpu_types)"""
        more = (self.images.get(image) or {}).get("more_gpu_types") if image and self.types else None
        # (the image's own first: a provider that tries one type after the other starts with the small, cheap cards)
        return [t for t in more or [] if market.norm(t) not in {market.norm(x) for x in self.types}] + self.types

    def types_for(self, want=None, image: str | None = "") -> list[str]:
        """the GPU types a lease asking for `want` may be rented here, in its order of preference"""
        return market.choose(self.types_of(image), want)

    def _opts(self, image: str) -> dict:
        spec = self.images.get(image) if image else None
        o = {k: spec[k] for k in ("docker_args", "env", "disk_gb", "min_disk_gb", "min_ram_gb", "min_vram_gb", "min_cuda",
                                 "download_gb")
             if spec and spec.get(k)}
        if spec and spec.get("more_gpu_types"):
            o["any_gpu_type"] = self.types_of(image)
        bad = sorted(h for h, (until, _) in self.avoid.items() if until > time.time())
        return dict(o, avoid_hosts=bad) if bad else o

    def avoid_host(self, m: Machine, why: str) -> bool:
        """this computer is not rented again for a while -> True when the provider tells computers apart (else the
        next one may be the same: the caller backs off instead)"""
        if not m.host:
            return False
        now = time.time()
        self.avoid = {h: v for h, v in self.avoid.items() if v[0] > now}
        self.avoid[m.host] = (now + self.avoid_for, why[:200])
        self.market.clear()               # (what is on offer includes it)
        log.warning("%s: computer %s (machine %s) is not rented again for %.0f h: %s", self.name, m.host, m.id,
                    self.avoid_for / 3600, why[:200])
        return True

    def trouble(self, m: Machine, lease: int | None, why: str):
        """a machine failed: kept for the agent it was rented for (GET /v1/status `machine_errors`), which otherwise only
        sees that its lease takes long"""
        now = time.time()
        rented = not m.id.startswith("pending-")
        self.troubles = self.troubles[-49:] + [{
            "t": round(now, 1), "owner": m.owner, "lease_id": f"L{lease}" if lease else None, "backend": self.name,
            "machine": m.id if rented else None, "gpu_type": m.gpu_type or None, "error": why[-1500:],
            "minutes": round((now - m.created) / 60, 1) if rented and m.created else 0,
            "avoided": m.host in self.avoid if m.host else False}]

    def machine_bad(self, l: dict, why: str) -> bool:
        """the lease's holder says that its program cannot run on this machine: it is given back when the lease ends
        (never kept warm for the next lease) and its computer avoided"""
        for m in self.machines.values():
            if m.lease == l["id"] and m.state in ("ready", "booting") and not self.owned:
                m.state, m.error = "failed", why
                self.avoid_host(m, why)
                self._save()
                return True
        return False

    async def look(self, image: str = "", gpus: int = 1, max_age: float | None = None) -> list[dict] | None:
        """What the provider offers now for each configured GPU type, for a machine of `gpus` GPUs with this image
        (gpulake.market), at most max_age old; None when it cannot be read (or the provider has no such list)."""
        if self.owned or not self.types or not callable(getattr(self.provider, "offers", None)):
            return None
        key = (image or "", int(gpus))
        got = self.market.get(key)
        if got and time.time() - got[0] < (self.market_every if max_age is None else max_age):
            return got[1]
        t = self._looking.get(key)
        if t is None:
            t = self._looking[key] = asyncio.get_running_loop().create_task(self._look(key))
            t.add_done_callback(lambda t: self._looking.pop(key, None))
        return await asyncio.shield(t)

    async def _look(self, key):
        rows, err = None, ""
        try:
            rows = await asyncio.wait_for(self.provider.offers(key[1], self._opts(key[0])), 30)
        except Exception as e:   # (the provider's API or its SDK: a list that cannot be read stops no lease)
            err = str(e) or type(e).__name__
            log.warning("%s: what is on offer could not be read (%s)", self.name, err[:200])
        self.market[key] = (time.time(), rows, err)
        if self.on_market:
            self.on_market()
        return rows

    def rentable(self, l: dict, uuid: str) -> bool:
        """Can this lease get a GPU here now: a machine up for it, or one of its GPU types to rent? False while all of
        them are sold out (looked again every market_every): the lease waits in the queue, nothing fails."""
        if self.owned or not self.types or self.ready_for(l, uuid):
            return True
        now = time.time()
        live = [t for t in self.types_for(l.get("want_gpu_type"), l.get("image")) if self.out.get(t, (0,))[0] <= now]
        if not live:
            return False
        if not getattr(self.provider, "offers_exact", False):
            return True
        key = (l.get("image") or "", int(l["gpus"]))
        got = self.market.get(key)
        if got is None or now - got[0] >= self.market_every:
            try:
                asyncio.get_running_loop().create_task(self.look(*key))
            except RuntimeError:
                return True
            return False   # (known in a second or two: on_market schedules again)
        return got[1] is None or any(r["available"] and r["gpu_type"] in live for r in got[1])

    def reading_prices(self, l: dict) -> bool:
        """Is what this lease would cost here still being read (started now if need be)? Every reading ends, also a
        failed one, with on_market."""
        if self.owned or not self.types or not callable(getattr(self.provider, "offers", None)):
            return False
        key = (l.get("image") or "", int(l["gpus"]))
        got = self.market.get(key)
        if got and time.time() - got[0] < self.market_every:
            return False
        try:
            asyncio.get_running_loop().create_task(self.look(*key))
        except RuntimeError:
            return False
        return True

    def price_now(self, l: dict) -> dict:
        """{rank, gpu_type, usd_per_hour} of the machine this lease would get here now. rank orders backends: an owned
        server first (it costs no rent), then known prices (with the one-time download charge spread over rank_hours,
        as vast_rank does), then unknown ones, then a backend that has none. A lease that names several GPU types gets
        its first one before a cheaper later one, as within a backend."""
        gpus, want = int(l["gpus"]), l.get("want_gpu_type")
        usd = self.rate_estimate(gpus, want, l.get("image") or "")[0]
        if self.owned or self.cfg.get("provider", self.name) == "docker":
            return {"rank": (0, 0, usd or 0.0), "gpu_type": None, "usd_per_hour": usd}
        now, types = time.time(), self.types_for(want, l.get("image"))
        got = self.market.get((l.get("image") or "", gpus))
        if not got or not got[1]:
            return {"rank": (2, 0, usd if usd is not None else math.inf), "gpu_type": None, "usd_per_hour": None}
        hours, best = max(float(self.cfg.get("rank_hours", 2)), 0.1), None
        ws = market.wanted(want) if want else []
        for r in got[1]:
            t, p = r["gpu_type"], r.get("usd_per_hour")
            if t not in types or r["available"] is False or self.out.get(t, (0,))[0] > now:
                continue
            eff = math.inf if p is None else p + float(r.get("once_usd") or 0) / hours
            # its place in the lease's own order, which may name cards that this backend does not have
            at = next((i for i, w in enumerate(ws) if market.norm(w) == market.norm(t)),
                      next((i for i, w in enumerate(ws) if market.matches(w, t)), len(ws)))
            x = {"rank": (1 if p is not None else 2, at, eff), "gpu_type": t, "usd_per_hour": p}
            if best is None or x["rank"] < best["rank"]:
                best = x
        return best or {"rank": (3, 0, math.inf), "gpu_type": None, "usd_per_hour": None}

    def sold_out(self, l: dict) -> str:
        """why rentable() is False, in the agent's terms"""
        types = self.types_for(l.get("want_gpu_type"), l.get("image"))
        got = self.market.get((l.get("image") or "", int(l["gpus"])))
        now = time.time()
        waits = [self.out[t] for t in types if self.out.get(t, (0,))[0] > now]
        others = [f"{r['gpu_type']} ${r['usd_per_hour']:.2f}/h" for r in (got[1] if got and got[1] else [])
                  if r["available"] and r["usd_per_hour"] is not None and r["gpu_type"] not in types]
        if not got and not waits:
            return "looking at what is on offer"
        when = min([w[0] for w in waits] or [(got[0] if got else now) + self.market_every])
        return (f"no {' / '.join(types)} to rent right now; tried again from {time.strftime('%H:%M:%S', time.gmtime(when))}"
                + (f" UTC; on offer instead: {', '.join(others[:4])}" if others else " UTC"))

    def record_out(self, types, why: str):
        """No machine of these types could be had: they are left alone for capacity_retry (doubling, up to 5 min);
        the backend's other types are not affected, and it does not count as a failure."""
        for t in types or self.types:
            n = self.out.get(t, (0, 0))[1] + 1
            self.out[t] = (time.time() + min(self.capacity_retry * 2 ** (n - 1), 300), n, why)
        self.market.clear()
        log.info("%s: no capacity (%s)", self.name, why[:300])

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
            os.system(f"ssh-keygen -q -t ed25519 -N '' -C gpulake-{self.name} -f {shlex.quote(key)}")
        self.pubkey = open(key + ".pub").read().strip()
        return key

    def _load(self):
        try:
            d = json.load(open(self.state_path))
        except (OSError, ValueError):
            return
        self.spent = d.get("spent", 0.0)
        self.idle_usd = {str(k): float(v) for k, v in (d.get("idle_usd") or {}).items()}
        self.gone = dict(d.get("gone") or {})     # also one being terminated when the coordinator died: try again
        self.zombies = set(d.get("zombies", [])) | set(self.gone)
        self.failures, self._failed_at = int(d.get("failures", 0)), float(d.get("failed_at", 0.0))
        self.last_error = d.get("last_error", "")
        if NO_CREDIT.search(self.last_error):
            self._last_kind = "credit"
        self.machines = {m["id"]: Machine(**m) for m in d.get("machines", [])}
        self.jobs = {int(j["id"]): RJob(**j) for j in d.get("jobs", [])}
        self.envs = d.get("envs", {})
        self.troubles = [x for x in d.get("troubles") or [] if isinstance(x, dict)][-50:]
        self.avoid = {h: (float(v[0]), str(v[1])) for h, v in (d.get("avoid") or {}).items()}
        self.rate_seen = float(d.get("rate_seen", 0.0) or 0.0)

    def _save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"spent": self.spent, "idle_usd": self.idle_usd, "machines": [asdict(m) for m in self.machines.values()],
                       "jobs": [asdict(j) for j in self.jobs.values()], "zombies": sorted(self.zombies),
                       "gone": self.gone,
                       "failures": self.failures, "failed_at": self._failed_at, "last_error": self.last_error,
                       "envs": self.envs, "rate_seen": self.rate_seen, "avoid": self.avoid, "troubles": self.troubles},
                      f, indent=1)
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------ dollars (gpulake.spend)
    def _market_price(self, gpus: int, types: list[str], image: str, ordered: bool) -> float | None:
        """what a machine will cost, from what was on offer in the last 10 min, with room for the price to move"""
        got = self.market.get((image or "", int(gpus)))
        if not got or not got[1] or time.time() - got[0] > 600:
            return None
        by = {r["gpu_type"]: r["usd_per_hour"] for r in got[1] if r["available"] and r["usd_per_hour"]}
        ps = [by[t] for t in types if t in by]
        if not ps:
            return None
        p = 1.25 * (ps[0] if ordered else min(ps))
        return round(min(p, self.max_price) if self.max_price else p, 4)

    def rate_estimate(self, gpus: int, gpu_type=None, image: str = "") -> tuple[float | None, str]:
        """($/hour for a lease of `gpus` GPUs here, where the number comes from) before its machine exists:
        usd_per_gpu_hour if set; an owned server's usd_per_hour; the provider's list price (Modal) or price cap
        (Vast max_price_per_hour, Daytona usd_per_hour per GPU); else the last machine's price; else (None, ...).
        gpu_type, image: what the lease asks for; what is on offer for it now comes before the price cap."""
        if self.usd_per_gpu_hour is not None:
            return self.usd_per_gpu_hour * gpus, "config"
        kind = self.cfg.get("provider", self.name)
        if self.owned or kind == "docker":
            return float(self.cfg.get("usd_per_hour", 0) or 0), "config"
        if hasattr(self.provider, "price") and self.cfg.get("gpu_type"):
            p = self.provider.price((self.types_for(gpu_type, image) or self.types)[0], gpus)
            if p:
                return float(p), "estimate"
        if kind == "daytona" and self.cfg.get("usd_per_hour"):
            return float(self.cfg["usd_per_hour"]) * gpus, "estimate"
        p = self._market_price(gpus, self.types_for(gpu_type, image), image, bool(gpu_type))
        if p:
            return p, "estimate"
        if self.max_price:
            return self.max_price, "estimate"   # (the most a rented machine may cost)
        if self.rate_seen:
            return self.rate_seen * gpus, "estimate"
        return None, "unknown until a machine has started"

    def price_block(self, gpus: int = 1) -> str | None:
        """Why no machine of `gpus` GPUs can be had within max_price_per_hour, from the prices known before renting
        (Modal's list prices, Daytona's stated rate); None: some may (or they are only known when renting)."""
        quotes = getattr(self.provider, "quotes", None)
        if not self.max_price or self.owned or not callable(quotes):
            return None
        q = quotes(gpus)
        if q and all(p is not None and p > self.max_price + PRICE_EPS for _, p in q):
            return over_cap_text(self.name, q, self.max_price)
        return None

    def lease_rate(self, l: dict) -> tuple[float | None, str]:
        """A granted lease's $/hour: usd_per_gpu_hour if set, else its machine's price (apportioned per GPU), else
        the estimate."""
        n = len(l.get("gpu_uuids") or []) or l["gpus"]
        if self.usd_per_gpu_hour is not None:
            return self.usd_per_gpu_hour * n, "config"
        m = next((m for m in self.machines.values() if m.lease == l["id"]), None)
        if m is not None and not m.id.startswith("pending-") and m.state != "failed":
            return m.cost_per_hr * n / max(len(m.slots), 1), "machine"
        return self.rate_estimate(n, l.get("want_gpu_type"), l.get("image") or "")

    def lease_once(self, l: dict) -> float | None:
        """the one-time charge of the machine that was rented for this lease (None: no such machine, or not yet)"""
        if self.usd_per_gpu_hour is not None:
            return None
        m = next((m for m in self.machines.values() if m.once_lease == l["id"]), None)
        return m.cost_once if m is not None else None

    def spend(self, now=None) -> float:
        now = now or time.time()
        return self.spent + sum(m.cost_per_hr * (now - m.created) / 3600 + m.cost_once
                                for m in self.machines.values())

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
            on = next((m for m in self.machines.values() if s in m.slots), None)
            if len(self.types) > 1 and (on is None or on.state in ("booting", "failed")):
                st = {"name": on.gpu_type} if on is not None and on.gpu_type else {}   # (not the last machine's card)
            util, mem = self.util.get(s, (0, 0))
            # until a machine has been seen, the config says what it will be (gpu_name, compute_cap, memory_gib)
            out.append(GpuInfo(s, self.index_base + i,
                               st.get("name") or self.cfg.get("gpu_name") or
                               (market.label(self.types) if self.types
                                else f"({self.name}: model known once a machine starts)"),
                               mem if s in leased else 0,
                               st.get("mem_total") or int(float(self.cfg.get("memory_gib", 0)) * 1024),
                               util if s in leased else 0,
                               compute_cap=st.get("cc") or str(self.cfg.get("compute_cap", "")),
                               max_sm_clock_mhz=st.get("clk") or 0, types=list(self.types)))
        return out

    # typical time from rent to reachable, seen live (for the agent's expectations)
    BOOT_TYPICAL = {"runpod": "30-90 s", "vast": "1-3 min", "lium": "2-5 min", "modal": "a few seconds to 2 min", "daytona": "about 1 min",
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
        rj = self.jobs.get(job_id)
        m = self.machines.get(rj.machine) if rj else None
        img = self._image_text(m)
        have = self.tools_of()
        return (f"exit 127 (command not found) on the {self.name} machine, which runs {img}: "
                f"{os.path.basename(argv[0])} may not be there"
                + (f" (it has: {', '.join(have)})" if have else "")
                + ", or a file the command runs was not built yet. `--backend local` runs on this host.")

    def _image_text(self, m: Machine | None) -> str:
        if m is not None and m.image_name:
            return f"image {m.image}"
        return "your sandbox's image" if self.sandbox_image else f"image {self.image}"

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
        owner, img = f"{l['user']}/{l['agent']}", l.get("image") or ""
        return any(uuid in m.slots and m.lease is None and m.state == "warm" and m.owner == owner and
                   m.image_name == img and self._card_ok(m, l) for m in self.machines.values())

    def _card_ok(self, m: Machine, l: dict) -> bool:
        """is this machine's card one the lease asked for?"""
        want = l.get("want_gpu_type")
        if not want or not self.types:
            return True
        if m.gpu_type:
            return m.gpu_type in self.types_for(want, m.image_name) or any(market.matches(w, m.gpu_type) for w in market.wanted(want))
        st = self.gpu_static.get(m.slots[0], {}) if m.slots else {}
        return len(self.types) == 1 or any(market.matches(w, st.get("name"), st.get("cc") or "")
                                           for w in market.wanted(want))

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
            limit = self.boot_limit(m) / 60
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
        owner, img = f"{l['user']}/{l['agent']}", l.get("image") or ""
        for m in self.machines.values():
            if uuid in m.slots and m.lease is None and m.state in ("warm", "booting"):
                return 0 if m.owner == owner and m.image_name == img and self._card_ok(m, l) else 2
        return 1

    def cooldown(self) -> float:
        """How long the backend sits out after its latest failure: fail_cooldown, doubling with each consecutive
        failure, up to max_fail_cooldown. After it, one new machine is tried (and a success resets the count)."""
        if self._last_kind == "host":
            return 0
        if self._last_kind == "credit":       # no back-off that grows: the owner may add credit at any moment
            return min(CREDIT_RETRY_S, self.max_fail_cooldown)
        base = self.lost_cooldown if self._last_kind == "lost" else self.fail_cooldown
        return min(base * 2 ** max(self.failures - 1, 0), self.max_fail_cooldown) if self.failures else 0

    HOST_FAILS = 3

    def record_failure(self, why: str, kind: str = "start", host: bool = False):
        """host: one computer was bad and is avoided now, so the next one is another: no waiting before it, until
        HOST_FAILS in a row. kind "credit": the account is out of money, which counts as one failure however often"""
        self.failures = max(self.failures, 1) if kind == "credit" else self.failures + 1
        self._last_kind = "host" if host and self.failures < self.HOST_FAILS else kind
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
        price = self.price_block()
        return {"ok": not over and not price and time.time() >= until, "failures": self.failures,
                "last_error": self.last_error or None, "spend_limit_reached": over,
                **({"reason": price} if price else {}),
                "unavailable_until": until if self.failures and time.time() < until else None,
                "no_capacity": {t: {"until": u, "why": w} for t, (u, _, w) in self.out.items() if u > time.time()},
                "unterminated_machines": sorted(self.zombies)}

    def allocatable(self) -> bool:
        """False while no new machine can be had: spend limit reached, every price known above max_price_per_hour,
        or cooling down after failures."""
        if self.spend_limit and self.spend() >= self.spend_limit:
            return False
        if self.price_block():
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
        self.trouble(m, lease, f"lost while it was running: {why}")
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
        # a provider that opens ports only at creation (Modal): the machine must have the lease's declared ports
        ports = sorted(json.loads(l["ports"])) if l.get("ports") and getattr(self.provider, "declare_ports", False) \
            else []
        img = l.get("image") or ""   # a warm machine is reused only on the same image (and with the declared ports)
        spec = self.images.get(img) if img else None   # (gone from the config: _boot fails the machine)
        for m in self.machines.values():
            if m.state == "warm" and sorted(m.slots) == want and m.owner == owner and set(ports) <= set(m.ports) \
                    and m.image_name == img and self._card_ok(m, l):
                self._idle_over(m)
                m.lease, m.state, m.idle_since = l["id"], "ready", None
                log.info("%s: L%d reuses warm machine %s", self.name, l["id"], m.id)
                self._save()
                return m
        for m in list(self.machines.values()):   # another agent's warm machine on these slots: gone
            if m.lease is None and set(m.slots) & set(want):
                self._terminate(m, "its GPUs went to another lease", keep_env=True)
        m = Machine(id=f"pending-L{l['id']}", slots=want, owner=owner, image=spec["image"] if spec else self.image,
                    lease=l["id"], created=time.time(), ports=ports, image_name=img)
        self.machines[m.id] = m
        t = self._ready[m.id] = asyncio.get_running_loop().create_task(self._boot(m, l))
        t.add_done_callback(lambda t: t.cancelled() or t.exception())   # failures surface at the job's start
        return m

    async def _boot(self, m: Machine, l: dict):
        try:
            if self.spend_limit and self.spend() >= self.spend_limit:
                raise RunnerError(f"{self.name}: spend limit ${self.spend_limit:.2f} reached "
                                  f"(spent ~${self.spend():.2f}); no new machines")
            why = self.price_block(len(m.slots))
            if why:
                raise RunnerError(why)
            name = f"{self.prefix}L{l['id']}"
            pull_auth = None
            spec = self.images.get(m.image_name) if m.image_name else None
            if m.image_name and spec is None:
                raise RunnerError(f"{self.name} no longer offers image {m.image_name!r} (images: "
                                  f"{', '.join(self.images) or 'none'})")
            if spec:   # a named image (backend `images`)
                m.image = m.base = spec["image"]
            elif self.sandbox_image:   # the sandbox's own image: push it where the provider can pull it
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
            if m.ports:
                kw["ports"] = list(m.ports)
            opts = self._opts(m.image_name)
            types = self.types_for(l.get("want_gpu_type"), m.image_name) or self.types
            live = [t for t in types if self.out.get(t, (0,))[0] <= time.time()] or types
            if opts.get("any_gpu_type") and not l.get("want_gpu_type"):
                opts["any_gpu_type"] = live      # (no choice: the best price of them)
            elif live != self.types:   # the lease's choice, without the types that were sold out a moment ago
                opts["gpu_type"] = live
            if opts:
                kw["opts"] = opts
            mid = None
            if env:   # the agent's saved environment; if it can't be had (expired, deleted), the plain image
                try:
                    mid, cost, *once = await asyncio.wait_for(
                        self.provider.create(name, len(m.slots), env["ref"], self.pubkey, pull_auth, **kw),
                        self.boot_timeout)
                    m.env = env["ref"]
                except NoCapacity:
                    raise
                except (RunnerError, OSError, asyncio.TimeoutError) as e:
                    log.warning("%s: starting from the saved environment %s failed (%s); using %s", self.name,
                                env["ref"], str(e)[:200], m.image)
                    await self._drop_env(m.owner)
            for attempt in range(0 if mid else 3):   # a transient API error (5xx, timeout) is retried; no capacity is not
                try:
                    mid, cost, *once = await asyncio.wait_for(
                        self.provider.create(name, len(m.slots), m.image, self.pubkey, pull_auth, **kw),
                        self.boot_timeout)
                    break
                except (RunnerError, OSError, asyncio.TimeoutError) as e:
                    if attempt == 2 or isinstance(e, NoCapacity) or not transient(e):
                        raise
                    log.info("%s: creating a machine failed (%s); retrying", self.name, str(e)[:200])
                    await asyncio.sleep(RETRY_DELAYS[attempt])
            if self.machines.get(m.id) is not m:   # dropped while it was being created
                log.info("%s: machine %s no longer needed; terminating", self.name, mid)
                await self._terminate_retry(mid)
                raise RunnerError("the lease ended before its machine started")
            if self.max_price and not self.owned and cost and cost > self.max_price + PRICE_EPS:
                # the provider's filter let it through (a price change, a price not readable before): never keep it
                self.spent += float(cost) * (time.time() - m.created) / 3600 + (float(once[0]) if once else 0.0)
                self._save()
                log.warning("%s: machine %s costs $%.3f/h, above max_price_per_hour $%.2f: giving it back",
                            self.name, mid, cost, self.max_price)
                await self._terminate_retry(mid)
                raise RunnerError(f"{self.name}: the machine it got ({mid}) costs ${cost:.2f}/h, above "
                                  f"max_price_per_hour ${self.max_price:.2f}: given back at once")
            self.machines.pop(m.id, None)
            self._ready[mid] = self._ready.pop(m.id, None)
            m.id, m.cost_per_hr, m.created = mid, cost, time.time()
            m.gpu_type = getattr(self.provider, "rented", {}).pop(mid, "") or (live[0] if len(live) == 1 else "")
            m.host = getattr(self.provider, "hosts", {}).pop(mid, "")
            for t in ([m.gpu_type] if m.gpu_type else live):
                self.out.pop(t, None)
            m.cost_once = float(once[0]) if once else 0.0
            m.once_lease = l["id"]
            if cost and self.usd_per_gpu_hour is None:
                self.rate_seen = cost / max(len(m.slots), 1)
            self.machines[mid] = m
            self._save()
            log.info("%s: L%d: created machine %s (%s, $%.2f/h)", self.name, l["id"], mid,
                     m.gpu_type or "GPU type not known yet", cost)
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
            if m.id.startswith("pending-") and not isinstance(e, NoCapacity):
                self._reconciled = False   # it may have been created all the same (an answer that never came): look now
            if isinstance(e, NoCapacity):
                m.error = NO_CAPACITY + m.error
                self.record_out(e.types, str(e))
            elif not isinstance(e, asyncio.CancelledError) and "lease ended before" not in m.error:
                ours = "cannot be read here" in m.error       # (a file missing on this side is not the computer's fault)
                if NO_CREDIT.search(m.error):
                    self.record_failure(m.error, kind="credit")
                else:
                    self.record_failure(m.error, host=not ours and self.avoid_host(m, m.error))
                self.trouble(m, l["id"], m.error)
            log.warning("%s: machine for L%d failed: %s", self.name, l["id"], m.error)
            if not m.id.startswith("pending-") and m.id in self.machines:
                self._terminate(m, "failed to start")
            self._save()
            raise MachineUnavailable(m.error) from None

    def boot_limit(self, m: Machine) -> float:
        """seconds a machine may take to come up: the backend's boot_timeout, or its image's own when that is shorter"""
        own = (self.images.get(m.image_name) or {}).get("boot_timeout") if m.image_name else None
        return min(own, self.boot_timeout) if own else self.boot_timeout

    async def _wait_running(self, m: Machine) -> Transport:
        limit = self.boot_limit(m)
        deadline = time.monotonic() + limit
        detail, refused, keyed = "", None, 0.0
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
                if LOGIN_REFUSED in err:
                    # it is up and does not know our key: the key is sent again, and a computer that still refuses it
                    # is given up in minutes (it cost 15 min at full price, 2026-12-28), not at the boot timeout
                    now = time.monotonic()
                    refused = refused or now
                    if now - refused >= self.login_timeout:
                        raise RunnerError(f"{self.name} machine {m.id} refused our login for "
                                          f"{(now - refused) / 60:.0f} min ({detail})")
                    if now - max(refused, keyed) >= self.login_retry_key and hasattr(self.provider, "add_key"):
                        keyed = now
                        try:
                            await self.provider.add_key(m.id, self.pubkey)
                            log.info("%s: machine %s refuses our key: sent it again", self.name, m.id)
                        except RunnerError as e:
                            log.info("%s: machine %s: sending the key again: %s", self.name, m.id, str(e)[:200])
                else:
                    refused = None
            else:
                detail = s["detail"]
            await asyncio.sleep(self.boot_poll)   # providers rate-limit their APIs (RunPod: per minute and per hour)
        raise RunnerError(f"{self.name} machine {m.id} not reachable after {limit / 60:.0f} min "
                          f"({detail})")

    boot_poll = 15.0

    async def _ram_check(self, m: Machine, t: Transport):
        """the memory this machine may really use (its container's limit, not only the computer's) against what the
        image needs: a server that streams weights from host memory is killed (exit 137) after its whole download"""
        spec = (self.images.get(m.image_name) if m.image_name else None) or {}
        if self.owned or not (spec.get("min_ram_gb") or self.cfg.get("min_ram_gb")):
            return
        vram = next((g["mem_total"] / 1024 for g in (self.gpu_static.get(s) for s in m.slots) if g), None) \
            or market.card(m.gpu_type)[0]
        need = market.ram_need(spec.get("min_ram_gb") or self.cfg.get("min_ram_gb"), vram)
        rc, out, _ = await t.run("awk '/^MemTotal/{printf \"ram %.0f\\n\", $2 * 1024}' /proc/meminfo; for f in "
                                 "/sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do "
                                 "[ -r $f ] && echo ram $(cat $f); done; true", timeout=30)
        have = [float(x.split()[1]) / 1e9 for x in out.splitlines()
                if x.startswith("ram ") and x.split()[-1].isdigit()]
        if rc == 0 and have and need and min(have) < need * 0.9:      # (hosts show a little under the nominal size)
            raise RunnerError(f"machine {m.id}: it may use {min(have):.0f} GB of memory, this image needs {need:.0f} GB "
                              f"with this card")

    async def _setup(self, m: Machine, t: Transport):
        rc, out, err = await t.run(f"mkdir -p {WORK} && chmod 700 {WORK} && (nvidia-smi --query-gpu=name,"
                                   f"memory.total,compute_cap,clocks.max.sm --format=csv,noheader,nounits 2>/dev/null"
                                   f" || true)")
        if rc != 0:
            raise RunnerError(f"setting up {m.id} failed: {err.strip()}")
        await self._put_secrets(m, t)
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
        await self._ram_check(m, t)
        await self._cuda_check(m, t)
        await self._speed_check(m, t)
        if self.cfg.get("setup"):   # once per machine, e.g. tools the image lacks
            t0 = time.monotonic()
            rc, out, err = await t.run(self.cfg["setup"], timeout=parse_duration(self.cfg.get("setup_timeout", "15m")))
            if rc != 0:
                raise RunnerError(f"the machine setup command failed (rc {rc}): {(err or out).strip()[-400:]}")
            log.info("%s: setup of %s took %.0fs", self.name, m.id, time.monotonic() - t0)

    def _secret_targets(self, m: Machine) -> list[str]:
        spec = self.images.get(m.image_name) if m.image_name else None
        return sorted((spec or {}).get("secret_files") or {})

    async def _put_secrets(self, m: Machine, t: Transport):
        """A named image's `secret_files` (e.g. a Hugging Face token for gated weights), written into the machine
        through the transport's stdin: the value is never on a command line (ps, the provider's logs), in the
        machine's environment (`docker inspect`, the provider's console), in the config, the state file or a log.
        The file is 0600, owned by the user jobs run as (written as root and handed over where only root may
        create it). It is removed again before the machine's filesystem is saved (_save_env_then_terminate)."""
        spec = self.images.get(m.image_name) if m.image_name else None
        for target, src in sorted(((spec or {}).get("secret_files") or {}).items()):
            try:
                with open(src, "rb") as f:
                    data = f.read()
            except OSError as e:
                raise RunnerError(f"{self.name}: the secret file for {target} (image {m.image_name}) cannot be "
                                  f"read here: {e.strerror}") from None
            q = shlex.quote(target)
            put = (f"umask 077 && mkdir -p {shlex.quote(os.path.dirname(target))} && rm -f {q} && cat > {q} && "
                   f"chmod 600 {q}")
            rc, _, err = await t.run(put, stdin=data, timeout=60)
            root = getattr(self.provider, "root_transport", None)
            if rc not in (0, 255, -1) and root is not None:   # e.g. /run/secrets as a non-root image user
                urc, uid, _ = await t.run("id -u", timeout=30)
                if urc == 0 and uid.strip().isdigit():
                    rc, _, err = await root(m.id).run(put + f" && chown {uid.strip()} {q}", stdin=data, timeout=60)
            if rc != 0:
                raise RunnerError(f"putting the secret file {target} on {m.id} failed (rc {rc}): "
                                  f"{err.strip()[-200:]}")
            log.info("%s: machine %s: secret file %s put there (%d bytes)", self.name, m.id, target, len(data))

    async def _cuda_check(self, m: Machine, t: Transport):
        """nvidia-smi answering is not CUDA working: seen on a RunPod RTX 4090 host (2026-12-24), every CUDA
        program failed with `CUDA unknown error` (cuInit 999) although nvidia-smi listed the GPU. Initialize the
        driver API once (python3 + ctypes, when the image has python3) and fail the machine if it can't, so the
        lease gets another one instead of a job failing minutes later. Also create a context on device 0: a Vast L40S
        host (2026-12-24) passed cuInit but every context failed (cuDevicePrimaryCtxRetain 999, "device busy or
        unavailable"), so its server died after downloading 60 GB."""
        if not self.cfg.get("cuda_check", self.cfg.get("provider", self.name) in ("vast", "runpod", "lium")) or self.owned:
            return
        rc, out, _ = await t.run(IMAGE_ENV + "command -v python3 >/dev/null 2>&1 || { echo skip; exit 0; }; "
                                 "python3 -c 'import ctypes; c = ctypes.CDLL(\"libcuda.so.1\"); n = ctypes.c_int(0); "
                                 "r = c.cuInit(0); g = c.cuDeviceGetCount(ctypes.byref(n)) if r == 0 else -1; "
                                 "d = ctypes.c_int(0); x = ctypes.c_void_p(); "
                                 "k = (c.cuDeviceGet(ctypes.byref(d), 0) or c.cuDevicePrimaryCtxRetain(ctypes.byref(x), d)) "
                                 "if r == 0 and g == 0 and n.value else -1; "
                                 "v = ctypes.c_int(0); c.cuDriverGetVersion(ctypes.byref(v)); "
                                 "print(\"cuInit\", r, g, n.value, k, v.value)'", timeout=90)
        p = out.split()
        if rc == 0 and len(p) >= 4 and p[0] == "cuInit" and (p[1] != "0" or p[2] != "0" or p[3] == "0"):
            raise RunnerError(f"machine {m.id}: CUDA does not work there (cuInit {p[1]}, devices {p[3]}) although "
                              f"nvidia-smi sees the GPU: a bad host")
        if rc == 0 and len(p) >= 5 and p[0] == "cuInit" and p[4] != "0":
            raise RunnerError(f"machine {m.id}: CUDA cannot create a context there (cuDevicePrimaryCtxRetain {p[4]}) "
                              f"although cuInit works: a bad host")
        want = _min_cuda(self.cfg, self.images.get(m.image_name) if m.image_name else None)
        if rc == 0 and want and len(p) >= 6 and p[0] == "cuInit" and p[5].isdigit() and int(p[5]):
            v = int(p[5])                          # 12020 = CUDA 12.2
            if (v // 1000, v % 1000 // 10) < tuple(int(x) for x in f"{float(want):.1f}".split(".")):
                raise RunnerError(f"machine {m.id}: its NVIDIA driver is too old (CUDA {v // 1000}.{v % 1000 // 10}, "
                                  f"this image needs {float(want):.1f}): a bad host")

    SPEED_PROBE = ("import time, torch; a = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16); "
                   "b = a @ a; torch.cuda.synchronize(); n = 0; t = time.perf_counter()\n"
                   "while time.perf_counter() - t < 2.0:\n    b = a @ a; n += 1\n"
                   "torch.cuda.synchronize(); print('tflops', round(2 * 4096**3 * n / (time.perf_counter() - t) / 1e12, 1))")

    async def _speed_check(self, m: Machine, t: Transport):
        """`min_bf16_tflops`: refuse a board far slower than its model should be (seen 2026-12-24: a Vast.ai RTX 5090
        ran FLUX 8x slower than other 5090s: clocks or power locked by the host). A 2-3 s bf16 matmul loop with the
        image's torch; images without torch are not checked."""
        want = float(self.cfg.get("min_bf16_tflops") or 0)
        if not want or self.owned:
            return
        rc, out, _ = await t.run(IMAGE_ENV + "command -v python3 >/dev/null 2>&1 || { echo skip; exit 0; }; "
                                 f"python3 -c {shlex.quote(self.SPEED_PROBE)} 2>/dev/null || echo skip", timeout=120)
        p = out.split()
        if rc == 0 and len(p) >= 2 and p[-2] == "tflops":
            got = float(p[-1])
            log.info("%s: machine %s: %.0f bf16 TFLOPS", self.name, m.id, got)
            if got < want:
                raise RunnerError(f"machine {m.id}: {got:.0f} bf16 TFLOPS < min_bf16_tflops {want:.0f}: a throttled or "
                                  f"shared GPU")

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
                if m.state == "failed" or self.keep_warm <= 0 or l.get("give_back"):
                    self._terminate(m, "lease ended", keep_env=True)
                elif m.state == "ready":
                    m.state = "warm"
                self._save()

    def _idle_over(self, m: Machine, now: float | None = None):
        """a machine without a lease is reused or given up: what its waiting cost goes to its owner's account (a lease
        is charged only for its own time, so nobody saw this money)"""
        if m.lease is None and m.idle_since:
            self.idle_usd[m.owner] = round(self.idle_usd.get(m.owner, 0.0) + m.cost_per_hr
                                           * max(0.0, (now or time.time()) - m.idle_since) / 3600, 6)
            m.idle_since = None
            while len(self.idle_usd) > 500:
                self.idle_usd.pop(next(iter(self.idle_usd)))

    def idle_costs(self, now: float | None = None) -> dict[str, float]:
        """owner -> $ so far for machines kept while no lease held them, those waiting now included"""
        now, out = now or time.time(), dict(self.idle_usd)
        for m in self.machines.values():
            if m.lease is None and m.idle_since:
                out[m.owner] = out.get(m.owner, 0.0) + m.cost_per_hr * max(0.0, now - m.idle_since) / 3600
        return {k: round(v, 4) for k, v in out.items()}

    def _terminate(self, m: Machine, why: str, keep_env: bool = False):
        """keep_env: a healthy machine given back in the normal course: save its filesystem first (if the provider
        can), as the agent's environment for its next machine."""
        trees = {d: v for (mid, d), v in self._trees.items() if mid == m.id}
        for d in trees:
            self._trees.pop((m.id, d), None)
        save = (keep_env and self.reuse_env and m.used and m.state in ("ready", "warm") and
                callable(getattr(self.provider, "snapshot", None)) and not m.id.startswith("pending-"))
        self.machines.pop(m.id, None)
        if not m.id.startswith("pending-"):
            self.gone[m.id] = self._machine_info(m)
        transport = self._transport.pop(m.id, None)
        self._idle_over(m)
        self.spent += m.cost_per_hr * (time.time() - m.created) / 3600 + m.cost_once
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
            secrets = self._secret_targets(m)
            if t is not None:   # the jobs' scripts and logs are not part of an environment, nor its secret files
                rm = f"rm -rf {WORK}/j*" + "".join(f" {shlex.quote(x)}" for x in secrets)
                rc, _, err = await t.run(rm, timeout=60)
                root = getattr(self.provider, "root_transport", None)
                if rc != 0 and secrets and root is not None:   # (put there as root)
                    rc, _, err = await root(m.id).run(rm, timeout=60)
                if rc != 0 and secrets:
                    raise RunnerError(f"removing its secret files failed ({err.strip()[-120:]}): not saved")
            elif secrets:
                raise RunnerError("its secret files could not be removed (no connection): not saved")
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

    CONFIRM = (0.5, 1.5, 3.0, 5.0)   # s before each look whether a machine is really gone

    async def _really_gone(self, mid: str) -> bool:
        """An accepted terminate is a promise: ask the provider until it no longer has the machine. (A provider we
        cannot ask by id is trusted; the sweep's listing is its check.)"""
        exists = getattr(self.provider, "exists", None)
        if exists is None:
            return True
        for s in self.CONFIRM:
            await asyncio.sleep(s)
            try:
                if not await exists(mid):
                    return True
            except Exception as e:
                log.warning("%s: could not check that machine %s is gone (%s)", self.name, mid, str(e)[:200])
        return False

    def _is_gone(self, mid: str):
        self.gone.pop(mid, None)
        if self.listed and mid in self.listed:   # (seen before it ended: not an unknown machine until the next listing)
            self.listed = [x for x in self.listed if x != mid]
        if mid in self.zombies:
            self.zombies.discard(mid)
            log.info("%s: machine %s finally terminated", self.name, mid)
        self._save()

    async def _terminate_retry(self, mid: str, tries: int = 5) -> bool:
        """Terminate and see it gone: only then it is forgotten."""
        for k in range(tries):
            try:
                try:
                    await self.provider.terminate(mid)
                except Exception as e:
                    # already gone? (the status, not any "404" in the text: machine ids are numbers too)
                    if not re.search(r"\bHTTP 404\b|not found|no such|does not exist", str(e), re.I):
                        raise
                if not await self._really_gone(mid):
                    raise RunnerError("the provider accepted it, but still has the machine")
                self._is_gone(mid)
                log.info("%s: machine %s is gone", self.name, mid)
                return True
            except Exception as e:
                log.warning("%s: terminate %s failed (%s)%s", self.name, mid, e,
                            "; retrying" if k + 1 < tries else "")
                if k + 1 < tries:
                    await asyncio.sleep(10 * (k + 1))
        if mid not in self.zombies:   # keep trying from tick() (and after a restart): it may still be billing
            self.zombies.add(mid)
            self.gone.setdefault(mid, {})
            self._save()
            log.error("%s: could not terminate machine %s yet; it may still be billing: retrying every minute",
                      self.name, mid)
        return False

    async def shutdown(self):
        """The coordinator is stopping: give back every machine that no open lease holds (a warm machine is only a
        cache, and a job still ending on it is nobody's); one with a lease's job is kept, so a restarted coordinator
        can re-attach to the job."""
        busy = {j.machine for j in self.jobs.values()}
        for m in list(self.machines.values()):
            if m.lease is None or m.id not in busy:
                self._terminate(m, "coordinator stopping")
        if self._terminating:
            await asyncio.gather(*self._terminating, return_exceptions=True)

    async def give_back_all(self) -> list[str]:
        """Everything, now: nobody will be here to watch it (the app quits). -> machines not confirmed gone"""
        for m in list(self.machines.values()):
            self._terminate(m, "everything is given back")
        for mid in sorted(self.zombies):
            t = asyncio.get_running_loop().create_task(self._terminate_retry(mid, tries=2))
            self._terminating.add(t)
            t.add_done_callback(self._terminating.discard)
        if self._terminating:
            await asyncio.gather(*self._terminating, return_exceptions=True)
        for mid in await self.refresh_listing() or []:       # one whose creation was never answered
            if mid not in self.machines:
                await self._terminate_retry(mid, tries=2)
        return sorted(set(self.gone) | self.zombies)

    async def _keepalive(self):
        async def one(m):
            try:
                if hasattr(self.provider, "extend"):      # (the provider itself ends a machine nobody keeps alive)
                    return await self.provider.extend(m.id)
                await (await self.transport(m)).run(f"touch {ALIVE}", timeout=20)
            except Exception as e:
                log.debug("%s: keepalive of %s: %s", self.name, m.id, e)
        await asyncio.gather(*(one(m) for m in list(self.machines.values()) if m.state in ("ready", "warm")))

    # ------------------------------------------------------------------ billing (what costs money now)
    LIST_TIMEOUT = 60.0   # a provider listing in a forced sweep: never wait longer

    def gpu_name(self, m: Machine | None = None) -> str | None:
        """the machine's GPU model as it reported it, else the backend's configured GPU type"""
        if m is not None and m.gpu_type and m.state == "booting":
            return m.gpu_type.replace("_", " ")
        if m is not None:
            for s in m.slots:
                n = (self.gpu_static.get(s) or {}).get("name")
                if n:
                    return str(n)
            if m.gpu_type:
                return m.gpu_type.replace("_", " ")
        return market.label(self.types).replace("_", " ") if self.types else None

    def _machine_info(self, m: Machine) -> dict:
        return {"usd_per_hour": round(m.cost_per_hr, 4), "gpus": len(m.slots), "gpu_name": self.gpu_name(m),
                "owner": m.owner, "image": m.image_name or m.image, "since": m.created}

    def billing_view(self, now: float | None = None) -> dict:
        """Every machine of this backend that may cost money now: the ones it holds (leased, warm, booting, being
        created), the ones it gave up whose terminate is not confirmed (`unterminated`), and the provider's machines
        under our prefix at the last listing that it does not know (`orphans`: a create that timed out but happened,
        a crashed coordinator's). An owned server bills nothing (`billed: false`)."""
        now = now or time.time()
        kind = self.cfg.get("provider", self.name)
        rows = []
        for m in self.machines.values():
            pending = m.id.startswith("pending-")
            warm_until = (m.idle_since + self.keep_warm) if m.lease is None and m.idle_since else None
            rows.append(dict(self._machine_info(m), id=m.id, pending=pending, state=m.state,
                             lease=f"L{m.lease}" if m.lease is not None else None, idle_since=m.idle_since,
                             warm_until=warm_until, error=m.error or None,
                             cost_usd=round(m.cost_per_hr * max(0.0, now - m.created) / 3600 + m.cost_once, 4)
                             if not pending else 0.0))
        # (also one whose terminate is under way: it bills until the provider says it is gone)
        ending = (set(self.gone) | self.zombies) - set(self.machines)
        unterminated = [dict(self.gone.get(mid) or {}, id=mid) for mid in sorted(ending)]
        known = set(self.machines) | ending
        orphans = [{"id": mid} for mid in (self.listed or []) if mid not in known]
        billed = not self.owned
        rate = sum(r["usd_per_hour"] for r in rows if not r["pending"]) + \
            sum(float(u.get("usd_per_hour") or 0) for u in unterminated)
        return {"backend": self.name, "provider": kind, "owned": self.owned, "billed": billed,
                "keep_warm_s": self.keep_warm, "idle_usd": self.idle_costs(now), "machines": rows, "unterminated": unterminated, "orphans": orphans,
                "listed_at": self.listed_at or None, "list_error": self.list_error or None,
                "usd_per_hour": round(rate, 4) if billed else 0.0,
                "creating": any(r["pending"] for r in rows)}

    async def refresh_listing(self) -> list[str] | None:
        """the provider's machines under our prefix, now (bounded); None when the listing failed (list_error)"""
        try:
            listed = await asyncio.wait_for(self.provider.list(self.prefix), self.LIST_TIMEOUT)
        except Exception as e:
            self.list_error = str(e)[:300] or type(e).__name__
            log.warning("%s: listing machines failed: %s", self.name, self.list_error)
            return None
        self.listed, self.listed_at, self.list_error = [str(x) for x in listed], time.time(), ""
        return self.listed

    def _give_up(self, m: Machine, why: str) -> dict:
        """(synchronous: no other task can take the machine meanwhile) out of self.machines and its money counted,
        as _terminate does, but the terminate itself is left to the caller (one bounded try)"""
        for k in [k for k in self._trees if k[0] == m.id]:
            self._trees.pop(k, None)
        self.machines.pop(m.id, None)
        self._transport.pop(m.id, None)
        self._idle_over(m)
        self.spent += m.cost_per_hr * (time.time() - m.created) / 3600 + m.cost_once
        task = self._ready.pop(m.id, None)
        if task and not task.done():
            task.cancel()
        info = self.gone[m.id] = self._machine_info(m)
        self._save()
        log.info("%s: terminating machine %s now (%s)", self.name, m.id, why)
        return info

    async def sweep(self, idle_now: bool = False, owners=None, machines=None) -> dict:
        """A forced billing sweep, now (not at sweep_every): idle machines are given up (idle_now: every machine
        without a lease; owners: only those created for these "user/agent"s; machines: only those ids), unconfirmed terminates are tried
        again, the provider is listed and machines we do not know are terminated (unless a machine is being
        created right now: it would look like one; then they wait for the next sweep), and the provider is listed
        again to confirm. A machine with a lease is never touched. -> {backend, provider, terminated: [{id, why,
        usd_per_hour, ...}], remaining: [{id, why, ...}], listed: bool, error?}"""
        owners, only = set(owners or ()), set(machines or ())
        kind = self.cfg.get("provider", self.name)
        res = {"backend": self.name, "provider": kind, "terminated": [], "remaining": [], "listed": False}
        if self.owned:       # an owned server: nothing is billed; its containers are the backend's own business
            return res
        async with self._sweep_lock:
            busy = {j.machine for j in self.jobs.values()}
            todo: dict[str, tuple[dict, str]] = {}
            # 1. idle machines: picked and given up in one synchronous pass (a lease being granted now cannot take
            #    one of them half way: _machine_for runs between our awaits, never inside this loop)
            if idle_now or owners or only:
                for m in list(self.machines.values()):
                    if m.lease is not None or m.id.startswith("pending-") or m.id in busy:
                        continue
                    if m.state not in ("warm", "failed", "ready"):
                        continue
                    if not idle_now and m.owner not in owners and m.id not in only:
                        continue
                    why = ("idle: nothing is running" if idle_now else "turned off by the user" if m.id in only else
                           "idle: its film or agent ended")
                    todo[m.id] = (self._give_up(m, why), why)
            # 2. given up before, terminate not confirmed
            for mid in sorted(self.zombies):
                todo.setdefault(mid, (dict(self.gone.get(mid) or {}), "its earlier terminate was not confirmed"))
            # 3. machines the provider has under our prefix that we do not know
            creating = any(mid.startswith("pending-") for mid in self.machines)
            listed = await self.refresh_listing()
            creating = creating or any(mid.startswith("pending-") for mid in self.machines)
            if listed is None:
                res["error"] = f"listing the provider's machines failed: {self.list_error}"
            else:
                res["listed"] = True
                for mid in listed:
                    if mid in self.machines or mid in todo:
                        continue
                    if creating:
                        res["remaining"].append({"id": mid, "why": "not ours as far as we know, but a machine is "
                                                 "being created now: checked again at the next sweep"})
                        self._reconciled = False      # the tick sweeps again once nothing is being created
                        continue
                    log.info("%s: terminating orphaned machine %s", self.name, mid)
                    todo[mid] = ({}, "orphan: the provider has it, gpulake did not know it")
            # one bounded try each, side by side; a failure stays in zombies (tick() tries again every minute)
            ids = list(todo)
            oks = await asyncio.gather(*(self._terminate_retry(mid, tries=1) for mid in ids))
            done = [mid for mid, ok in zip(ids, oks) if ok]
            for mid, ok in zip(ids, oks):
                if not ok:
                    self.gone.setdefault(mid, dict(todo[mid][0]))
                    if mid not in self.zombies:
                        self.zombies.add(mid)
                        self._save()
            # 4. confirm: the provider must not list them any more (else: retried as zombies)
            if done and listed is not None:
                again = await self.refresh_listing()
                still = set(again or ()) & set(done)
                for mid in still:
                    self.gone.setdefault(mid, dict(todo[mid][0]))
                    self.zombies.add(mid)
                if still:
                    self._save()
                done = [mid for mid in done if mid not in still]
            for mid in done:
                res["terminated"].append(dict(todo[mid][0], id=mid, why=todo[mid][1]))
            # 5. what still costs money, and why
            for m in self.machines.values():
                if m.id.startswith("pending-"):
                    why = f"being created for lease L{m.lease}" if m.lease is not None else "being created"
                elif m.lease is not None:
                    why = f"in use by lease L{m.lease}"
                elif m.id in busy:
                    why = "a job still runs on it"
                else:
                    why = (f"kept warm for {m.owner}'s next lease until "
                           f"{time.strftime('%H:%M', time.localtime((m.idle_since or time.time()) + self.keep_warm))}")
                res["remaining"].append(dict(self._machine_info(m), id=m.id, state=m.state,
                                             lease=f"L{m.lease}" if m.lease is not None else None, why=why))
            for mid in sorted(self.zombies):
                res["remaining"].append(dict(self.gone.get(mid) or {}, id=mid,
                                             why="terminate failed or not confirmed yet: tried again every minute"))
        return res

    async def tick(self):
        now = time.time()
        if now - self._last_tick < 10:
            return
        self._last_tick = now
        if getattr(self.provider, "guard_s", 0) and now - self._alive_at >= 60 and \
                (self._alive_task is None or self._alive_task.done()):
            self._alive_at = now
            self._alive_task = asyncio.get_running_loop().create_task(self._keepalive())
        if self._reconciled and now >= self._next_sweep:
            self._reconciled = False   # periodically: a machine can leak (a create that timed out but happened)
        if not self._reconciled:
            self._next_sweep = now + self.sweep_every
            try:
                if any(mid.startswith("pending-") for mid in self.machines):
                    raise _Later()   # one being created now would look like an orphan: sweep later
                listed = await self.provider.list(self.prefix)
                self.listed, self.listed_at, self.list_error = list(listed), time.time(), ""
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
                self.list_error = str(e)[:300] or type(e).__name__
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

    def _excludes(self, m: Machine) -> list[str]:
        return self.excludes_other if m.image_name else self.excludes

    async def _sync_cwd(self, job_id, m: Machine, t: Transport, sb: Sandbox, cwd: str, snapshot: bool,
                        pretaken: bool):
        if snapshot and self.local is not None:   # the local snapshot image taken at submit time is not used here
            await self.local._drop_snapshot(job_id)
        if not (snapshot and os.path.exists(self.snap_path(job_id))):
            now = await list_tree(sb.id, cwd, self._excludes(m))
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
        if not self.sandbox_image or m.image_name:
            return (f"--snapshot: the machine runs {m.image}, not your sandbox's image, so only {cwd} was copied; "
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
            base = f"gpulake-env-base:{os.path.basename(d)}"   # (FROM needs a name, not an id)
            await sh("docker", "tag", sb.image, base)
            with open(os.path.join(d, "Dockerfile"), "w") as f:
                f.write(f"FROM {base}\nUSER root\nADD env.tar /\nCOPY del /tmp/.gpulake-del\n"
                        f"RUN cd / && xargs -0 rm -rf -- < /tmp/.gpulake-del; rm -f /tmp/.gpulake-del\n"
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
                    pretaken=False, sync=(), workspace=True, files=None, outputs=()) -> str:
        """workspace=False: a job without a workspace (a host token's, or asked for; sb may be None). Nothing of a
        sandbox is copied; `files` (a tar on this host) is unpacked in cwd, and `outputs` (paths relative to cwd)
        are packed into j<id>.outputs.tar here when the job exits."""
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
        snap_note, extra = None, []
        if workspace:
            await self._sync_cwd(job_id, m, t, sb, cwd, snapshot, pretaken)
            snap_note = await self._sync_rootfs(job_id, m, t, sb, cwd, pretaken) if snapshot else None
            extra = [x for x in sync if x != cwd and not x.startswith(cwd.rstrip("/") + "/")]
            for d in extra:   # e.g. a grader's /tests (up) and /logs/verifier (back): copied as they are now
                await self._upload_dir(job_id, sb, t, d)
        else:
            await self._put_files(m, t, cwd, files)
        self.snapshot_s[job_id] = time.monotonic() - t0
        spec = self.images.get(m.image_name) if m.image_name else None
        envs = "".join(f"export {k}={shlex.quote(v)}\n"   # (a named image's env last: a login shell lacks it)
                       for k, v in dict(remote_env(env, self.cfg.get("pass_env") or ()),
                                        **((spec or {}).get("env") or {})).items())
        j = f"{WORK}/j{job_id}"
        # umask 022 as for a job on this host (the launcher's 077 protects the env file only): files the job writes
        # are copied back with their modes, and e.g. a Harbor grader's reward must be readable by Harbor
        script = ((IMAGE_ENV_ALL if spec else IMAGE_ENV) +
                  f"umask 022\ncd {shlex.quote(cwd)} || exit 97\n. {j}.env\nrm -f {j}.env\n"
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
        self.jobs[job_id] = RJob(job_id, m.id, lease_id, cwd, sb.id if sb else "", user or "", int(out.strip()),
                                 extra, workspace=bool(workspace), outputs=list(outputs or []))
        self.ran.add(job_id)
        self._save()
        open(self.log_path(job_id), "wb").close()
        for ext in (".outputs.tar", ".outputs.json"):   # (a rerun's: from scratch)
            try:
                os.unlink(self._outputs_base(job_id) + ext)
            except OSError:
                pass
        where = f"your server {self.name}" if self.owned else f"a rented {self.name} machine"
        img = "in " + self._image_text(m)
        if not workspace:
            self.notes[job_id] = (f"runs on {where} {img}, in {cwd}, without a workspace: "
                                  + ("its uploaded files were put there" if files else "no files were copied there")
                                  + (f"; its outputs ({', '.join(outputs)}) are packed for download when it exits "
                                     f"(`gpurun outputs J{job_id}`)" if outputs else "")
                                  + "; nothing else is copied back")
        else:
            snap = ("; your sandbox's changes outside the workspace (installs, patched libraries) were applied "
                    "there too (--snapshot)" if snapshot and not snap_note else "")
            self.notes[job_id] = (f"runs on {where} {img}: {cwd} was copied there (what changed since the last "
                                  f"job), and the files the job creates or changes in it are copied back when it "
                                  f"exits{snap}; other paths and your localhost are not shared"
                                  + (f". {snap_note}" if snap_note else ""))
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
            # only the coordinator stopping cancels a watcher: the job goes on on its machine, and a restarted
            # coordinator re-attaches to it (the job stays in the state file; the coordinator is not told it ended)
            self._tasks.pop(job_id, None)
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
        if rj.workspace:
            for d in [rj.cwd] + list(rj.sync or []):
                await self._copy_back_dir(job_id, m, t, rj, d)
        if rj.outputs:
            await self._fetch_outputs(job_id, m, t, rj)

    # --------------------------------------------------------------- files and outputs (jobs without a workspace)
    def _outputs_base(self, job_id: int) -> str:
        return os.path.join(self.log_dir, f"j{job_id}.outputs")

    async def _put_files(self, m: Machine, t: Transport, cwd: str, files: str | None):
        """The job's working directory, with its uploaded files (a tar checked at upload) unpacked in it."""
        q = shlex.quote(cwd)
        if files:
            rc, _, err = await t.run(f"mkdir -p {q} && tar --no-same-owner -C {q} -xf -", stdin_file=files,
                                     timeout=1800)
        else:
            rc, _, err = await t.run(f"mkdir -p {q}", timeout=120)
        self._check_copy(m, rc, err, f"the job's files to {cwd}" if files else cwd)

    async def _fetch_outputs(self, job_id: int, m: Machine, t: Transport, rj: RJob):
        """Pack the job's outputs (paths relative to its cwd) into j<id>.outputs.tar here, up to outputs_max_mb;
        what happened goes to j<id>.outputs.json (the coordinator shows it). Never raises: the job's own result
        stands either way."""
        base = self._outputs_base(job_id)
        info: dict = {"paths": list(rj.outputs)}
        cap = int(float(self.cfg.get("outputs_max_mb", self.outputs_max_mb)) * 2**20)
        try:
            qs = " ".join(shlex.quote(p) for p in rj.outputs)
            rc, out, err = await t.run(f"cd {shlex.quote(rj.cwd)} || exit 3; for p in {qs}; do "
                                       f"if [ -e \"$p\" ]; then echo \"+$p\"; else echo \"-$p\"; fi; done", timeout=120)
            if rc != 0:
                raise RunnerError(f"the job's working directory {rj.cwd} is not there" if rc == 3 else
                                  (err or out).strip()[-300:] or f"rc {rc}")
            have = [x[1:] for x in out.splitlines() if x.startswith("+")]
            info["missing"] = [x[1:] for x in out.splitlines() if x.startswith("-")]
            if not have:
                info.update(state="none", note="none of the outputs exist in the job's working directory")
            else:
                qh = " ".join(shlex.quote(p) for p in have)
                rc, out, err = await t.run(f"cd {shlex.quote(rj.cwd)} && du -skc -- {qh} | tail -n 1", timeout=300)
                kb = out.split()[0] if rc == 0 and out.split() else ""
                if kb.isdigit() and int(kb) * 1024 > cap:
                    info.update(state="too_large", note=f"{int(kb) / 1024:.1f} MiB, over the {cap / 2**20:.1f} MiB "
                                                        f"outputs may have (runner.outputs_max_mb)")
                else:
                    tmp = base + ".tar.part"
                    rc, _, err = await t.run(f"cd {shlex.quote(rj.cwd)} && tar -cf - -- {qh}", stdout_file=tmp,
                                             timeout=3600)
                    size = os.path.getsize(tmp) if os.path.exists(tmp) else 0
                    if rc != 0 or size > cap:
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
                        raise RunnerError(f"{size / 2**20:.0f} MiB, over the limit" if rc == 0 else
                                          f"packing them failed: {err.strip()[-300:]}")
                    os.replace(tmp, base + ".tar")
                    info.update(state="ready", bytes=size)
                    log.info("%s: J%d: outputs %s (%.1f MiB) brought back", self.name, job_id, have, size / 2**20)
        except Exception as e:
            info.update(state="failed", note=f"collecting the outputs failed: {str(e)[-300:]}")
            log.warning("%s: J%d: %s", self.name, job_id, info["note"])
        if info.get("state") != "ready":
            with open(self.log_path(job_id), "a") as f:
                f.write(f"\n[gpulake] outputs: {info['state']}" + (f" ({info['note']})" if info.get("note") else "")
                        + (f"; missing: {', '.join(info['missing'])}" if info.get("missing") else "") + "\n")
        with open(base + ".json", "w") as f:
            json.dump(info, f)

    async def _copy_back_dir(self, job_id: int, m: Machine, t: Transport, rj, d: str):
        j = f"{WORK}/j{job_id}"
        path = os.path.join(self.log_dir, f"j{job_id}.down.tar")
        ex = " ".join(f"! -path {shlex.quote('*/' + e + '/*')} ! -name {shlex.quote(e)}" for e in self._excludes(m))
        rc, _, err = await t.run(f"cd {shlex.quote(d)} && find . -type f -newer {j}.start {ex} -print0 | "
                                 f"tar --null -T - -cf -", stdout_file=path, timeout=1800)
        try:
            size = os.path.getsize(path)
            if rc != 0 or size > self.sync_max:
                self._trees.pop((m.id, d), None)   # the machine's copy differs from the sandbox's: send it whole
                with open(self.log_path(job_id), "a") as f:
                    f.write(f"\n[gpulake] files the job wrote were NOT copied back to the sandbox: "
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

    # ------------------------------------------------------------------ endpoints
    async def expose(self, job_id: int, port: int, hub, sb=None) -> dict:
        """A URL for the job's port: the provider's own way (a Modal tunnel, a Daytona preview, an owned server's
        SSH forward, a docker machine's IP), else an `ssh -N -L` to 127.0.0.1:port on the machine (Vast, RunPod)."""
        rj = self.jobs.get(job_id)
        m = self.machines.get(rj.machine) if rj else None
        if m is None:
            raise RunnerError(f"the {self.name} machine of J{job_id} is gone")
        key = f"j{job_id}:{port}"
        if hasattr(self.provider, "endpoint"):
            rec = await self.provider.endpoint(m.id, port, hub, key)
        else:
            t = await self.transport(m)
            if not hasattr(t, "forward_argv"):
                raise RunnerError(f"backend {self.name} cannot expose ports")
            lport = await hub.ssh_forward(key, lambda lp: t.forward_argv(hub.bind, lp, "127.0.0.1", port))
            rec = {"kind": "ssh-proc", "key": key, "url": hub.url(lport), "lport": lport}
        return dict(rec, backend=self.name, machine=m.id, port=port)

    async def unexpose(self, job_id: int, rec: dict, hub):
        if hasattr(self.provider, "close_endpoint"):
            await self.provider.close_endpoint(rec, hub)

    async def reattach(self, job_id: int, name: str):
        if job_id in self.jobs:
            self._tasks[job_id] = asyncio.get_running_loop().create_task(self._wait(job_id))

    async def remove(self, name: str):
        jid = int(name.rsplit("/j", 1)[1])
        if jid in self.jobs and jid not in self._tasks:
            await self._kill(name, "KILL")
            self.jobs.pop(jid, None)
            self._save()
