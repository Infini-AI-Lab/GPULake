"""Docker job runner.

A job runs in a *sibling* container of the agent's sandbox:
  * same image as the sandbox            -> same toolchain / python env
  * --volumes-from <sandbox>             -> the agent's workspace volumes at the same paths
  * --network container:<sandbox>        -> shares the sandbox's network namespace, so a
                                            server started in a job is on the sandbox's localhost
  * --gpus device=<leased uuids>         -> only the leased GPUs exist in the job
Output goes to a log file that the API streams back to the client.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

_CID = re.compile(r"(?:docker-|/docker/)([0-9a-f]{64})")


GONE = "gone"  # attribute(): the process exited before it could be attributed (e.g. nvcc -arch=native's probe)


def container_of_pid(pid: int) -> str | None:
    """Docker container id a host process runs in (from its cgroup); None for a host process; GONE if the
    process no longer exists (NVML listed it, but it exited before we looked)."""
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            m = _CID.search(f.read())
    except FileNotFoundError:
        return GONE
    except OSError:
        return None
    return m.group(1) if m else None

log = logging.getLogger("gpucoord.runner")

JOB_PREFIX = "gpucoord-j"
DROP_ENV = {"GPU_COORD_TOKEN", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HOSTNAME", "PWD",
            "OLDPWD", "SHLVL", "_", "TERM", "SSH_AUTH_SOCK", "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"}


class RunnerError(Exception):
    pass


# docker run errors that mean the GPU (or its driver) is in a bad state, not that the job is wrong
GPU_START_ERRORS = ("nvidia-container-cli", "unknown device", "device error", "gpu is lost", "no cuda-capable",
                    "driver/library version mismatch", "failed to initialize nvml")


class MachineUnavailable(RunnerError):
    """The GPUs exist, but the machine behind them could not be had (a rented machine failed to start or is gone).
    A submitted job goes back to the queue rather than failing."""


class GpuFault(MachineUnavailable):
    """A local GPU could not be given to a job container (driver / device error): that GPU sits out for a while."""

    def __init__(self, gpu_uuids, msg):
        super().__init__(f"the GPU could not be used: {msg[-300:]}")
        self.gpu_uuids = list(gpu_uuids)


@dataclass
class Sandbox:
    id: str
    name: str
    image: str
    workdir: str
    user: str
    env: list[str]
    mounts: list[str] = field(default_factory=list)  # destinations
    ips: list[str] = field(default_factory=list)
    running: bool = True
    sec_args: list[str] = field(default_factory=list)  # sandbox's security settings, mirrored on jobs
    net_owner: str = ""  # container whose network namespace the sandbox uses (itself unless network_mode=container:X)

    def shared_path(self, path: str) -> bool:
        path = os.path.normpath(path)
        return any(path == m or path.startswith(m.rstrip("/") + "/") for m in self.mounts)


async def missing_in_container(container: str, cwd: str, paths: list[str]) -> list[str]:
    """Of these paths (relative to cwd), the ones that do not exist inside the container."""
    script = 'cd "$1" 2>/dev/null || exit 0; shift; for f; do [ -e "$f" ] || printf "%s\\n" "$f"; done'
    rc, out, _ = await sh("docker", "exec", container, "sh", "-c", script, "sh", cwd, *paths, timeout=20)
    return [x for x in out.splitlines() if x] if rc == 0 else []


async def sh(*args: str, timeout: float = 60) -> tuple[int, str, str]:
    p = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                                             stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill()
        await p.wait()
        return -1, "", f"timeout after {timeout}s: {' '.join(args[:3])}"
    return p.returncode, out.decode(errors="replace"), err.decode(errors="replace")


def _sandbox_from_inspect(c: dict) -> Sandbox:
    nets = (c.get("NetworkSettings") or {}).get("Networks") or {}
    cfg = c.get("Config") or {}
    hc = c.get("HostConfig") or {}
    sec = []
    for cap in hc.get("CapDrop") or []:
        sec += ["--cap-drop", cap]
    for cap in hc.get("CapAdd") or []:
        sec += ["--cap-add", cap]
    for o in hc.get("SecurityOpt") or []:
        sec += ["--security-opt", o]
    if hc.get("ReadonlyRootfs"):
        sec.append("--read-only")
    for path, opts in (hc.get("Tmpfs") or {}).items():
        sec += ["--tmpfs", f"{path}:{opts}" if opts else path]
    nm = hc.get("NetworkMode") or ""
    return Sandbox(
        net_owner=nm.split(":", 1)[1] if nm.startswith("container:") else c["Id"],
        id=c["Id"], name=c["Name"].lstrip("/"), image=c["Image"],
        workdir=cfg.get("WorkingDir") or "/", user=cfg.get("User") or "",
        env=cfg.get("Env") or [],
        mounts=[m["Destination"] for m in c.get("Mounts") or []],
        ips=[n["IPAddress"] for n in nets.values() if n.get("IPAddress")],
        running=bool((c.get("State") or {}).get("Running")),
        sec_args=sec,
    )


class DockerRunner:
    def __init__(self, rcfg: dict, log_dir: str, on_exit, instance: str = "gpucoord"):
        from .config import parse_duration
        # Several coordinators may share a Docker host: job containers are named and labelled per
        # instance so one never adopts or removes another's jobs.
        self.instance = instance
        self.cfg = rcfg
        self.log_dir = log_dir
        self.on_exit = on_exit  # on_exit(job_id, exit_code|None, error|None)
        self.stop_timeout = int(rcfg.get("stop_timeout", 30))
        self.attach_grace = parse_duration(rcfg.get("attach_grace", "15s"))
        self._ip_map: dict[str, str] = {}
        self._ip_map_t = 0.0
        self._tasks: dict[int, asyncio.Task] = {}
        self._followers: dict[int, asyncio.subprocess.Process] = {}
        self._cid_lease: dict[str, int | None] = {}  # container id -> our lease id (None: not one of our jobs)
        self.snapshot_s: dict[int, float] = {}         # job id -> seconds its sandbox snapshot took

    # ------------------------------------------------------------- GPU process attribution
    async def attribute(self, pids: list[int]) -> dict[int, int | None]:
        """pid -> id of the lease whose job container runs it; None for anything else (host processes,
        other users' containers, other coordinator instances); GONE for processes that already exited."""
        cids = {pid: container_of_pid(pid) for pid in pids}
        unknown = sorted({c for c in cids.values() if c and c != GONE and c not in self._cid_lease})
        if unknown:
            rc, out, _ = await sh("docker", "inspect", "--type", "container", "-f",
                                  '{{.Id}} {{index .Config.Labels "gpucoord.instance"}} '
                                  '{{index .Config.Labels "gpucoord.lease"}}', *unknown)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[1] == self.instance and parts[2].isdigit():
                    self._cid_lease[parts[0]] = int(parts[2])
            for c in unknown:
                self._cid_lease.setdefault(c, None)
            if len(self._cid_lease) > 4096:
                self._cid_lease.clear()
        return {pid: GONE if c == GONE else (self._cid_lease.get(c) if c else None) for pid, c in cids.items()}

    # ------------------------------------------------------------- sandboxes
    async def exists_in(self, sb: Sandbox, cwd: str, paths: list[str]) -> list[str]:
        return await missing_in_container(sb.id, cwd, paths)

    async def inspect(self, ref: str) -> Sandbox | None:
        rc, out, _ = await sh("docker", "inspect", "--type", "container", ref)
        if rc != 0:
            return None
        sb = _sandbox_from_inspect(json.loads(out)[0])
        if sb.net_owner != sb.id:  # e.g. Harbor's egress-control sidecar owns the network namespace
            owner = await self.inspect(sb.net_owner)
            if owner:
                sb.ips, sb.net_owner = owner.ips, owner.net_owner
        return sb

    async def container_by_ip(self, ip: str) -> str | None:
        if ip in self._ip_map:
            return self._ip_map[ip]
        if time.monotonic() - self._ip_map_t < 2:
            return None
        self._ip_map_t = time.monotonic()
        rc, out, _ = await sh("docker", "ps", "-q", "--no-trunc")
        ids = out.split()
        m = {}
        if rc == 0 and ids:
            rc, out, _ = await sh("docker", "inspect", "--type", "container", *ids)
            if rc == 0:
                for c in json.loads(out):
                    if ((c.get("Config") or {}).get("Labels") or {}).get("gpucoord.job"):
                        continue
                    sb = _sandbox_from_inspect(c)
                    for a in sb.ips:
                        m[a] = sb.name
        self._ip_map = m
        return m.get(ip)

    # ------------------------------------------------------------- jobs
    def log_path(self, job_id: int) -> str:
        return os.path.join(self.log_dir, f"j{job_id}.log")

    def following(self, job_id: int) -> bool:
        return job_id in self._tasks

    def snapshot_image(self, job_id: int) -> str:
        return f"{self.instance}-snapshot:j{job_id}"

    async def _snapshot(self, job_id: int, sb: Sandbox) -> str:
        """Commit the sandbox's current filesystem (not its volumes) as the job's image, so the job sees
        everything the agent changed outside the shared volumes: patched libraries, pip installs, ..."""
        img = self.snapshot_image(job_id)
        t0 = time.monotonic()
        rc, out, err = await sh("docker", "commit", "--pause=false",
                                "--change", f"LABEL gpucoord.snapshot={self.instance}",
                                "--change", f"LABEL gpucoord.snapshot.job={job_id}",
                                sb.id, img, timeout=float(self.cfg.get("snapshot_timeout", 1200)))
        if rc != 0:
            raise RunnerError("snapshot of the sandbox failed: " + (err.strip() or out.strip() or f"rc {rc}"))
        self.snapshot_s[job_id] = time.monotonic() - t0
        log.info("J%d: snapshot of %s took %.1fs", job_id, sb.name, self.snapshot_s[job_id])
        return img

    async def presnapshot(self, job_id: int, sb: Sandbox):
        """Snapshot now for a job that starts later (gpurun submit): it runs what the sandbox had at submit time."""
        await self._snapshot(job_id, sb)

    async def _image_exists(self, img: str) -> bool:
        rc, _, _ = await sh("docker", "image", "inspect", "-f", "{{.Id}}", img)
        return rc == 0

    async def drop_snapshot(self, job_id: int):
        await self._drop_snapshot(job_id)

    async def _drop_snapshot(self, job_id: int):
        await sh("docker", "image", "rm", "-f", self.snapshot_image(job_id))
        self.snapshot_s.pop(job_id, None)

    async def start(self, job_id: int, lease_id: int, gpu_uuids: list[str], sb: Sandbox,
                    argv: list[str], cwd: str, env: dict[str, str], user: str, snapshot: bool = False,
                    pretaken: bool = False) -> str:
        """pretaken: the snapshot was taken at submit time (presnapshot); if it is gone (e.g. pruned across
        a restart), a fresh one is taken now."""
        name = f"{self.instance}-j{job_id}"
        image = sb.image
        if snapshot:
            pre = self.snapshot_image(job_id)
            if pretaken and await self._image_exists(pre):
                self.snapshot_s.setdefault(job_id, 0.0)
                image = pre
            else:
                image = await self._snapshot(job_id, sb)
        env_path = os.path.join(self.log_dir, f"j{job_id}.env")
        fd = os.open(env_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            for k, v in env.items():
                if k in DROP_ENV or "\n" in v or "=" in k or not k:
                    continue
                f.write(f"{k}={v}\n")
        args = ["docker", "run", "-d", "--init", "--name", name,
                "--label", f"gpucoord.job={job_id}", "--label", f"gpucoord.lease={lease_id}",
                "--label", f"gpucoord.instance={self.instance}",
                "--label", f"gpucoord.sandbox={sb.name}",
                "--gpus", '"device=' + ",".join(gpu_uuids) + '"',
                "--volumes-from", sb.id, "--network", f"container:{sb.net_owner or sb.id}",
                "--shm-size", str(self.cfg.get("shm_size", "32g")),
                "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
                "--env-file", env_path, "-w", cwd]
        if user:
            args += ["--user", user]
        args += sb.sec_args
        args += list(self.cfg.get("extra_args") or [])
        args += ["--entrypoint", argv[0], image, *argv[1:]]
        rc, out, err = await sh(*args, timeout=120)
        try:
            os.unlink(env_path)
        except OSError:
            pass
        if rc != 0:
            await sh("docker", "rm", "-f", name)
            if snapshot:
                await self._drop_snapshot(job_id)
            msg = err.strip() or out.strip() or f"docker run failed ({rc})"
            if any(x in msg.lower() for x in GPU_START_ERRORS):   # the GPU, not the job: try other GPUs
                raise GpuFault(gpu_uuids, msg)
            raise RunnerError(msg)
        self._watch(job_id, name, fresh=True)
        return name

    def _watch(self, job_id: int, name: str, fresh: bool):
        self._tasks[job_id] = asyncio.create_task(self._wait(job_id, name, fresh))

    async def _wait(self, job_id: int, name: str, fresh: bool):
        code, error = None, None
        try:
            with open(self.log_path(job_id), "wb") as lf:
                fol = await asyncio.create_subprocess_exec("docker", "logs", "-f", name, stdout=lf, stderr=lf)
                self._followers[job_id] = fol
                p = await asyncio.create_subprocess_exec("docker", "wait", name, stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.PIPE)
                out, err = await p.communicate()
                try:
                    code = int(out.decode().strip())
                except ValueError:
                    error = (err.decode().strip() or "container vanished")
                try:
                    await asyncio.wait_for(fol.wait(), 15)
                except asyncio.TimeoutError:
                    fol.kill()
            await sh("docker", "rm", "-f", name)
            if job_id in self.snapshot_s or not fresh:  # (after a restart we don't know: try anyway)
                await self._drop_snapshot(job_id)
        except Exception as e:  # pragma: no cover - defensive
            log.exception("job %s watcher failed", job_id)
            error = str(e)
        finally:
            self._followers.pop(job_id, None)
            self._tasks.pop(job_id, None)
            self.on_exit(job_id, code, error)

    async def prune_snapshots(self, keep=()):
        """Remove snapshot images of jobs that no longer run (e.g. left over from a crash).
        keep: ids of queued jobs whose snapshot was taken at submit time."""
        rc, out, _ = await sh("docker", "image", "ls", "--filter", f"label=gpucoord.snapshot={self.instance}",
                              "--format", "{{.Repository}}:{{.Tag}}")
        for img in out.split():
            tag = img.rsplit(":j", 1)[-1]
            if tag.isdigit() and int(tag) not in self._tasks and int(tag) not in self.snapshot_s \
                    and int(tag) not in keep:
                await sh("docker", "image", "rm", "-f", img)

    def prune_logs(self, max_age_s: float = 7 * 86400):
        now = time.time()
        for f in os.listdir(self.log_dir):
            p = os.path.join(self.log_dir, f)
            try:
                if now - os.path.getmtime(p) > max_age_s:
                    os.unlink(p)
            except OSError:
                pass

    async def signal(self, name: str, sig: str):
        """Deliver sig to the job's main process (docker-init forwards it to the command)."""
        await sh("docker", "kill", "--signal", sig, name)

    async def stop(self, name: str):
        await sh("docker", "stop", "-t", str(self.stop_timeout), name, timeout=self.stop_timeout + 30)

    async def list_job_containers(self) -> dict[int, tuple[str, bool]]:
        rc, out, _ = await sh("docker", "ps", "-a", "--filter", "label=gpucoord.job",
                              "--filter", f"label=gpucoord.instance={self.instance}",
                              "--format", '{{.Names}}\t{{.Label "gpucoord.job"}}\t{{.State}}')
        res = {}
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == 3 and parts[1].isdigit():
                res[int(parts[1])] = (parts[0], parts[2] == "running")
        return res

    async def reattach(self, job_id: int, name: str):
        self._watch(job_id, name, fresh=False)

    async def remove(self, name: str):
        await sh("docker", "rm", "-f", name)


class FakeRunner:
    """In-memory runner for scheduler tests."""

    def __init__(self, on_exit=None):
        self.on_exit = on_exit
        self.running: dict[int, str] = {}
        self.stopped: list[str] = []
        self.signals: list[tuple[str, str]] = []
        self.stuck = False  # stop() does not kill the job (e.g. process stuck in the kernel)
        self.attach_grace = 15
        self.sandboxes: dict[str, Sandbox] = {}
        self.pid_lease: dict[int, int] = {}  # tests: GPU pid -> lease whose job runs it
        self.snapshots: list[int] = []        # jobs started from a sandbox snapshot
        self.presnapshots: list[int] = []     # snapshots taken at submit time
        self.dropped: list[int] = []          # snapshots dropped without a job start
        self.started: list[dict] = []         # every start() call
        self.fail_start: str | None = None    # tests: make start() fail with this message
        self.fail_once = False                 # tests: ... only the next start

    async def inspect(self, ref):
        return self.sandboxes.get(ref)

    async def container_by_ip(self, ip):
        for s in self.sandboxes.values():
            if ip in s.ips:
                return s.name
        return None

    def log_path(self, job_id):
        return f"/dev/null"

    def following(self, job_id):
        return job_id in self.running

    async def presnapshot(self, job_id, sb):
        self.presnapshots.append(job_id)

    async def drop_snapshot(self, job_id):
        self.dropped.append(job_id)

    async def start(self, job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user, snapshot=False, pretaken=False):
        name = f"{JOB_PREFIX}{job_id}"
        self.started.append({"job": job_id, "lease": lease_id, "gpus": list(gpu_uuids), "argv": argv, "cwd": cwd,
                             "env": env, "user": user, "snapshot": snapshot, "pretaken": pretaken})
        if self.fail_start:
            msg = self.fail_start
            if self.fail_once:
                self.fail_start = None
            if any(x in msg.lower() for x in GPU_START_ERRORS):
                raise GpuFault(gpu_uuids, msg)
            raise RunnerError(msg)
        if snapshot:
            self.snapshots.append(job_id)
        self.running[job_id] = name
        return name

    def finish(self, job_id, code=0):
        self.running.pop(job_id)
        self.on_exit(job_id, code, None)

    async def signal(self, name, sig):
        self.signals.append((name, sig))

    async def stop(self, name):
        self.stopped.append(name)
        if self.stuck:
            return
        for jid, n in list(self.running.items()):
            if n == name:
                self.finish(jid, 137)

    async def attribute(self, pids):
        return {p: self.pid_lease.get(p) for p in pids}

    async def list_job_containers(self):
        return {j: (n, True) for j, n in self.running.items()}

    async def reattach(self, job_id, name):
        pass

    async def remove(self, name):
        pass
