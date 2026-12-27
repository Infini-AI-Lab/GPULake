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

log = logging.getLogger("gpulake.runner")

JOB_PREFIX = "gpulake-j"
DROP_ENV = {"GPULAKE_TOKEN", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HOSTNAME", "PWD",
            "OLDPWD", "SHLVL", "_", "TERM", "SSH_AUTH_SOCK", "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"}
# A job in another image than its sandbox's (`local.images`) keeps that image's toolchain: the sandbox's paths would
# break it.
IMAGE_DROP_ENV = DROP_ENV | {"PATH", "LD_LIBRARY_PATH", "HOME", "CUDA_HOME", "CUDA_PATH", "VIRTUAL_ENV", "CONDA_PREFIX",
                             "PYTHONHOME", "PYTHONPATH", "NVIDIA_DRIVER_CAPABILITIES", "LIBRARY_PATH", "USER", "LANG",
                             "LC_ALL"}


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
    try:
        p = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.PIPE)
    except FileNotFoundError:            # e.g. no docker on this host (macOS app: remote backends only)
        return 127, "", f"{args[0]}: command not found"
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
    def __init__(self, rcfg: dict, log_dir: str, on_exit, instance: str = "gpulake"):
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
        # job id -> seconds start() took (snapshot + `docker run`), until the coordinator reads it (boot_wait). On a
        # busy Docker host `docker run` can take minutes; that time is the host's, not the job's.
        self.launch_s: dict[int, float] = {}
        self._attempts: dict[int, int] = {}            # job id -> start() calls so far (each gets its own name)
        self._reapers: set[asyncio.Task] = set()

    # ------------------------------------------------------------- GPU process attribution
    async def attribute(self, pids: list[int]) -> dict[int, int | None]:
        """pid -> id of the lease whose job container runs it; None for anything else (host processes,
        other users' containers, other coordinator instances); GONE for processes that already exited."""
        cids = {pid: container_of_pid(pid) for pid in pids}
        unknown = sorted({c for c in cids.values() if c and c != GONE and c not in self._cid_lease})
        if unknown:
            rc, out, _ = await sh("docker", "inspect", "--type", "container", "-f",
                                  '{{.Id}} {{index .Config.Labels "gpulake.instance"}} '
                                  '{{index .Config.Labels "gpulake.lease"}}', *unknown)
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
                    if ((c.get("Config") or {}).get("Labels") or {}).get("gpulake.job"):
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
                                "--change", f"LABEL gpulake.snapshot={self.instance}",
                                "--change", f"LABEL gpulake.snapshot.job={job_id}",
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
                    pretaken: bool = False, image: dict | None = None, env_wins: bool = True) -> str:
        """pretaken: the snapshot was taken at submit time (presnapshot); if it is gone (e.g. pruned across
        a restart), a fresh one is taken now.
        image: a named image (`local.images`: {image, docker_args, env}) the job runs in instead of the sandbox's.
        It still gets the sandbox's volumes (--volumes-from), network namespace and working directory; not its
        snapshot, its user unless numeric, or the sandbox environment's paths (PATH, HOME, ...).
        env_wins: env is what the caller set for this job, so it beats the image's env (e.g. the PORT a server
        must use next to another one in the same sandbox network); False: env is only the sandbox's environment,
        which the image's env beats."""
        t_enter = time.monotonic()
        # every attempt has its own name: a container a timed-out attempt leaves behind (see _reap_late) must not
        # collide with, or be mistaken for, a later attempt of the same job
        n = self._attempts[job_id] = self._attempts.get(job_id, 0) + 1
        name = f"{self.instance}-j{job_id}" + ("" if n == 1 else f"-r{n}")
        spec, image = image, sb.image
        if spec:
            image, snapshot = spec["image"], False
            await self._pull(image)
            env = {k: v for k, v in env.items() if k not in IMAGE_DROP_ENV}
            img_env = {str(k): str(v) for k, v in (spec.get("env") or {}).items()}
            env = {**img_env, **env} if env_wins else {**env, **img_env}
            if user and not all(x.isdigit() for x in user.split(":")):
                user = ""   # a user name of the sandbox may not exist in that image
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
                "--label", f"gpulake.job={job_id}", "--label", f"gpulake.lease={lease_id}",
                "--label", f"gpulake.instance={self.instance}",
                "--label", f"gpulake.sandbox={sb.name}",
                "--gpus", '"device=' + ",".join(gpu_uuids) + '"',
                "--volumes-from", sb.id, "--network", f"container:{sb.net_owner or sb.id}",
                "--shm-size", str(self.cfg.get("shm_size", "32g")),
                "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
                "--env-file", env_path, "-w", cwd]
        if user:
            args += ["--user", user]
        args += sb.sec_args
        args += list(self.cfg.get("extra_args") or [])
        if spec:
            args += list(spec.get("docker_args") or [])
            for target, src in (spec.get("secret_files") or {}).items():   # (paths only: the value stays in the file)
                args += ["-v", f"{src}:{target}:ro"]
        args += ["--entrypoint", argv[0], image, *argv[1:]]
        start_timeout = float(self.cfg.get("start_timeout", 120))
        rc, out, err = await sh(*args, timeout=start_timeout)
        try:
            os.unlink(env_path)
        except OSError:
            pass
        if rc != 0:
            # a timed-out `docker run` may still create (and start) the container: remove it, however slow Docker is
            await sh("docker", "rm", "-f", name, timeout=max(60.0, start_timeout))
            if rc == -1:
                # the daemon can finish creating the container after the client gave up and after that `rm`
                # (seen on a busy host: a `Created` container left behind for hours): keep trying for a while
                t = asyncio.create_task(self._reap_late(name))
                self._reapers.add(t)
                t.add_done_callback(self._reapers.discard)
            if snapshot:
                await self._drop_snapshot(job_id)
            msg = err.strip() or out.strip() or f"docker run failed ({rc})"
            if any(x in msg.lower() for x in GPU_START_ERRORS):   # the GPU, not the job: try other GPUs
                raise GpuFault(gpu_uuids, msg)
            raise RunnerError(msg)
        self.launch_s[job_id] = time.monotonic() - t_enter
        log.info("J%s: container %s (%s) from %s, sandbox %s%s", job_id, name, out.strip()[:12], image, sb.id[:12],
                 f"; start took {self.launch_s[job_id]:.0f}s" if self.launch_s[job_id] >= 30 else "")
        self._watch(job_id, name, fresh=True)
        return name

    async def _pull(self, image: str):
        """A named image is pulled before `docker run` (whose start_timeout is for starting, not downloading)."""
        if await self._image_exists(image):
            return
        t0 = time.monotonic()
        rc, out, err = await sh("docker", "pull", "-q", image, timeout=float(self.cfg.get("pull_timeout", 3600)))
        if rc != 0:
            raise RunnerError(f"pulling image {image} failed: {(err or out).strip()[-300:]}")
        log.info("pulled %s in %.0fs", image, time.monotonic() - t0)

    async def _reap_late(self, name: str, delays=(30, 60, 120, 300, 600)):
        """Remove a failed attempt's container if Docker creates it late (the name is this attempt's alone)."""
        for d in delays:
            await asyncio.sleep(d)
            rc, out, _ = await sh("docker", "rm", "-f", name, timeout=120)
            if rc == 0 and out.strip():
                log.warning("removed %s: created by Docker after its `docker run` had timed out", name)
                return

    def boot_wait(self, job_id: int) -> float:
        """Seconds the job's start took (snapshot + `docker run`); read once. The coordinator moves the lease's
        clock by it, so a slow Docker daemon does not eat the lease or its GPU-hour charge."""
        return self.launch_s.pop(job_id, 0.0)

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
        except asyncio.CancelledError:
            # only the coordinator stopping cancels a watcher: the container goes on, and a restarted coordinator
            # re-attaches to it (so the coordinator must not be told the job ended)
            self._followers.pop(job_id, None)
            self._tasks.pop(job_id, None)
            raise
        except Exception as e:  # pragma: no cover - defensive
            log.exception("job %s watcher failed", job_id)
            error = str(e)
        self._followers.pop(job_id, None)
        self._tasks.pop(job_id, None)
        self.on_exit(job_id, code, error)

    async def prune_snapshots(self, keep=()):
        """Remove snapshot images of jobs that no longer run (e.g. left over from a crash).
        keep: ids of queued jobs whose snapshot was taken at submit time."""
        rc, out, _ = await sh("docker", "image", "ls", "--filter", f"label=gpulake.snapshot={self.instance}",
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

    async def stop(self, name: str, attempts: int = 5):
        """Stop a job container, and make sure it is stopped: on a slow Docker daemon `docker stop` can time out
        with the container still running, which would keep its GPUs held (the job never exits). Then kill it,
        retrying with longer timeouts until Docker reports it not running."""
        rc, _, err = await sh("docker", "stop", "-t", str(self.stop_timeout), name, timeout=self.stop_timeout + 30)
        for i in range(attempts):
            rc, out, err = await sh("docker", "inspect", "-f", "{{.State.Running}}", name, timeout=60 * (i + 1))
            if rc == 0 and out.strip() == "false" or rc != 0 and "no such" in err.lower():
                return
            log.warning("stop %s: still running after `docker stop` (%s); killing (attempt %d)", name,
                        err.strip()[:120] or out.strip(), i + 1)
            await sh("docker", "kill", name, timeout=60 * (i + 1))
            await asyncio.sleep(5 * (i + 1))
        log.error("stop %s: still running after %d kill attempts", name, attempts)

    async def list_job_containers(self) -> dict[int, tuple[str, bool]]:
        rc, out, _ = await sh("docker", "ps", "-a", "--filter", "label=gpulake.job",
                              "--filter", f"label=gpulake.instance={self.instance}",
                              "--format", '{{.Names}}\t{{.Label "gpulake.job"}}\t{{.State}}')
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

    # ------------------------------------------------------------- endpoints
    async def expose(self, job_id: int, port: int, hub, sb: Sandbox | None) -> dict:
        """A local job shares its sandbox's network namespace, so its server is at the sandbox's IP. Other containers
        may sit on other Docker networks (isolated from each other), and the caller reaches the coordinator anyway:
        the coordinator relays a port on its public address to sandbox-IP:port."""
        if sb is None or not sb.ips:
            raise RunnerError("the job's sandbox has no network address to reach its server at")
        key = f"j{job_id}:{port}"
        lport = await hub.relay(key, sb.ips[0], port)
        return {"kind": "relay", "key": key, "url": hub.url(lport), "lport": lport, "target": f"{sb.ips[0]}:{port}",
                "direct": f"http://{sb.ips[0]}:{port}"}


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
        self.start_gate: asyncio.Event | None = None   # tests: start() waits for it (a slow `docker run`)
        self.start_wait_s = 0.0                # tests: what boot_wait() reports for each start
        self.launch_s: dict[int, float] = {}
        self.exposed: list[tuple] = []         # (job, port) endpoints opened
        self.unexposed: list[tuple] = []       # ... and closed
        self.fail_expose: dict[int, str] = {}
        self.expose_gate: asyncio.Event | None = None

    def boot_wait(self, job_id):
        return self.launch_s.pop(job_id, 0.0)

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

    async def start(self, job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user, snapshot=False, pretaken=False,
                    image=None, **kw):
        name = f"{JOB_PREFIX}{job_id}"
        self.started.append({"job": job_id, "lease": lease_id, "gpus": list(gpu_uuids), "argv": argv, "cwd": cwd,
                             "env": env, "user": user, "snapshot": snapshot, "pretaken": pretaken, "image": image,
                             **kw})
        if self.start_gate is not None:
            await self.start_gate.wait()
        if self.start_wait_s:
            self.launch_s[job_id] = self.start_wait_s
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

    # tests: endpoints. fail_expose: port -> error; expose_gate: expose() waits for it
    async def expose(self, job_id, port, hub, sb):
        if self.expose_gate is not None:
            await self.expose_gate.wait()
        if port in self.fail_expose:
            raise RunnerError(self.fail_expose[port])
        self.exposed.append((job_id, port))
        return {"kind": "fake", "url": f"http://fake-host:{20000 + port}"}

    async def unexpose(self, job_id, rec, hub):
        self.unexposed.append((job_id, rec.get("port")))
