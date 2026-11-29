"""Harbor Docker environment whose trials get GPUs through gpulake instead of attached devices.

Use it in place of Harbor's `docker` environment:

    environment:
      import_path: gpulake_harbor:GpulakeDockerEnvironment
      kwargs: {gpulake_config: ~/.gpulake.yaml, gpulake_user: my-eval}

Per trial it:
  * runs the task's `main` container **without GPUs**. Tasks that declare `[environment] gpus = N`
    are accepted (Harbor's plain docker backend rejects them, hence the old `override_gpus: 0` plus a
    device-pinning compose overlay);
  * puts the task workdir and /tests on anonymous volumes (seeded from the image), so gpulake job
    containers, which mount the sandbox's volumes, see the agent's files and the tests;
  * mints a gpulake token bound to the container (agent identity = trial session id), plus a second
    identity `<session>.verify` for the verifier, and installs the `gpurun` client, /etc/gpulake/env,
    the gpulake skill + guide and short instructions where Harbor's agents read them;
  * wraps the verifier's test script in `gpurun batch -g N` when the task declares GPUs, so tests
    that need a GPU still get one (set `gpulake_verifier_gpus: 0` to disable);
  * on stop: releases everything, waits for the trial's job containers to exit, writes
    `<trial_dir>/gpulake_usage.json`, and revokes the tokens.

MCP: add `{name: gpu, transport: stdio, command: gpurun, args: [mcp]}` to the agent's `mcp_servers`
in the job config; the bridge reads the token from /etc/gpulake/env.
"""
from __future__ import annotations

import asyncio
import http.client
import inspect
import json
import os
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode, urlparse

from harbor.environments.base import BaseEnvironment
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import NetworkMode, NetworkPolicy

# gpulake checkout (for client/gpurun, the skill and the guide): this file's repo when run from the
# checkout or an editable install; otherwise set GPULAKE_REPO or the `gpulake_repo` kwarg.
_DEFAULT_REPO = Path(__file__).resolve().parents[3]

# Where Harbor 0.21's installed agents read always-on instructions:
#   claude-code runs with CLAUDE_CONFIG_DIR=/logs/agent/sessions, codex with CODEX_HOME=/tmp/codex-home.
# The plain locations are for other harnesses started inside the container.
DEFAULT_INSTRUCTION_FILES = {
    "/logs/agent/sessions/CLAUDE.md": "claude-code/CLAUDE.md",
    "/installed-agent/codex-home/AGENTS.md": "codex/AGENTS.md",  # Harbor >= 0.25 CODEX_HOME
    "/tmp/codex-home/AGENTS.md": "codex/AGENTS.md",              # Harbor 0.21 CODEX_HOME
    "~/.claude/CLAUDE.md": "claude-code/CLAUDE.md",
    "~/.codex/AGENTS.md": "codex/AGENTS.md",
}
# Skill locations: Harbor copies ~/.claude/skills into CLAUDE_CONFIG_DIR; Codex reads ~/.agents/skills.
SKILL_DIRS = ("~/.claude/skills", "~/.agents/skills", "~/.codex/skills")
# Harbor's per-trial CODEX_HOME (0.25: /installed-agent/codex-home, 0.21: /tmp/codex-home): AGENTS.md there
# points to $CODEX_HOME/skills/gpulake/SKILL.md
CODEX_HOME_SKILL_DIRS = ("/installed-agent/codex-home/skills", "/tmp/codex-home/skills")

# trial_name -> live environment, so GpulakePlugin's trial hooks can find a trial's environment.
ENVIRONMENTS: dict[str, "GpulakeDockerEnvironment"] = {}
_EGRESS_PROBE: list[bool] = []   # the egress-control probe's verdict, once per process


def host_cli(name: str) -> str:
    """Path of this host's `claude` binary, or the native Codex build's vendor dir (bin/codex plus the
    helpers it runs from next to itself)."""
    p = shutil.which(name)
    if not p:
        raise RuntimeError(f"gpulake_agent_clis: `{name}` not found on this host")
    p = os.path.realpath(p)
    if name == "codex" and open(p, "rb").read(2) != b"#!":
        # the standalone build (~/.codex/packages/standalone/.../bin/codex): its release dir is the vendor dir
        vendor = os.path.dirname(os.path.dirname(p))
        if os.path.basename(os.path.dirname(p)) == "bin" and os.path.isdir(os.path.join(vendor, "codex-path")):
            return vendor
        raise RuntimeError(f"gpulake_agent_clis: {p} is neither the npm wrapper nor a standalone Codex build")
    if name == "codex" and open(p, "rb").read(2) == b"#!":  # npm wrapper -> static musl build
        pkg = os.path.dirname(os.path.dirname(p))
        for dp, _, files in os.walk(pkg):
            if "codex" in files and "musl" in dp and dp.endswith("bin"):
                return os.path.dirname(dp)
        raise RuntimeError("gpulake_agent_clis: no native codex build next to the npm wrapper")
    return p


class _Admin:
    """Minimal client for the coordinator's admin API (unix socket, host only)."""

    def __init__(self, sock: str):
        self.sock = sock

    def call(self, method: str, path: str, body: dict | None = None) -> dict:
        c = http.client.HTTPConnection("localhost", timeout=30)
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(30)
        try:
            s.connect(self.sock)
        except OSError as e:
            raise RuntimeError(f"gpulake admin socket {self.sock} unreachable: {e}") from e
        c.sock = s
        c.request(method, path, body=json.dumps(body) if body is not None else None,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = json.loads(r.read() or b"null")
        if r.status >= 400:
            raise RuntimeError(f"gpulake {method} {path}: {data}")
        return data


def _load_gpulake_config(path: str) -> dict:
    cfg = {"admin_socket": "~/.gpulake/admin.sock", "public_url": "http://10.100.0.1:7070",
           "stop_timeout": 30}
    p = os.path.expanduser(path)
    if os.path.exists(p):
        import yaml
        raw = yaml.safe_load(open(p)) or {}
        cfg["admin_socket"] = raw.get("server", {}).get("admin_socket", cfg["admin_socket"])
        cfg["public_url"] = raw.get("server", {}).get("public_url", cfg["public_url"])
        cfg["stop_timeout"] = raw.get("runner", {}).get("stop_timeout", cfg["stop_timeout"])
    cfg["admin_socket"] = os.path.expanduser(cfg["admin_socket"])
    return cfg


# A verifier job on a rented machine: Harbor's test files up, its results (reward) back. (Jobs on this host see them.)
VERIFIER_SYNC = " --sync /tests --sync /logs/verifier"


class GpulakeDockerEnvironment(DockerEnvironment):
    @classmethod
    def _egress_control_kernel_support(cls) -> bool:
        """Harbor's probe for nftables egress control runs one container with a 30 s limit and reads a timeout as
        "unsupported", so on a slow Docker daemon a task that asks for an allowlist is rejected outright. Here only
        the probe's own verdict counts: up to 3 tries of 180 s each; a daemon that never answers is unsupported."""
        if _EGRESS_PROBE:
            return _EGRESS_PROBE[0]
        if not hasattr(cls, "_EGRESS_CONTROL_KERNEL_PROBE_SCRIPT"):    # a Harbor without that probe: its own check
            return super()._egress_control_kernel_support()
        ok = False
        for _ in range(3):
            try:
                r = subprocess.run(cls._engine_cmd("container", "run", "--rm", cls._EGRESS_CONTROL_KERNEL_PROBE_IMAGE,
                                                   "sh", "-c", cls._EGRESS_CONTROL_KERNEL_PROBE_SCRIPT),
                                   capture_output=True, text=True, timeout=180)
            except subprocess.TimeoutExpired:
                continue
            except Exception:
                break
            ok = r.returncode == 0
            break
        _EGRESS_PROBE.append(ok)
        return ok

    def __init__(self, *args, gpulake_config: str = "~/.gpulake.yaml", gpulake_user: str = "harbor",
                 gpulake_shared_paths: list[str] | None = None, gpulake_verifier_gpus: int | None = None,
                 gpulake_verifier_hours: float = 0.5, gpulake_verifier_wait_s: int = 3600,
                 gpulake_token_ttl: str = "2d", gpulake_instruction_files: dict | None = None,
                 gpulake_repo: str | None = None, gpulake_snapshot: bool = False,
                 gpulake_agent_clis: bool | list[str] = False, gpulake_skill_dir: str | None = None,
                 gpulake_verifier_backend: str | None = "auto", **kwargs):
        # GPU jobs see the sandbox's mounts (--volumes-from). Harbor >= 0.25 no longer bind-mounts
        # /logs/{agent,verifier,artifacts} by default (auto_mounting=False; logs are copied out after each
        # phase), which would hide /logs/verifier from the verifier's GPU job. Bind them, as Harbor did
        # before; if a job sets auto_mounting=false explicitly, /logs goes on a shared volume instead.
        if "auto_mounting" in inspect.signature(BaseEnvironment.__init__).parameters:
            kwargs.setdefault("auto_mounting", True)
        super().__init__(*args, **kwargs)
        self._gc_repo = Path(os.path.expanduser(gpulake_repo or os.environ.get("GPULAKE_REPO") or _DEFAULT_REPO))
        if not (self._gc_repo / "client/gpurun").is_file():
            raise RuntimeError(f"gpulake checkout not found at {self._gc_repo} (no client/gpurun); "
                               "set the gpulake_repo environment kwarg or GPULAKE_REPO")
        self._gc = _load_gpulake_config(gpulake_config)
        self._gc_admin = _Admin(self._gc["admin_socket"])
        self._gc_user = gpulake_user
        self._gc_agent = self.session_id
        self._gc_shared_paths = gpulake_shared_paths
        task_gpus = int(self.task_env_config.gpus or 0)
        self._gc_verifier_gpus = task_gpus if gpulake_verifier_gpus is None else int(gpulake_verifier_gpus)
        self._gc_verifier_hours = float(gpulake_verifier_hours)
        self._gc_verifier_wait_s = int(gpulake_verifier_wait_s)
        # Where the verifier's GPU job runs. "auto": on this host's GPUs when the coordinator has any, else on a
        # rented one; a name ("local", "runpod"): there; None: wherever the scheduler puts it. A verifier on a
        # rented machine gets /tests copied there and /logs/verifier (its reward) copied back (--sync).
        self._gc_verifier_backend = gpulake_verifier_backend
        self._gc_verifier_where: str | None = None
        self._gc_ttl = gpulake_token_ttl
        # GPU jobs (the agent's and the verifier's) start from a snapshot of the sandbox, so they see
        # patched installed libraries and pip installs, not only the shared workdir and /tests
        self._gc_snapshot = bool(gpulake_snapshot)
        # Mount this host's agent CLIs, so Harbor's claude-code / codex agents skip their per-trial install
        # (apt + npm), which fails on task images without apt sources or internet, and is slow anyway.
        clis = (["claude", "codex"] if gpulake_agent_clis is True
                else list(gpulake_agent_clis or []) if gpulake_agent_clis else [])
        self._gc_clis = {c: host_cli(c) for c in clis}
        self._gc_instructions = DEFAULT_INSTRUCTION_FILES if gpulake_instruction_files is None \
            else dict(gpulake_instruction_files)
        # directory with the agents' gpulake skill (SKILL.md, optional guide.md); default: this repo's
        self._gc_skill_dir = Path(gpulake_skill_dir).expanduser() if gpulake_skill_dir else None
        self._gc_container: str | None = None
        self._gc_verify_token: str | None = None
        self._gc_verify_lease: str | None = None  # pre-acquired by GpulakePlugin (outside Harbor's timer)
        self._gc_trial = Path(self.trial_paths.trial_dir).name
        ENVIRONMENTS[self._gc_trial] = self
        self._gc_tmp = tempfile.TemporaryDirectory(prefix="gpulake-harbor-")
        self._gc_override = Path(self._gc_tmp.name) / f"{self.session_id}-gpulake.yaml"
        self._gc_override.write_text('{"services": {"main": {}}}\n')
        # Tasks without internet (or with an allowlist) still need the coordinator: Harbor's egress
        # sidecar owns the network namespace, so allow the coordinator's address there (job containers
        # join the same namespace and keep the task's policy).
        self._gc_host = urlparse(self._gc["public_url"]).hostname
        ev = getattr(self, "_env_vars", None)
        if ev is not None and getattr(self, "_enable_egress_control", False):
            if ev.egress_control_initial_network_mode in (NetworkMode.NO_NETWORK.value, NetworkMode.ALLOWLIST.value):
                hosts = (ev.egress_control_initial_allowed_hosts or "").split()
                ev.egress_control_initial_network_mode = NetworkMode.ALLOWLIST.value
                ev.egress_control_initial_allowed_hosts = " ".join(hosts + [self._gc_host])

    # ------------------------------------------------------------------ Harbor hooks
    @property
    def capabilities(self):
        # GPUs are provided through gpulake: accept tasks with `gpus = N`, never attach devices.
        return super().capabilities.model_copy(update={"gpus": True})

    @property
    def _effective_gpus(self) -> int:
        # Harbor >= 0.24 reserves `[environment] gpus` for the sandbox with a Compose device request.
        # With gpulake the sandbox never holds GPUs (agent and verifier lease them), so request none.
        # The task's own value still sizes the verifier's lease (self._gc_verifier_gpus).
        return 0

    @property
    def _docker_compose_paths(self) -> list[Path]:
        paths = list(super()._docker_compose_paths)
        override = getattr(self, "_gc_override", None)
        return paths + [override] if override is not None else paths

    async def _run_docker_compose_command(self, command, *args, **kwargs):
        if command and command[0] == "up":  # the image exists now: we can read its WORKDIR
            await asyncio.to_thread(self._gc_write_override)
        return await super()._run_docker_compose_command(command, *args, **kwargs)

    def _gc_policy(self, policy: NetworkPolicy) -> NetworkPolicy:
        if policy.network_mode == NetworkMode.PUBLIC:
            return policy
        hosts = list(policy.allowed_hosts) if policy.network_mode == NetworkMode.ALLOWLIST else []
        return NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=hosts + [self._gc_host])

    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        await super()._apply_network_policy(self._gc_policy(network_policy))

    async def start(self, force_build: bool):
        if self.network_policy.network_mode != NetworkMode.PUBLIC and not getattr(self, "_enable_egress_control", False):
            raise RuntimeError("this task restricts network access, but Docker egress control is unavailable here; "
                               "without it the sandbox could not reach the gpulake coordinator")
        await super().start(force_build)
        try:
            await self._gc_setup()
        except Exception as e:
            raise RuntimeError(f"gpulake setup failed for {self.session_id}: {e}") from e

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None):
        if self._gc_verify_token and self._gc_is_verifier_command(command):
            await self.gc_agent_ended()  # no-op if the plugin already did it
            log = "2>>/logs/verifier/gpulake.log"
            if self._gc_verify_lease:  # GPUs already granted (GpulakePlugin): just run on them
                L = self._gc_verify_lease
                snap = "--snapshot" if self._gc_snapshot else "--no-snapshot"
                command = (f"gpurun {snap}{VERIFIER_SYNC} {L} -- bash -c {shlex.quote(command)} {log}; rc=$?; "
                           f"gpurun release {L} >/dev/null {log}; exit $rc")
                env = dict(env or {}, GPULAKE_TOKEN=self._gc_verify_token)
            elif self._gc_verifier_gpus > 0:
                # Without the plugin the queue wait counts against Harbor's verifier timeout.
                purpose = f"harbor verifier {self.session_id}"
                snap = "--snapshot" if self._gc_snapshot else "--no-snapshot"
                command = (f"gpurun batch -g {self._gc_verifier_gpus} -t {self._gc_verifier_hours:g} {snap}"
                           f"{await self._gc_where()}{VERIFIER_SYNC} "
                           f"-w {self._gc_verifier_wait_s} --retry-denied -p {shlex.quote(purpose)} "
                           f"-- bash -c {shlex.quote(command)} {log}")
                env = dict(env or {}, GPULAKE_TOKEN=self._gc_verify_token)
        return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

    async def _gc_where(self) -> str:
        """The --backend for the verifier's lease (see gpulake_verifier_backend)."""
        if self._gc_verifier_where is None:
            b = self._gc_verifier_backend
            if b == "auto":
                b = None
                try:
                    r = await DockerEnvironment.exec(self, "gpurun gpus", user="root", timeout_sec=60,
                                                     env={"GPULAKE_TOKEN": self._gc_verify_token})
                    if any(m.get("backend") == "local" for m in json.loads(r.stdout or "{}").get("gpus", [])):
                        b = "local"   # graders on this host's GPUs (the agents may have used rented ones)
                except Exception:
                    b = "local"
            self._gc_verifier_where = f" --backend {shlex.quote(b)}" if b else ""
        return self._gc_verifier_where

    # ------------------------------------------------------------------ called by GpulakePlugin hooks
    async def gc_agent_ended(self):
        """The agent phase is over: give its GPUs back (stops its jobs) so others and the verifier can use them."""
        if self._gc_container is None or getattr(self, "_gc_agent_done", False):
            return
        self._gc_agent_done = True
        try:
            await DockerEnvironment.exec(self, "gpurun release --all >/dev/null 2>&1 || true", user="root",
                                         timeout_sec=120)
        except Exception:
            pass
        await self._gc_end_open("harbor: agent phase ended", verifier=False)
        self._gc_log_sandbox("agent phase ended, its GPUs released")

    def _gc_log_sandbox(self, when: str):
        """Record the sandbox's id and state (a sandbox found gone later can be told from a job container)."""
        try:
            r = subprocess.run(["docker", "inspect", "-f", "{{.Id}} {{.State.Status}} pid={{.State.Pid}} "
                                "exit={{.State.ExitCode}} oom={{.State.OOMKilled}} {{.State.Error}}", self._gc_container],
                               capture_output=True, text=True, timeout=60)
            self.logger.info(f"gpulake: {when}: sandbox {self._gc_container} {(r.stdout or r.stderr).strip()[:300]}")
        except Exception as e:
            self.logger.info(f"gpulake: {when}: could not inspect sandbox {self._gc_container}: {e}")

    async def gc_before_verification(self):
        """Lease the verifier's GPUs *before* Harbor starts the verifier timer, so queue time doesn't
        count against `[verifier] timeout_sec`."""
        await self.gc_agent_ended()
        if not self._gc_verify_token or self._gc_verifier_gpus <= 0 or self._gc_verify_lease:
            return
        purpose = shlex.quote(f"harbor verifier {self.session_id}")
        t0 = time.monotonic()
        r = await DockerEnvironment.exec(
            self, f"gpurun request {self._gc_verifier_gpus} {self._gc_verifier_hours:g} -p {purpose}"
                  f"{await self._gc_where()} "
                  f"-w {self._gc_verifier_wait_s} --retry-denied 2>>/logs/verifier/gpulake.log",
            user="root", env={"GPULAKE_TOKEN": self._gc_verify_token},
            timeout_sec=self._gc_verifier_wait_s + 300)
        try:
            v = json.loads(r.stdout or "")
        except ValueError:
            v = {}
        if v.get("state") == "granted":
            self._gc_verify_lease = v["lease_id"]
            self.logger.info(f"gpulake: verifier lease {v['lease_id']} GPUs {v.get('gpu_indices')} after "
                             f"{time.monotonic() - t0:.0f}s in the queue")
        else:  # the verifier command will try once more (gpurun batch) and fail clearly if it can't
            self.logger.warning(f"gpulake: no verifier GPUs for {self.session_id}: {v.get('reason') or v.get('state') or r.stdout}")
            self._gc_log_sandbox("no verifier GPUs")
            await self._gc_end_open("harbor: verifier lease not granted", verifier=True, agent=False)

    async def stop(self, delete: bool):
        ENVIRONMENTS.pop(self._gc_trial, None)
        try:
            if self._gc_container:
                await self._gc_teardown()
        except Exception as e:  # never block Harbor's own cleanup
            self.logger.warning(f"gpulake teardown for {self.session_id} failed: {e}")
        finally:
            await super().stop(delete)

    # ------------------------------------------------------------------ gpulake
    @staticmethod
    def _gc_is_verifier_command(command: str) -> bool:
        return "/tests/" in command and "/logs/verifier" in command and "gpurun batch" not in command

    def _gc_image_workdir(self) -> str | None:
        image = self.task_env_config.docker_image if getattr(self, "_use_prebuilt", False) \
            else getattr(self, "_main_image_name", None)
        if not image:
            return None
        r = subprocess.run(["docker", "image", "inspect", "-f", "{{.Config.WorkingDir}}", image],
                           capture_output=True, text=True)
        return r.stdout.strip() or None if r.returncode == 0 else None

    def _gc_write_override(self):
        workdir = self.task_env_config.workdir or self._gc_image_workdir() or "/app"
        paths = self._gc_shared_paths if self._gc_shared_paths is not None else [workdir, "/tests"]
        if getattr(self, "auto_mounting", True) is False:  # Harbor >= 0.25 with auto_mounting=false
            paths = list(paths) + ["/logs"]
        shared = []
        for p in paths:
            if p and p != "/" and p not in shared:
                shared.append(p)
        main = {
            # Anonymous volumes: seeded from the image on creation; job containers use --volumes-from.
            "volumes": shared + [f"{self._gc_repo / 'client' / 'gpurun'}:/usr/local/bin/gpurun:ro"]
                       + [f"{src}:/opt/codex-vendor:ro" if name == "codex" else f"{src}:/usr/local/bin/{name}:ro"
                          for name, src in self._gc_clis.items()],
            "environment": {"GPULAKE_URL": self._gc["public_url"],
                            "GPULAKE_SNAPSHOT": "1" if self._gc_snapshot else "0",
                            "BASH_DEFAULT_TIMEOUT_MS": "600000", "BASH_MAX_TIMEOUT_MS": "3600000"},
            "labels": {"gpulake.harbor.session": self.session_id},
        }
        self._gc_override.write_text(json.dumps({"services": {"main": main}}, indent=1))
        self._gc_shared = shared

    async def _gc_call(self, method, path, body=None):
        return await asyncio.to_thread(self._gc_admin.call, method, path, body)

    async def _gc_setup(self):
        r = await self._run_docker_compose_command(["ps", "-q", "main"])
        cid = (r.stdout or "").strip().splitlines()[0]
        name = subprocess.run(["docker", "inspect", "-f", "{{.Name}}", cid], capture_output=True, text=True,
                              check=True).stdout.strip().lstrip("/")
        tok = (await self._gc_call("POST", "/admin/tokens", {
            "user": self._gc_user, "agent": self._gc_agent, "container": name, "ttl": self._gc_ttl}))["token"]
        self._gc_container = name
        self._gc_verify_token = (await self._gc_call("POST", "/admin/tokens", {
            "user": self._gc_user, "agent": self._gc_agent + ".verify", "container": name,
            "ttl": self._gc_ttl}))["token"]

        stage = Path(self._gc_tmp.name) / "stage"
        (stage / "skill" / "gpulake").mkdir(parents=True, exist_ok=True)
        skill_dir = self._gc_skill_dir or self._gc_repo / "integrations/skill/gpulake"
        guide = skill_dir / "guide.md" if (skill_dir / "guide.md").exists() else self._gc_repo / "docs/AGENT_GUIDE.md"
        (stage / "skill" / "gpulake" / "SKILL.md").write_text((skill_dir / "SKILL.md").read_text())
        (stage / "skill" / "gpulake" / "guide.md").write_text(guide.read_text())
        for i, (dest, src) in enumerate(self._gc_instructions.items()):
            (stage / f"instr-{i}.md").write_text((self._gc_repo / "integrations" / src).read_text())
        envf = stage / "env"
        envf.write_text(f"GPULAKE_URL={self._gc['public_url']}\nGPULAKE_TOKEN={tok}\n")
        await self.upload_dir(stage, "/opt/gpulake-harbor")
        envf.unlink()

        homes = ['/root']
        if self.default_user not in (None, "root", 0):
            homes.append(f'$(getent passwd {shlex.quote(str(self.default_user))} | cut -d: -f6)')
        script = ["set -e", "mkdir -p /etc/gpulake",
                  *(["ln -sf /opt/codex-vendor/bin/codex /usr/local/bin/codex",
                     "{ command -v rg >/dev/null || ln -sf /opt/codex-vendor/codex-path/rg /usr/local/bin/rg; }"]
                    if "codex" in self._gc_clis else []),
                  "mv /opt/gpulake-harbor/env /etc/gpulake/env", "chmod 644 /etc/gpulake/env",
                  "chmod -R a+rX /opt/gpulake-harbor"]
        for h in homes:
            for d in SKILL_DIRS:
                p = d.replace("~", h)
                script += [f'mkdir -p "{p}"', f'cp -r /opt/gpulake-harbor/skill/gpulake "{p}/"']
        for p in CODEX_HOME_SKILL_DIRS:
            script += [f'mkdir -p "{p}"', f'cp -r /opt/gpulake-harbor/skill/gpulake "{p}/"']
        for i, dest in enumerate(self._gc_instructions):
            targets = [dest.replace("~", h) for h in homes] if dest.startswith("~") else [dest]
            for t in targets:
                script += [f'mkdir -p "$(dirname "{t}")"',
                           f'{{ [ -f "{t}" ] && echo; cat /opt/gpulake-harbor/instr-{i}.md; }} >> "{t}"']
        if self.default_user not in (None, "root", 0):
            u = shlex.quote(str(self.default_user))
            script += [f'chown -R {u} "{h}/.claude" "{h}/.agents" "{h}/.codex" 2>/dev/null || true'
                       for h in homes[1:]]
            script += [f"chown -R {u} /logs/agent/sessions /tmp/codex-home /installed-agent 2>/dev/null || true"]
        res = await DockerEnvironment.exec(self, " && ".join(script), user="root")
        if res.return_code != 0:
            raise RuntimeError(f"installing gpulake files failed: {res.stdout} {res.stderr}")
        self.logger.info(f"gpulake: {self._gc_user}/{self._gc_agent} bound to {name}; shared {self._gc_shared}")

    async def _gc_end_open(self, reason: str, verifier: bool = True, agent: bool = True):
        """Revoke (host side, admin API) the trial's leases that are still open, e.g. when the sandbox
        died before `gpurun release --all` could run in it."""
        try:
            usage = await self._gc_call("GET", "/admin/leases?" + urlencode({"user": self._gc_user, "agent": self._gc_agent})) \
                if agent else {"leases": []}
            if verifier:
                v = await self._gc_call("GET", "/admin/leases?" + urlencode({"user": self._gc_user, "agent": self._gc_agent + ".verify"}))
                usage["leases"] += v["leases"]
            for l in usage["leases"]:
                if l["state"] in ("queued", "granted"):
                    await self._gc_call("POST", f"/admin/leases/{l['lease_id']}/revoke", {"reason": reason})
        except Exception as e:
            self.logger.warning(f"gpulake: could not end open leases of {self._gc_agent}: {e}")

    async def _gc_teardown(self):
        for tok in (None, self._gc_verify_token):
            try:
                await DockerEnvironment.exec(self, "gpurun release --all >/dev/null 2>&1 || true", user="root",
                                             env={"GPULAKE_TOKEN": tok} if tok else None, timeout_sec=120)
            except Exception:
                pass  # sandbox already gone: revoked below
        await self._gc_end_open("harbor: trial ended")
        # job containers share this container's volumes and network: let them exit before `compose down`
        deadline = time.monotonic() + float(self._gc["stop_timeout"]) + 60
        while time.monotonic() < deadline:
            left = subprocess.run(["docker", "ps", "-q", "--filter", f"label=gpulake.sandbox={self._gc_container}"],
                                  capture_output=True, text=True).stdout.split()
            if not left:
                break
            await asyncio.sleep(2)
        try:
            usage = await self._gc_call("GET", "/admin/leases?" + urlencode({"user": self._gc_user, "agent_prefix": self._gc_agent}))
            out = Path(self.trial_paths.agent_dir).parent / "gpulake_usage.json"
            out.write_text(json.dumps(dict(usage, user=self._gc_user, agent=self._gc_agent,
                                           container=self._gc_container), indent=1))
        finally:
            for agent in (self._gc_agent, self._gc_agent + ".verify"):
                await self._gc_call("POST", "/admin/tokens/revoke", {"user": self._gc_user, "agent": agent})
