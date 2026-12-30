"""Configuration: defaults deep-merged with a YAML file."""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "server": {
        # Addresses the REST + MCP API binds to. Sandboxes reach the host through the
        # docker0 gateway IP (works from any user-defined bridge network too).
        "listen": ["127.0.0.1:7070", "10.100.0.1:7070"],
        # URL handed to sandboxes (GPULAKE_URL).
        "public_url": "http://10.100.0.1:7070",
        # Host-only admin API (gpuctl). File permissions are the auth.
        "admin_socket": "~/.gpulake/admin.sock",
        "db": "~/.gpulake/gpulake.db",
        "log_dir": "~/.gpulake/logs",
        # This host's GPUs (NVML): "auto" uses them if there are any; false for a laptop or CPU server that
        # only schedules rented GPUs (`backends:`); true to refuse to start without them.
        "local_gpus": "auto",
        "tick": "2s",
        # The program that starts gpulake as its child (a desktop app) died without stopping it, and no new one took
        # over within parent_grace: give every rented machine back, then exit. Off for a service of its own.
        "exit_with_parent": False, "parent_grace": "3m",
        "sample_every": "5s",   # pool GPU utilization samples for `gpuctl report` (0 = off)
        "sample_keep": "3d",
        # Name of this coordinator; job containers are "<instance>-j<N>" with label gpulake.instance.
        # Give each coordinator on the same Docker host a different one.
        "instance": "gpulake",
        # Job endpoints (`gpurun --expose 8000`): ports the coordinator opens for a job's server. They are bound only
        # on `bind` (default: the host of public_url; it must be a listen address or that host) and put in URLs as
        # `host` (default: the bind address). port_range ("20000-20999") limits the ports used; default: any free.
        "endpoints": {"bind": None, "host": None, "port_range": None, "max_ports": 8, "open_timeout": 120},
    },
    # This host's GPUs as a backend ("local"): what one of its GPU-hours costs (USD caps; 0: free) and named images a
    # local job may run in instead of the sandbox's (a lease asks for one with `image`; see `images` below).
    "local": {"usd_per_gpu_hour": 0, "images": {}},
    "pool": {
        # GPUs managed by the coordinator (indices or UUIDs). Only used to seed the pool
        # the first time; afterwards `gpuctl pool add/remove` is the source of truth.
        "initial": [],
        # A pool GPU that is not leased but has processes / memory in use is "foreign"
        # (someone outside the coordinator is using it). It must stay clean this long
        # before it is handed out again.
        "settle": "120s",
        "busy_mem_mib": 1024,
        "hidden_grace": "10s",  # GPU memory in use with no process visible must last this long to count
        # false: hand out pool GPUs even while processes outside the coordinator use them
        # (dev boxes / tests whose jobs need no GPU memory). Keep true in production.
        "respect_foreign": True,
    },
    "runner": {
        "shm_size": "32g",
        "stop_timeout": 30,  # seconds between SIGTERM and SIGKILL
        # A foreground `gpurun` job whose client disconnects is stopped after this long
        # (unless a client re-attaches).
        "attach_grace": "15s",
        # Default lead time for the opt-in pre-expiry signal (`gpurun --notify-signal USR1`).
        "notify_before": "5m",
        "extra_args": [],  # extra `docker run` flags for job containers
        # Default for jobs that don't choose: start each job from a snapshot (`docker commit`) of the
        # sandbox, so it sees changes outside the shared volumes (patched libraries, pip installs).
        # Per job: `gpurun --snapshot/--no-snapshot`, gpu_run(snapshot=...).
        "snapshot": False,
        "snapshot_timeout": 1200,  # seconds allowed for one snapshot commit
        "start_timeout": 120,  # seconds allowed for one job's `docker run -d` (raise it on a slow Docker daemon)
        # a submitted job whose machine was lost (preempted, unreachable, gone) is rerun on other GPUs this many
        # times; its view says so (attempts, retry_reason). 0: it ends as `lost`.
        "retry_lost": 2,
        # Jobs without a workspace (a host token's, or `workspace: false`; see gpulake.files): the most their
        # uploaded `files` may have, how long an upload no job uses is kept, the most their `outputs` may bring back,
        # and how long those outputs are kept for download.
        "files_max_mb": 512,
        "files_ttl": "1h",
        "outputs_max_mb": 4096,
        "outputs_keep": "24h",
    },
    "policy": {
        "idle_reclaim": "15m",
        # ... and this soon while a queued request could use the lease's GPUs (others are waiting): measured
        # with real agents, held leases sat idle 57% of the time while other agents queued up to 73 min
        "idle_reclaim_contended": "5m",
        # A grant made while the request was queued must be claimed (the agent is told about it by any
        # call) within this long, or it goes back to the end of the queue; a second miss cancels it.
        # The lease clock and charging start at the claim. 0 disables (clock starts at the grant).
        "claim_deadline": "5m",
        "expiry_warning": "10m",
        "expiry_grace": "2m",
        "min_hours": 0.05,
        # Per-agent limits ("user/agent"); budgets are GPU-hours ({gpu_hours, window}) or dollars ({usd, window}: what
        # leases cost at their backend's rate, see usd_per_gpu_hour) in a rolling window.
        "defaults": {
            "max_gpus_per_lease": 2,
            "max_hours_per_lease": 2,
            "max_concurrent_gpus": 2,
            "max_pending_requests": 1,
            "max_extensions": 2,
            "priority": 0,
            "budgets": [{"gpu_hours": 2, "window": "8h"}],
        },
        # fnmatch patterns on "user/agent", applied in order over the defaults.
        "agents": {},
        # Per-user limits (summed over all of a user's agents). "default" applies to all.
        "users": {
            "default": {"max_concurrent_gpus": 8, "budgets": [{"gpu_hours": 8, "window": "8h"}]},
        },
    },
}

_DUR = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([smhd]?)\s*$")
_MULT = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(v) -> float:
    """'90s' / '15m' / '8h' / '7d' / number-of-seconds -> seconds."""
    if isinstance(v, (int, float)):
        return float(v)
    m = _DUR.match(str(v))
    if not m:
        raise ValueError(f"bad duration: {v!r}")
    return float(m.group(1)) * _MULT[m.group(2)]


IMAGE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


SECRET_TARGET = re.compile(r"^/[A-Za-z0-9._/-]+$")


def parse_images(d, where: str, docker_args_ok: bool = True) -> dict[str, dict]:
    """`images:` of a backend (or of `local`): name -> {image, docker_args, env, disk_gb, min_ram_gb, download_gb,
    secret_files}; a plain string is the image.
    secret_files: {path in the machine: a private file on this host}: a secret (e.g. a Hugging Face token for gated
    weights) the image's server reads from a file. Only the paths are in the config; the file is read when a machine
    is set up and written there through the machine's own channel (stdin of an SSH / docker exec / SDK command, never
    a command line or an environment variable), mounted read-only on a local GPU, and removed before a machine's
    filesystem is saved (saved environments).
    Checked at start-up, so a typo stops the coordinator instead of failing a lease later."""
    out = {}
    for name, spec in (d or {}).items():
        name = str(name)
        if not IMAGE_NAME.match(name):
            raise SystemExit(f"{where}: image name {name!r}: letters, digits, '.', '_', '-' only")
        if isinstance(spec, str):
            spec = {"image": spec}
        if not isinstance(spec, dict) or not isinstance(spec.get("image"), str) or not spec["image"].strip():
            raise SystemExit(f"{where}: images.{name} needs `image: <docker image reference>`")
        bad = set(spec) - {"image", "docker_args", "env", "disk_gb", "min_disk_gb", "min_ram_gb", "min_vram_gb", "download_gb",
                            "min_cuda", "secret_files", "more_gpu_types", "boot_timeout"}
        if bad:
            raise SystemExit(f"{where}: images.{name}: unknown setting(s) {', '.join(sorted(bad))} "
                             f"(image, docker_args, env, disk_gb, min_disk_gb, min_ram_gb, min_vram_gb, min_cuda, download_gb, "
                             f"secret_files, more_gpu_types, boot_timeout)")
        more = spec.get("more_gpu_types") or []
        if not isinstance(more, list) or not all(isinstance(t, str) and t.strip() for t in more):
            raise SystemExit(f"{where}: images.{name}.more_gpu_types must be a list of GPU names")
        boot = spec.get("boot_timeout")
        if boot is not None:
            try:
                ok = parse_duration(boot) > 0
            except (ValueError, TypeError):
                ok = False
            if not ok:
                raise SystemExit(f"{where}: images.{name}.boot_timeout: {boot!r} is not a time (6m)")
        args = spec.get("docker_args") or []
        if not isinstance(args, list) or not all(isinstance(a, (str, int, float)) for a in args):
            raise SystemExit(f"{where}: images.{name}.docker_args must be a list of strings")
        if args and not docker_args_ok:
            raise SystemExit(f"{where}: images.{name}.docker_args: this provider does not run `docker run` itself "
                             f"(only ssh and docker backends, and local, take docker_args)")
        env = spec.get("env") or {}
        if not isinstance(env, dict) or not all(str(k).isidentifier() for k in env):
            raise SystemExit(f"{where}: images.{name}.env must map variable names to values")
        secrets = spec.get("secret_files") or {}
        if not isinstance(secrets, dict):
            raise SystemExit(f"{where}: images.{name}.secret_files must map a path in the machine to a file here")
        sf = {}
        for target, src in secrets.items():
            target, src = str(target), os.path.expanduser(str(src or ""))
            if not SECRET_TARGET.match(target) or "/../" in target + "/" or target.endswith("/"):
                raise SystemExit(f"{where}: images.{name}.secret_files: {target!r} must be an absolute file path "
                                 f"(letters, digits, '.', '_', '-', '/')")
            if not os.path.isabs(src) or not os.path.isfile(src):
                raise SystemExit(f"{where}: images.{name}.secret_files.{target}: {src!r} is not a file here")
            sf[target] = src
        out[name] = {"image": spec["image"].strip(), "docker_args": [str(a) for a in args],
                     "env": {str(k): str(v) for k, v in env.items()},
                     "disk_gb": int(spec["disk_gb"]) if spec.get("disk_gb") else None,
                     # it also runs with this much (weights then stay in memory only): Vast.ai hosts with less room
                     # than disk_gb count too, and give what they have
                     **({"min_disk_gb": int(spec["min_disk_gb"])} if spec.get("min_disk_gb") else {}),
                     # host needs of a model server (rented backends pick hosts by them): RAM for weights held in
                     # host memory, and what it downloads at start (Vast.ai hosts charge per TB)
                     # (min_ram_gb may depend on the card: {24: 96} = cards up to 24 GB need 96 GB of host RAM);
                     # min_vram_gb: cards with less memory are not rented for it
                     "min_ram_gb": ({float(k): float(v) for k, v in spec["min_ram_gb"].items()}
                                    if isinstance(spec.get("min_ram_gb"), dict) else
                                    float(spec["min_ram_gb"]) if spec.get("min_ram_gb") else None),
                     "min_vram_gb": float(spec["min_vram_gb"]) if spec.get("min_vram_gb") else None,
                     # the newest CUDA version the host's driver must support (13.0 = driver 580 or newer)
                     "min_cuda": float(spec["min_cuda"]) if spec.get("min_cuda") else None,
                     "download_gb": float(spec["download_gb"]) if spec.get("download_gb") else None,
                     "secret_files": sf}
        if more:       # cards rented for this image besides the backend's gpu_type (a small job fits a small card)
            out[name]["more_gpu_types"] = [t.strip() for t in more]
        if boot is not None:   # how long a rented machine may take to come up with it (a small image: give up sooner)
            out[name]["boot_timeout"] = parse_duration(boot)
    return out


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None) -> dict:
    user = {}
    if path:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, user)
    # agents/users maps replace rather than merge with defaults' examples
    if "policy" in user and "users" in user["policy"]:
        cfg["policy"]["users"] = copy.deepcopy(user["policy"]["users"])
    for k in ("admin_socket", "db", "log_dir"):
        cfg["server"][k] = os.path.expanduser(cfg["server"][k])
    cfg["_path"] = path
    return cfg


def ensure_dirs(cfg: dict) -> None:
    for p in (cfg["server"]["db"], cfg["server"]["admin_socket"]):
        Path(p).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    Path(cfg["server"]["log_dir"]).mkdir(parents=True, exist_ok=True, mode=0o700)
