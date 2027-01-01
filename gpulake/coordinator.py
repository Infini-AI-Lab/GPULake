"""Coordinator core: identity, leases, scheduling, enforcement, pool, jobs."""
from __future__ import annotations

import asyncio
import inspect
import os
import datetime as dt
import hashlib
import json
import logging
import math
import secrets
import time
from dataclasses import dataclass

from . import files as jobfiles, market, spend
from .config import parse_duration, parse_images
from .endpoints import HUB_KINDS, EndpointHub, parse_ports
from .inventory import resolve
from .policy import Budget, Decision, Policy, usage
from .remote import NO_CAPACITY
from .runner import GpuFault, MachineUnavailable, GONE, RunnerError, Sandbox

LOST = "machine lost: "   # (gpulake.remote.LOST) a job error meaning the machine failed, not the job
UNFIT_EXIT = 97           # a submitted job that exits with this says: this machine's GPU cannot run me (try another machine)
ENDPOINT_NOTE = ("`endpoints` (also in `gpurun job J`) maps each exposed port to a URL, open while the job runs. "
                 "Make your server listen on 0.0.0.0 (not 127.0.0.1) at that port; the URL answers once it is up, "
                 "so poll it (e.g. its /health).")

JOB_WORK = "/gpulake/jobs"   # a job without a workspace runs in JOB_WORK/J<id> on its machine unless it gives a cwd

log = logging.getLogger("gpulake")

OPEN = "('queued','granted')"


class ApiError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status
        self.msg = msg


@dataclass
class Principal:
    user: str
    agent: str
    token_hash: str
    container: str | None
    remote: str | None = None


def _proc_info(pid: int) -> str:
    if pid >= 1 << 32:   # a process on an owned server (gpulake.remote PodBackend.ns_pid)
        return f"pid {pid & 0xffffffff} on a remote server"
    def rd(name):
        try:
            with open(f"/proc/{pid}/{name}", "rb") as f:
                return f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError as e:
            return f"<{type(e).__name__}>"
    return f"cgroup={rd('cgroup')[:200]!r} cmd={rd('cmdline')[:200]!r}"


def iso(t: float | None) -> str | None:
    if t is None or math.isinf(t):
        return None
    return dt.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def as_hours(v) -> float:
    """Hours from a number (hours) or a duration string ("5m", "90s", "1.5h", "0.1")."""
    if isinstance(v, (int, float)):
        return float(v)
    t = str(v).strip().lower()
    try:
        return float(t)
    except ValueError:
        pass
    try:
        return parse_duration(t) / 3600
    except ValueError:
        raise ApiError(400, f"bad time {v!r}: give hours (0.1) or a duration (90s, 5m, 1.5h)") from None


def parse_id(s, prefix: str) -> int:
    s = str(s).strip()
    if s[:1].upper() == prefix:
        s = s[1:]
    if not s.isdigit():
        raise ApiError(400, f"bad id {s!r}; expected like {prefix}12")
    return int(s)


LOOPBACK = ("127.0.0.1", "::1")
SIGNALS = ("USR1", "USR2", "INT", "TERM", "HUP")


def norm_signal(s: str) -> str:
    s = str(s).upper()
    s = s[3:] if s.startswith("SIG") else s
    if s not in SIGNALS:
        raise ApiError(400, f"notify_signal must be one of {', '.join(SIGNALS)}")
    return "SIG" + s


class Coordinator:
    def __init__(self, cfg: dict, store, inventory, runner, clock=time.time):
        self.cfg = cfg
        self.store = store
        self.inv = inventory
        self.runner = runner
        self.clock = clock
        self.policy = Policy(cfg["policy"])
        self.settle = parse_duration(cfg["pool"]["settle"])
        self.busy_mem = int(cfg["pool"]["busy_mem_mib"])
        self.respect_foreign = bool(cfg["pool"].get("respect_foreign", True))
        self.tick_s = parse_duration(cfg["server"]["tick"])
        self._regrant: set[str] = set()
        self.retry_lost = int(cfg["runner"].get("retry_lost", 2))
        self._started_spec: dict[int, dict] = {}   # submitted job -> its spec, kept to rerun it if its machine is lost
        self._lease_notes: dict[int, str] = {}     # lease -> what happened to it (shown in its view)
        self._missing: set[str] = set()            # local GPUs the driver no longer shows
        self._regranting: set[int] = set()          # leases being moved off a lost machine
        self._bad_until: dict[str, float] = {}      # local GPU -> not scheduled before (it failed to start a job)
        self._launching: dict[int, int] = {}         # job -> its lease, while the runner is starting it
        self.gpu_fault_cooldown = parse_duration(cfg["runner"].get("gpu_fault_cooldown", "10m"))
        if hasattr(runner, "set_on_lost"):
            runner.set_on_lost(self._on_machine_lost)
        if hasattr(runner, "set_on_market"):
            runner.set_on_market(self._on_market)
        self._moving: dict[int, str] = {}       # job -> why it is being moved off a booting machine
        self._avoid: dict[int, set] = {}        # requeued lease -> GPUs it must not get (the ones it left)
        # `priority` of the backends (lower first; 100 where not given): backends of equal priority compete by price.
        # None: no backend has one, and pool order decides
        pr = {b: c.get("priority") for b, c in [("local", cfg.get("local") or {}), *(cfg.get("backends") or {}).items()]
              if isinstance(c, dict)}
        self.priority = {b: float(100 if v is None else v) for b, v in pr.items()} \
            if any(v is not None for v in pr.values()) else None
        self._pricing: set[int] = set()         # queued leases that wait for the price lists of several backends
        self._compared: dict[int, list] = {}    # lease -> the backends it could have had, the one taken first
        self._regrant_task = None
        self.public_url = cfg["server"]["public_url"]
        self.own_leftover = float(cfg["runner"].get("stop_timeout", 30)) + 30
        self.notify_before = parse_duration(cfg["runner"].get("notify_before", "5m"))
        self._ev = asyncio.Event()
        self.gpus: dict[str, object] = {}         # uuid -> GpuInfo (latest)
        self.foreign_at: dict[str, float] = {}    # uuid -> last time seen used by something not leased there
        self._own_active: set[int] = set()        # granted leases whose own job processes are on their GPUs
        self._contention_t: float | None = None
        self._hidden_since: dict[str, float] = {}
        self.hidden_grace = parse_duration(cfg["pool"].get("hidden_grace", "10s"))
        self.released_at: dict[str, float] = {}   # uuid -> last lease end
        self.eta: dict[int, float] = {}
        self.attached: dict[int, int] = {}        # job id -> attached log followers
        self.detached_at: dict[int, float] = {}   # job id -> when it last had no follower
        self._sb_cache: dict[str, tuple[float, Sandbox | None]] = {}
        self._specs: dict[int, dict] = {}         # queued submitted job -> env (memory only: may hold secrets)
        self._requeues: dict[int, int] = {}       # submitted job -> times its machine was unavailable
        self._last_liveness = 0.0
        self.sample_every = parse_duration(cfg["server"].get("sample_every", "5s"))
        self.sample_keep = parse_duration(cfg["server"].get("sample_keep", "3d"))
        self._last_sample = 0.0
        self._last_sample_prune = 0.0
        self._tasks: set[asyncio.Task] = set()
        # job endpoints (expose): coordinator-side ports, and per job the task opening them and a lock that keeps
        # opening and closing apart
        self.hub = EndpointHub(cfg["server"], cfg["server"].get("log_dir", ""))
        self._ep_tasks: dict[int, asyncio.Task] = {}
        self._ep_locks: dict[int, asyncio.Lock] = {}
        self._ep_closing: set[int] = set()
        # this host's GPUs as a backend: named images local jobs may run in, and what a GPU-hour costs (USD caps)
        lc = cfg.get("local") or {}
        self.local_images = parse_images(lc.get("images"), "local")
        self.local_rate = float(lc.get("usd_per_gpu_hour", 0) or 0)
        # jobs without a workspace (gpulake.files): uploaded inputs and the outputs brought back
        rc = cfg["runner"]
        self.files_max = int(float(rc.get("files_max_mb", 512)) * 2**20)
        self.files_ttl = parse_duration(rc.get("files_ttl", "1h"))
        self.outputs_keep = parse_duration(rc.get("outputs_keep", "24h"))
        db = cfg["server"]["db"]
        self.upload_dir = os.path.join(cfg["server"]["log_dir"] if db == ":memory:" else
                                       os.path.dirname(os.path.abspath(db)), "uploads")
        self.refresh_inventory()
        self._seed_pool()

    # ================================================================ utilities
    def notify(self):
        self._ev.set()
        self._ev = asyncio.Event()

    async def wait_change(self, timeout: float):
        ev = self._ev
        try:
            await asyncio.wait_for(ev.wait(), max(0.0, timeout))
        except asyncio.TimeoutError:
            pass

    def spawn(self, coro):
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    def reload_policy(self, pcfg: dict):
        self.policy = Policy(pcfg)
        self.cfg["policy"] = pcfg

    # ================================================================ identity
    def create_token(self, user: str, agent: str, container: str | None = None, ttl: float | None = None,
                     host: bool = False) -> str:
        """Sandbox token (default): only accepted from its container (named here, or pinned on first use).
        Host token: only accepted from this machine's loopback; its leases on this host's GPUs are cooperative (it
        runs on them itself), and its jobs run on remote machines without a workspace (files / outputs)."""
        if host and container:
            raise ApiError(400, "a host token cannot be bound to a container")
        tok = "gct_" + secrets.token_urlsafe(24)
        now = self.clock()
        self.store.x("INSERT INTO tokens(hash,user,agent,container,created,expires,host) VALUES(?,?,?,?,?,?,?)",
                     _hash(tok), user, agent, container, now, now + ttl if ttl else None, int(host))
        return tok

    async def identity_conflict(self, user: str, agent: str, container: str) -> str | None:
        """Name of another *running* sandbox that already uses this user/agent identity, if any.

        Budgets and leases are keyed by user/agent, so two live sandboxes with the same agent name
        would spend each other's GPU-hours. Tokens of sandboxes that are gone are revoked here.
        """
        rows = self.store.q("SELECT * FROM tokens WHERE revoked=0 AND host=0 AND user=? AND agent=? "
                            "AND container IS NOT NULL AND container != ?", user, agent, container)
        for t in rows:
            sb = await self.sandbox(t["container"], max_age=0)
            if sb is not None and sb.running:
                return t["container"]
            self.store.x("UPDATE tokens SET revoked=1 WHERE hash=?", t["hash"])
        return None

    def revoke_tokens(self, agent: str | None = None, user: str | None = None, release=True) -> int:
        rows = self.store.q("SELECT * FROM tokens WHERE revoked=0 AND agent=COALESCE(?,agent) AND user=COALESCE(?,user)",
                            agent, user)
        for r in rows:
            self.store.x("UPDATE tokens SET revoked=1 WHERE hash=?", r["hash"])
            if release:
                for l in self.store.leases(f"user=? AND agent=? AND state IN {OPEN}", r["user"], r["agent"]):
                    self.end_lease(l, "revoked", "agent token revoked")
        self.schedule()
        return len(rows)

    async def authenticate(self, token: str | None, remote: str | None) -> Principal:
        if not token:
            raise ApiError(401, "missing bearer token (GPULAKE_TOKEN)")
        r = self.store.one("SELECT * FROM tokens WHERE hash=?", _hash(token))
        now = self.clock()
        if not r or r["revoked"] or (r["expires"] and r["expires"] < now):
            raise ApiError(401, "invalid, revoked or expired token")
        p = Principal(r["user"], r["agent"], r["hash"], r["container"], remote)
        if r["host"]:
            if remote not in LOOPBACK:
                raise ApiError(403, f"host token used from {remote}; host tokens only work from this machine "
                                    "(http://127.0.0.1)")
            return p
        if remote in LOOPBACK:
            raise ApiError(403, "this token belongs to a sandbox; requests must come from that sandbox container")
        if p.container:
            sb = await self.sandbox(p.container)
            if sb is None or remote not in sb.ips:
                raise ApiError(403, f"token is bound to container {p.container!r}; request came from {remote}")
            return p
        name = await self.runner.container_by_ip(remote)
        if not name:
            raise ApiError(403, f"request from {remote} does not come from a known container")
        other = await self.identity_conflict(p.user, p.agent, name)
        if other:
            raise ApiError(403, f"agent {p.user}/{p.agent} is already in use by running sandbox {other!r}")
        # trust-on-first-use: pin the token to the calling sandbox
        self.store.x("UPDATE tokens SET container=? WHERE hash=?", name, r["hash"])
        p.container = name
        log.info("token for %s/%s pinned to container %s", p.user, p.agent, name)
        return p

    async def sandbox(self, ref: str, max_age: float = 10) -> Sandbox | None:
        t, sb = self._sb_cache.get(ref, (0, None))
        if time.monotonic() - t > max_age:
            sb = await self.runner.inspect(ref)
            self._sb_cache[ref] = (time.monotonic(), sb)
        return sb

    # ================================================================ inventory & pool
    def refresh_inventory(self):
        now = self.clock()
        held = self._held()
        seen = set()
        for g in self.inv.gpus():
            seen.add(g.uuid)
            self.gpus[g.uuid] = g
        for r in self.pool():   # a local GPU that fell off the bus (Xid 79, driver reset) is unhealthy until back
            u = r["uuid"]
            if u.startswith("GPU-") and u in self.gpus and u not in seen and self._group(u) == "local":
                if u not in self._missing:
                    log.warning("GPU %s is no longer visible to the driver: not scheduled until it is back", u)
                    self._missing.add(u)
            elif u in self._missing and u in seen:
                log.info("GPU %s is visible again", u)
                self._missing.discard(u)
        for g in self.inv.gpus():
            busy = bool(g.pids) or g.mem_used_mib >= self.busy_mem
            if busy and g.uuid not in held and now - self.released_at.get(g.uuid, -1e18) > self.own_leftover:
                self.foreign_at[g.uuid] = now

    def _busy(self, uuid) -> bool:
        if uuid in self._missing or self._bad_until.get(uuid, 0) > self.clock():
            return True
        g = self.gpus.get(uuid)
        return g is None or bool(g.pids) or g.mem_used_mib >= self.busy_mem

    def _allocatable(self, uuid, now, lingering=None) -> bool:
        lingering = self._lingering() if lingering is None else lingering
        if uuid in lingering:
            return False
        if hasattr(self.runner, "allocatable") and not self.runner.allocatable(uuid):
            return False   # e.g. a cloud backend at its spend limit, or that just failed to start a machine
        if not self.respect_foreign:
            return uuid in self.gpus
        return not self._busy(uuid) and now - self.foreign_at.get(uuid, -1e18) >= self.settle

    def _lingering(self) -> dict[str, int]:
        """GPUs of leases that already ended but whose job containers are still alive (uuid -> job id).

        Those GPUs are not handed to the next lease until the containers are gone; otherwise the old
        agent's processes could keep running on GPU time charged to the new one.
        """
        out = {}
        for j in self.store.jobs("state IN ('starting','running')"):
            l = self.store.lease(j["lease_id"])
            if l and l["state"] != "granted":
                for u in l["gpu_uuids"]:
                    out[u] = j["id"]
        return out

    def _seed_pool(self):
        if self.store.one("SELECT v FROM meta WHERE k='pool_seeded'"):
            return
        for spec in self.cfg["pool"].get("initial") or []:
            g = resolve(list(self.gpus.values()), spec)
            self.store.x("INSERT OR REPLACE INTO pool(uuid,idx,state) VALUES(?,?,'active')", g.uuid, g.index)
        self.store.x("INSERT OR REPLACE INTO meta(k,v) VALUES('pool_seeded','1')")

    def pool(self):
        return self.store.q("SELECT * FROM pool ORDER BY idx")

    def _held(self) -> dict[str, int]:
        return {u: l["id"] for l in self.store.leases("state='granted'") for u in l["gpu_uuids"]}

    def pool_add(self, spec) -> dict:
        g = resolve(list(self.gpus.values()), spec)
        self.store.x("INSERT OR REPLACE INTO pool(uuid,idx,state) VALUES(?,?,'active')", g.uuid, g.index)
        self.schedule()
        return {"added": g.uuid, "index": g.index}

    def pool_remove(self, spec, now_mode=False) -> dict:
        g = resolve(list(self.gpus.values()), spec)
        if not self.store.one("SELECT 1 FROM pool WHERE uuid=?", g.uuid):
            raise ApiError(404, f"{g.uuid} is not in the pool")
        lid = self._held().get(g.uuid)
        if lid is None:
            self.store.x("DELETE FROM pool WHERE uuid=?", g.uuid)
            res = {"removed": g.uuid}
        else:
            self.store.x("UPDATE pool SET state='draining' WHERE uuid=?", g.uuid)
            res = {"draining": g.uuid, "held_by": f"L{lid}"}
            if now_mode:
                self.end_lease(self.store.lease(lid), "revoked", "GPU removed from pool by admin")
                self.store.x("DELETE FROM pool WHERE uuid=?", g.uuid)
                res = {"removed": g.uuid, "revoked": f"L{lid}"}
        self.schedule()
        return res

    # ================================================================ leases
    def _scope_leases(self, user, agent=None):
        since = self.clock() - self.policy.max_window
        where = f"user=? AND (state IN {OPEN} OR (granted IS NOT NULL AND (ended IS NULL OR ended > ?)))"
        if agent is None:
            return self.store.leases(where, user, since)
        return self.store.leases(where + " AND agent=?", user, since, agent)

    def _user_leases(self, user, agent):
        """The user's leases that count toward its user-level limits ([] for an agent exempt from them)."""
        if self.policy.user_exempt(user, agent):
            return []
        return [l for l in self._scope_leases(user) if not self.policy.user_exempt(user, l["agent"])]

    def own_lease(self, p: Principal, lid) -> dict:
        l = self.store.lease(parse_id(lid, "L"))
        if not l or l["user"] != p.user or l["agent"] != p.agent:
            raise ApiError(404, f"no lease {lid} for this agent")
        return self._claim(l)

    def _claim(self, l: dict) -> dict:
        """The owner has been told about this grant: the lease clock (and charging) starts now."""
        if l["state"] != "granted" or l["claimed"] is not None:
            return l
        now = self.clock()
        self.store.update_lease(l["id"], claimed=now, granted=now, expires=now + l["hours"] * 3600,
                                last_active=now)
        log.info("L%d claimed by %s/%s", l["id"], l["user"], l["agent"])
        self.notify()
        return self.store.lease(l["id"])

    def capacity(self) -> int:
        return len([r for r in self.pool() if r["state"] == "active"])

    def _admit(self, p: Principal, gpus: int, hours: float):
        d = self.policy.admit(p.user, p.agent, int(gpus), as_hours(hours), self.capacity(),
                              self._scope_leases(p.user, p.agent), self._user_leases(p.user, p.agent), self.clock())
        denial = None if d.ok else {"state": "denied", "reason": d.reason, "retry_at": iso(d.retry_at),
                                    "notes": d.notes, "retryable": d.retryable, "budgets": self.budgets(p)}
        if denial and d.retryable and ("held or queued" in d.reason or "queued request" in d.reason):
            # an agent's own work in flight: say what it is and how to queue the next job behind it
            mine = [l for l in self.store.leases("user=? AND agent=? AND state IN ('queued','granted')",
                                                 p.user, p.agent)]
            what = ", ".join((f"J{l['autorun_job']}" if l.get("autorun_job") else f"L{l['id']}") + f" ({l['state']})"
                             for l in mine)
            denial["hint"] = (f"In flight: {what or 'nothing (it just ended: try again)'}. Wait for it "
                              f"(`gpurun job last --wait 600`), or add `--retry-denied -w 1800` to this submit so it is "
                              f"queued as soon as your limit allows, and keep working meanwhile.")
        return d, denial

    def _insert_lease(self, p: Principal, gpus: int, d, purpose: str, autorun_job: int | None = None,
                      want: tuple | None = None, ports: list[int] | None = None) -> int:
        now = self.clock()
        lid = self.store.x("INSERT INTO leases(user,agent,gpus,hours,purpose,state,priority,created,queued_at,"
                           "sandbox,autorun_job) VALUES(?,?,?,?,?,'queued',?,?,?,?,?)", p.user, p.agent, int(gpus),
                           d.hours, (purpose or "")[:500], self.policy.priority(p.user, p.agent), now, now,
                           p.container, autorun_job)
        if want and (want[0] or want[1]):
            self.store.update_lease(lid, want_backends=json.dumps(want[0]) if want[0] else None,
                                    want_gpu_type=want[1])
        if want and len(want) > 2 and want[2]:
            self.store.update_lease(lid, image=want[2])
        if want and len(want) > 3 and want[3]:
            self.store.update_lease(lid, machine_only=1)
        if ports:
            self.store.update_lease(lid, ports=json.dumps(list(ports)))
        est = self._estimate(p, int(gpus), want or (None, None, None))
        if est is not None:   # (what a queued lease commits of a USD cap; priced exactly once granted)
            self.store.update_lease(lid, usd_per_hour=est, usd_rate_src="estimate")
        log.info("L%d requested by %s/%s: %d GPU x %.2fh (%s)%s%s", lid, p.user, p.agent, gpus, d.hours, purpose,
                 f" to run J{autorun_job}" if autorun_job else "",
                 f" on {want[0] or 'any backend'}{', ' + want[1] if want[1] else ''}"
                 f"{', image ' + want[2] if len(want) > 2 and want[2] else ''}" if want and any(want) else "")
        return lid

    # ---------------------------------------------------------------- where a lease may run
    def backend_names(self) -> list[str]:
        return ["local"] + [r.name for r in getattr(self.runner, "remotes", [])]

    def _want(self, backend=None, gpu_type=None, image=None, machine_only=False) -> tuple:
        """An agent's choice of backends ("runpod", "local,vast", ["vast"]), GPU type ("4090", "H200", "8.9",
        "sm_89") and named image (one of the backends' `images`), checked. (None, None, None, False): the scheduler
        picks (and machines run their backend's default image). machine_only: a job without a workspace, which runs
        only on remote machines (not this host's GPUs)."""
        names = None
        if backend:
            names = [x.strip() for x in (backend.split(",") if isinstance(backend, str) else backend) if x.strip()]
            bad = [x for x in names if x not in self.backend_names()]
            if bad:
                raise ApiError(400, f"unknown backend {', '.join(bad)}; this server has: "
                                    f"{', '.join(self.backend_names())} (omit it to let the scheduler pick)")
        img = None
        if image is not None and str(image).strip():
            img = str(image).strip()
            offers = {b: self._images_of(b) for b in self.backend_names()}
            having = [b for b, imgs in offers.items() if img in imgs]
            known = ", ".join(f"{n} ({', '.join(b for b, i in offers.items() if n in i)})"
                              for n in sorted({n for i in offers.values() for n in i})) or "none"
            if not having:
                raise ApiError(400, f"unknown image {img!r}; images here (and the backends offering them): {known}. "
                                    f"Omit image to run in a backend's default image")
            bad = [b for b in names or [] if b not in having]
            if bad:
                raise ApiError(400, f"image {img!r} is not offered by backend {', '.join(bad)}; it is offered by "
                                    f"{', '.join(having)}")
        return names or None, ",".join(market.wanted(gpu_type)) or None, img, bool(machine_only)

    def _sandbox_image(self, backend: str) -> bool:
        """Do a remote backend's machines run the caller's sandbox image by default (`image: sandbox`)?"""
        f = getattr(self.runner, "sandbox_image_of", None)
        return bool(f(backend)) if f else False

    def _images_of(self, backend: str) -> dict[str, dict]:
        """Named images a backend offers: `local.images` for this host, `backends.<name>.images` for the others."""
        if backend == "local":
            return self.local_images
        return self.runner.images_of(backend) if hasattr(self.runner, "images_of") else {}

    @staticmethod
    def _want_of(l: dict) -> tuple:
        """What a lease asked for (backends, GPU type, image, machine only), to queue it again as it was."""
        return (json.loads(l["want_backends"]) if l.get("want_backends") else None, l.get("want_gpu_type"),
                l.get("image"), bool(l.get("machine_only")))

    @staticmethod
    def _type_ok(g, gpu_type: str | None, image_types: list[str] | None = None) -> bool:
        """gpu_type: a model name or compute capability, or several, comma-separated. A rented slot may become any of
        its backend's GPU types (image_types: with those of the lease's named image), whatever machine was behind it
        last."""
        if not gpu_type:
            return True
        if g is None:
            return False
        types = getattr(g, "types", None) or []
        if types and image_types and market.choose(image_types, gpu_type):
            return True
        if types:
            return bool(market.choose(types, gpu_type)) or \
                (len(types) == 1 and any(market.matches(w, g.name, g.compute_cap or "") for w in market.wanted(gpu_type)))
        cc = getattr(g, "compute_cap", "") or ""
        return any(market.matches(w, g.name, cc) for w in market.wanted(gpu_type))

    def _gpu_ok(self, uuid: str, user: str, agent: str, want_backends, want_type, image=None, machine_only=False,
                sandboxless=False) -> bool:
        """May a lease of this agent, asking for these backends / GPU type / named image, get this GPU?
        machine_only: a job without a workspace (remote machines only). sandboxless: a host token's lease, which
        has no sandbox image for a backend whose machines run the sandbox's own image (`image: sandbox`)."""
        b = self._group(uuid)
        allowed = self.policy.agent_limits(user, agent).backends
        if allowed is not None and b not in allowed:
            return False
        if want_backends and b not in want_backends:
            return False
        if image and image not in self._images_of(b):
            return False
        if b == "local":
            if machine_only:
                return False
        elif sandboxless and not image and self._sandbox_image(b):
            return False
        if not want_type:
            return True
        more = self.runner.types_of(b, image) if image and b != "local" and hasattr(self.runner, "types_of") else None
        return self._type_ok(self.gpus.get(uuid), want_type, more)

    def _rerun_lost(self, j: dict, l: dict, error: str):
        """A submitted job whose machine was lost (not the job's fault) runs again, on other GPUs, from the start."""
        jid, n = j["id"], j["attempts"] + 1
        why = error[len(LOST):]
        self.store.update_job(jid, state="starting", container=None, attempts=n, retry_reason=why[:500])
        if l["state"] == "granted":
            self.end_lease(l, "released", f"J{jid}: {why}; rerun on a new machine or other GPUs (attempt {n + 1} "
                                          f"of {self.retry_lost + 1})")
        self._specs[jid] = self._started_spec.pop(jid, {})
        self.store.update_job(jid, state="queued", started=None, setup_s=None)
        p = Principal(l["user"], l["agent"], "", l["sandbox"])
        nl = self._insert_lease(p, l["gpus"], Decision(True, hours=l["hours"]), l["purpose"], autorun_job=jid,
                                want=self._want_of(l), ports=self._lease_ports(l))
        self.store.update_lease(nl, queued_at=0)          # first in line: it already waited once
        self._avoid[nl] = set(l["gpu_uuids"])
        self.store.update_job(jid, lease_id=nl)
        try:
            with open(self.runner.log_path(jid), "a") as f:
                f.write(f"\n[gpulake] {why}: J{jid} is rerun from the start on a new machine or other GPUs "
                        f"(attempt {n + 1})\n")
        except Exception:
            pass
        log.info("J%d: %s; rerun as L%d (attempt %d)", jid, why, nl, n + 1)
        self.notify()
        self.schedule()

    def _on_market(self):
        """what can be rented was read again: a request that waited for it may be served"""
        if self.store.leases("state='queued'"):
            self.schedule()

    def _rentable(self, l: dict, uuid: str) -> bool:
        return self.runner.rentable(l, uuid) if hasattr(self.runner, "rentable") else True

    def _short(self, l: dict) -> bool:
        """was a machine for this lease's GPUs not to be had a moment ago for lack of capacity?"""
        if not l.get("gpu_uuids") or not hasattr(self.runner, "health_of"):
            return False
        return bool((self.runner.health_of(self._group(l["gpu_uuids"][0])) or {}).get("no_capacity"))

    def _sold_out(self, l: dict, free: list[str]) -> bool:
        """is this request held up only because no machine of its GPU types is to be rented now?"""
        mine = [u for u in free if self._lease_gpu_ok(l, u)]
        return len(mine) >= l["gpus"] and (l["id"] in self._pricing or not all(self._rentable(l, u) for u in mine))

    async def look(self, p: Principal, gpus: int = 1, backend=None, gpu_type=None, image=None, timeout: float = 12):
        """Read what the rented backends this request may use have on offer now, so that it is priced and placed by
        today's market. Never fails a request."""
        if not hasattr(self.runner, "look"):
            return
        try:
            cands = self._candidates(p, int(gpus), self._want(backend, gpu_type, image))
            jobs = [self.runner.look(b, str(image or "").strip(), int(gpus)) for b in cands if b != "local"]
            if jobs:
                await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), timeout)
        except (ApiError, asyncio.TimeoutError, ValueError, TypeError):
            pass

    async def offers(self, p: Principal, image=None, gpus: int = 1) -> dict:
        """Every GPU type this agent may ask for (gpu_type), with its price and whether one can be had now."""
        gpus = int(gpus)
        if not 1 <= gpus <= 64:
            raise ApiError(400, "gpus must be 1 to 64")
        want = self._want(None, None, image)
        allowed = self.policy.agent_limits(p.user, p.agent).backends
        held, lingering, now = self._held(), self._lingering(), self.clock()
        slots: dict[str, list[str]] = {}
        for r in self.pool():
            b = self._group(r["uuid"])
            if r["state"] == "active" and (allowed is None or b in allowed) and \
                    (not want[2] or want[2] in self._images_of(b)):
                slots.setdefault(b, []).append(r["uuid"])
        names = [b for b in slots if b != "local"]
        got = dict(zip(names, await asyncio.gather(*(self.runner.look(b, want[2] or "", gpus) for b in names),
                                                   return_exceptions=True))) if hasattr(self.runner, "look") else {}
        rows = []
        for b, us in slots.items():
            free = [u for u in us if u not in held and self._allocatable(u, now, lingering)]
            types = getattr(self.gpus.get(us[0]), "types", None) or []
            if types:   # a rented backend
                h = (self.runner.health_of(b) if hasattr(self.runner, "health_of") else None) or {}
                read = got.get(b) if isinstance(got.get(b), list) else None
                for r in read or [{"gpu_type": t, "available": None, "usd_per_hour": None,
                                   "note": "what is on offer could not be read"} for t in types]:
                    r = dict(r, backend=b, rented=True)
                    if (h.get("no_capacity") or {}).get(r["gpu_type"]) and r["available"] is not False:
                        r.update(available=False, note="could not be had a moment ago; tried again within minutes")
                    if not h.get("ok", True):
                        r.update(available=False, note=("this source's spend limit is reached" if
                                                        h.get("spend_limit_reached") else h.get("reason") or
                                                        f"this source is sitting out after failures (last: "
                                                        f"{(h.get('last_error') or '')[:120]})"))
                    elif len(free) < gpus:
                        r["note"] = "; ".join(x for x in (r.get("note"), "all of this source's GPUs are in use now: a "
                                                          "request waits until one is given back") if x)
                    rows.append(r)
                continue
            by: dict[str, list[str]] = {}
            for u in us:
                by.setdefault(getattr(self.gpus.get(u), "name", "") or "?", []).append(u)
            for name, mine in by.items():
                g, n = self.gpus.get(mine[0]), sum(u in free for u in mine)
                rate = self._rate(b, gpus)[0]
                rows.append({"gpu_type": name, "backend": b, "rented": False, "available": n >= gpus, "count": n,
                             "usd_per_hour": rate, "vram_gb": round(getattr(g, "mem_total_mib", 0) / 1024) or None,
                             "compute_capability": getattr(g, "compute_cap", "") or None,
                             "note": f"{n} of {len(mine)} free now"})
        rows.sort(key=lambda r: (r["available"] is False, r["usd_per_hour"] is None, r["usd_per_hour"] or 0))
        return {"at": iso(now), "gpus": gpus, "image": want[2], "offers": rows,
                "choose": "name one gpu_type, or several in order of preference (\"RTX 5090,RTX 4090\"), in a request; "
                          "without one the best price among all of them is taken"}

    def _on_machine_lost(self, lease_id: int, why: str):
        """A backend lost the machine behind a granted lease. Submitted jobs are rerun when their watcher reports
        the loss; an interactive lease gets other GPUs under the same id (what ran on the machine is gone)."""
        l = self.store.lease(lease_id)
        if not l or l["state"] != "granted" or l.get("autorun_job"):
            return
        self._lease_notes[lease_id] = (f"{why[:160]}: L{lease_id} gets other GPUs (same lease id); jobs and files "
                                       f"that were only on that machine are gone")
        self.spawn(self._regrant_elsewhere(l, why))

    async def _regrant_elsewhere(self, l: dict, why: str, wait_s: float = 900) -> dict | None:
        """A granted lease whose rented machine could not be had goes back to the front of the queue, under the
        same id, for other GPUs (not the ones it had); waits up to wait_s for them. The new lease, or None."""
        deadline = time.monotonic() + wait_s
        if l["id"] not in self._regranting:   # (once: the job's start and the backend may both report the loss)
            self._regranting.add(l["id"])
            old = list(l["gpu_uuids"])
            if hasattr(self.runner, "lease_ended"):
                self.runner.lease_ended(l)
            self.store.update_lease(l["id"], state="queued", gpu_uuids=[], assigned=None, granted=None,
                                    claimed=None, expires=None, queued_at=0)
            self._avoid[l["id"]] = set(old)
            log.info("L%d: %s; back at the front of the queue for other GPUs", l["id"], why)
            self.notify()
            self.schedule()
        while time.monotonic() < deadline:
            cur = self.store.lease(l["id"])
            if cur["state"] == "granted":
                self._avoid.pop(l["id"], None)
                self._regranting.discard(l["id"])
                return self._claim(cur)
            if cur["state"] != "queued":
                self._regranting.discard(l["id"])
                return None
            await self.wait_change(min(5.0, deadline - time.monotonic()))
        self._regranting.discard(l["id"])
        cur = self.store.lease(l["id"])
        if cur["state"] == "queued":
            self.end_lease(cur, "cancelled", f"{why}, and no other GPUs were free within {wait_s / 60:.0f} min")
        return None

    MOVE_AFTER_S = 20.0

    def _move_off_booting(self):
        """A submitted job waiting for a rented machine to boot moves to GPUs it may use that are ready now (a
        local GPU, or a machine already up for its agent), when nobody queued could use them. Seen with a real
        agent: its job waited 2 min for a Vast.ai boot while the local GPU was free; the agent released it by hand."""
        if not hasattr(self.runner, "booting_since"):
            return
        starting = self.store.jobs("state='starting'")
        if not starting:
            return
        held, now = self._held(), self.clock()
        lingering, queue = self._lingering(), self._queue()
        free = [r["uuid"] for r in self.pool() if r["state"] == "active" and r["uuid"] not in held
                and self._allocatable(r["uuid"], now, lingering)
                and not any(self._lease_gpu_ok(q, r["uuid"]) for q in queue)]
        for j in starting:
            since = self.runner.booting_since(j["id"])
            if since is None or time.monotonic() - since < self.MOVE_AFTER_S or j["id"] in self._moving:
                continue
            l = self.store.lease(j["lease_id"])
            if not l or l["state"] != "granted" or l.get("autorun_job") != j["id"]:
                continue
            ready = [u for u in free if u not in l["gpu_uuids"] and self.runner.ready_for(l, u)]
            pick = self._fit(ready, l["gpus"], l)
            if not pick:
                continue
            why = (f"J{j['id']} moved to {', '.join(self._gpu_label(u) for u in pick)}, free now, instead of waiting "
                   f"for its {self._group(l['gpu_uuids'][0])} machine to boot")
            if self.runner.abort_start(j["id"], why, move=True):
                self._moving[j["id"]] = why
                log.info("%s", why)
                free = [u for u in free if u not in pick]

    def _wanted_by_queue(self, l: dict) -> bool:
        """Could a queued request (of another agent) use one of this lease's GPUs?"""
        return any(q["id"] != l["id"] and (q["user"], q["agent"]) != (l["user"], l["agent"]) and
                   any(self._lease_gpu_ok(q, u) for u in l["gpu_uuids"]) for q in self._queue())

    def _idle_limit(self, l: dict) -> float:
        if self.policy.idle_reclaim_contended < self.policy.idle_reclaim and self._wanted_by_queue(l):
            return self.policy.idle_reclaim_contended
        return self.policy.idle_reclaim

    def has_local_gpus(self) -> bool:
        """Does the pool have GPUs on this host (not just rented ones)?"""
        return any(r["state"] == "active" and self._group(r["uuid"]) == "local" for r in self.pool())

    def _gpu_label(self, uuid: str) -> str:
        g = self.gpus.get(uuid)
        if self._group(uuid) == "local":
            return f"GPU {getattr(g, 'index', '?')}"
        return uuid   # e.g. runpod:0

    def _why_waiting(self, l: dict) -> list[str]:
        """Why a queued lease has no GPUs yet, in the agent's terms: what each GPU it could get is doing."""
        now = self.clock()
        held, lingering = self._held(), self._lingering()
        granted = {x["id"]: x for x in self.store.leases("state='granted'")}
        q = [x["id"] for x in self._queue()]
        out = []
        ahead = q.index(l["id"]) if l["id"] in q else 0
        if ahead:
            out.append(f"{ahead} request(s) ahead of yours in the queue (served in order; short requests may "
                       f"start earlier when they fit in a gap)")
        reasons: dict[str, list[str]] = {}
        for r in self.pool():
            u = r["uuid"]
            if r["state"] != "active" or not self._lease_gpu_ok(l, u):
                continue
            g = self.gpus.get(u)
            if u in held:
                h = granted.get(held[u])
                mine = h and h["user"] == l["user"] and h["agent"] == l["agent"]
                why = (f"in use by your own L{h['id']}" if mine else "in use by another agent's lease") + \
                      (f" until {iso(h['expires'])[11:16]} at the latest" if h and h.get("expires") else "")
            elif u in lingering:
                why = "freed; a job of the previous lease is still stopping"
            elif u in self._missing:
                why = "not visible to the GPU driver (failed or reset); not used until it is back"
            elif self._bad_until.get(u, 0) > now:
                why = (f"failed to start a job (driver / device error); not used until "
                       f"{iso(self._bad_until[u])[11:16]}")
            elif hasattr(self.runner, "allocatable") and not self.runner.allocatable(u):
                h = self.runner.health_of(self._group(u)) if hasattr(self.runner, "health_of") else None
                if h and h.get("spend_limit_reached"):
                    why = "its backend reached its spend limit"
                elif h and h.get("unavailable_until"):
                    why = (f"its backend is sitting out after {h['failures']} failure(s) in a row (last: "
                           f"{(h.get('last_error') or '')[:100]}); tried again from {iso(h['unavailable_until'])[11:16]}")
                else:
                    why = "its backend is not renting machines right now"
            elif self.respect_foreign and self._busy(u):
                mem = getattr(g, "mem_used_mib", 0) or 0
                why = (f"busy with work outside this coordinator (another user or service; {mem / 1024:.0f} GB "
                       f"in use): it is not taken from them, and is used once they finish")
            elif self.respect_foreign and now - self.foreign_at.get(u, -1e18) < self.settle:
                why = (f"just freed by work outside this coordinator; usable from "
                       f"{iso(self.foreign_at[u] + self.settle)[11:19]} (settle period)")
            elif l["id"] in self._pricing:
                why = "comparing the prices of the backends"
            elif not self._rentable(l, u):
                why = self.runner.sold_out(l, u)
            else:
                why = "free, but reserved for a request ahead of yours" if ahead else "free (being assigned now)"
            reasons.setdefault(why, []).append(self._gpu_label(u))
        if not reasons:
            out.append("no GPU in the pool matches this request right now")
        for why, labels in reasons.items():
            out.append(f"{', '.join(labels)}: {why}")
        return out

    def _lease_gpu_ok(self, l: dict, uuid: str) -> bool:
        return self._gpu_ok(uuid, l["user"], l["agent"], *self._want_of(l),
                            sandboxless=l.get("sandbox", "") is None)

    def _unfit(self, p: Principal, gpus: int, want: tuple) -> dict | None:
        """A denial when no machine in the pool could ever give this request its GPUs."""
        if not any(want) and gpus > self.capacity():
            return None   # simply more GPUs than the pool has: the policy's own denial says so
        sizes: dict[str, int] = {}
        for r in self.pool():
            if r["state"] == "active" and self._gpu_ok(r["uuid"], p.user, p.agent, *want,
                                                       sandboxless=p.container is None):
                sizes[self._group(r["uuid"])] = sizes.get(self._group(r["uuid"]), 0) + 1
        if max(sizes.values(), default=0) >= gpus:
            return None
        asked = " and ".join(x for x in (f"backend {', '.join(want[0])}" if want[0] else "",
                                         f"GPU type {want[1]!r}" if want[1] else "",
                                         f"image {want[2]!r}" if len(want) > 2 and want[2] else "") if x) \
            or "your allowed backends"
        if want[0] and "local" in want[0] and not self.has_local_gpus():
            asked += " (this server has no GPUs of its own: all its GPUs are on other machines)"
        if len(want) > 3 and want[3]:
            asked += (" on a remote machine (a job without a workspace runs in an image on a remote backend, not on "
                      "this host's GPUs)")
        if p.container is None and any(self._sandbox_image(b) for b in self.backend_names() if b != "local") \
                and not (len(want) > 2 and want[2]):
            asked += (" (backends whose machines run the caller's sandbox image need a named `image` for a host "
                      "token)")
        return {"state": "denied", "retryable": False,
                "reason": f"no machine here has {gpus} GPU(s) matching {asked}"
                          + (f" (most: {max(sizes.values())})" if sizes else "")
                          + (f"; GPU types here: {', '.join(self.gpu_types(p))}" if want[1] else ""),
                "options": self.gpu_models(p),
                "hint": "choose from options (backend / name / compute_capability), or omit --backend and "
                        "--gpu-type to let the scheduler pick"}

    def request(self, p: Principal, gpus: int, hours: float, purpose: str = "", backend=None,
                gpu_type=None, ports=None, image=None, managed=None) -> dict:
        """managed: this lease is run by a program for its agent; the text says how to give it back (_managed).
        ports: TCP ports jobs on this lease may expose (`expose`). Needed up front on backends that open them
        when the machine is created (Modal, Daytona); elsewhere optional (if given, jobs may expose only these).
        image: a named image (a backend's `images`) the lease's machine, or local jobs, run in."""
        ports = self._ports_arg(ports, "ports")
        want = self._want(backend, gpu_type, image)
        unfit = self._unfit(p, int(gpus), want)
        if unfit:
            return unfit
        d, denial = self._admit(p, gpus, hours)
        if denial:
            return denial
        want, usd_notes, denial = self._admit_usd(p, int(gpus), d.hours, want)
        if denial:
            return denial
        lid = self._insert_lease(p, gpus, d, purpose, want=want, ports=ports)
        if managed:
            self.store.update_lease(lid, managed=str(managed)[:300])
        self.schedule()
        v = self.lease_view(self.store.lease(lid))
        if d.notes or usd_notes:
            v["notes"] = d.notes + usd_notes
        return v

    # ---------------------------------------------------------------- dollars (gpulake.spend)
    def _rate(self, backend: str, gpus: int, want: tuple = ()) -> tuple[float | None, str]:
        """$/hour of a lease of `gpus` GPUs on a backend, before it is granted (an estimate for rented machines)."""
        if backend == "local":
            return self.local_rate * gpus, "config"
        if hasattr(self.runner, "rate_estimate"):
            return self.runner.rate_estimate(backend, gpus, want[1] if len(want) > 1 else None,
                                             want[2] if len(want) > 2 else None)
        return None, "unknown"

    def _lease_rate(self, l: dict) -> tuple[float | None, str] | None:
        """A granted lease's $/hour: its backend's config price, or its machine's (estimated until it exists)."""
        if not l.get("gpu_uuids"):
            return None
        if self._group(l["gpu_uuids"][0]) == "local":
            return self.local_rate * len(l["gpu_uuids"]), "config"
        r = self.runner.lease_rate(l) if hasattr(self.runner, "lease_rate") else None
        return r

    def _candidates(self, p: Principal, gpus: int, want: tuple) -> list[str]:
        """Backends that could give this request its GPUs (in one machine), in pool order."""
        sizes: dict[str, int] = {}
        for r in self.pool():
            if r["state"] == "active" and self._gpu_ok(r["uuid"], p.user, p.agent, *want,
                                                       sandboxless=p.container is None):
                b = self._group(r["uuid"])
                sizes[b] = sizes.get(b, 0) + 1
        return [b for b, n in sizes.items() if n >= gpus]

    def _estimate(self, p: Principal, gpus: int, want: tuple) -> float | None:
        """What a queued lease commits per hour: the dearest known rate among the backends it could get."""
        rates = [r for r, _ in (self._rate(b, gpus, want) for b in self._candidates(p, gpus, want)) if r is not None]
        return max(rates) if rates else None

    def usd_cap(self, user: str, agent: str = "") -> dict | None:
        return self.store.one("SELECT * FROM usd_caps WHERE user=? AND agent=?", user, agent)

    def set_usd_cap(self, user: str, agent: str = "", usd: float | None = None, window: float = 0.0) -> dict | None:
        """An admin's USD cap on an agent (agent: its name; set with the agent's token, for one run) or on a user
        (agent ''). It counts what leases cost from now on (and within `window`, if given). usd None: removed."""
        if usd is None:
            self.store.x("DELETE FROM usd_caps WHERE user=? AND agent=?", user, agent)
            return None
        if float(usd) < 0:
            raise ApiError(400, "usd must be >= 0")
        self.store.x("INSERT OR REPLACE INTO usd_caps(user,agent,usd,window,since) VALUES(?,?,?,?,?)", user, agent,
                     float(usd), float(window or 0), self.clock())
        log.info("USD cap for %s: $%.2f%s", f"{user}/{agent}" if agent else f"user {user}", float(usd),
                 f" per {window / 86400:g} d" if window else " from now on")
        return self.usd_cap(user, agent)

    def _usd_leases(self, user: str, agent: str | None, since: float) -> list[dict]:
        where = f"user=? AND (state IN {OPEN} OR (granted IS NOT NULL AND (ended IS NULL OR ended > ?)))"
        if agent is not None:
            return self.store.leases(where + " AND agent=?", user, since, agent)
        return [l for l in self.store.leases(where, user, since) if not self.policy.user_exempt(user, l["agent"])]

    def _usd_budgets(self, user: str, agent: str) -> list[tuple[str, Budget, list[dict]]]:
        """(scope, budget, leases counted) for every USD cap on this agent: the policy's `budgets: [{usd, window}]`
        for the agent and its user, and the caps an admin set (gpuctl token create --usd, gpuctl cap)."""
        now = self.clock()
        out = []
        for scope, who, lim in (("agent", agent, self.policy.agent_limits(user, agent)),
                                ("user", None, self.policy.user_limits(user, agent))):
            bs = [b for b in lim.budgets if b.usd is not None]
            if scope == "agent" or not self.policy.user_exempt(user, agent):
                cap = self.usd_cap(user, agent if scope == "agent" else "")
                if cap:
                    bs.append(Budget(0.0, cap["window"], usd=cap["usd"], since=cap["since"]))
            if bs:
                start = min(spend.window_start(b, now) for b in bs)
                ls = self._usd_leases(user, who, start if start > 0 else 0.0)
                out += [(scope, b, ls) for b in bs]
        return out

    def _usd_state(self, user: str, agent: str) -> list[tuple]:
        now = self.clock()
        out = []
        for scope, b, ls in self._usd_budgets(user, agent):
            s, c = spend.spent(ls, b, now), spend.committed(ls, now)
            out.append((scope, b, s, c, b.usd - s - c))
        return out

    def _admit_usd(self, p: Principal, gpus: int, hours: float, want: tuple) -> tuple[tuple, list[str], dict | None]:
        """USD caps: a request is admitted on the backends whose rate x hours fits what is left of every cap (free
        GPUs always fit). Returns (want, narrowed to those backends when only some fit; notes; denial)."""
        caps = self._usd_state(p.user, p.agent)
        if not caps:
            return want, [], None
        want = tuple(want) + (None,) * (3 - len(want))
        cands = self._candidates(p, gpus, want)
        rates = {b: self._rate(b, gpus, want) for b in cands}
        tight = min(c[4] for c in caps)
        ok = [b for b in cands if spend.fits(rates[b][0], hours, tight)]
        f = spend.fmt_usd
        if ok:
            notes = []
            if len(ok) < len(cands):
                notes.append(f"limited to backend {', '.join(ok)}: on {', '.join(b for b in cands if b not in ok)} "
                             f"this request would cost more than is left of your $ cap ({f(max(tight, 0))})")
                want = (ok,) + want[1:]
            unknown = [b for b in ok if rates[b][0] is None]
            if unknown:
                notes.append(f"the price on {', '.join(unknown)} is known once its machine starts; your $ cap is "
                             f"enforced as the lease's cost accrues")
            return want, notes, None
        scope, b, s, c, rem = min(caps, key=lambda x: x[4])
        rem = max(rem, 0.0)
        costs, fit_txt, fit_list = [], [], []
        for bk in cands:
            r = rates[bk][0]
            if not r:
                continue
            costs.append(f"{f(r * hours)} on {bk} ({f(r / gpus)}/GPU-h)")
            h = rem / r
            g = int(rem / (r / gpus * hours)) if hours > 0 else 0
            fit_list.append({"backend": bk, "usd_per_gpu_hour": round(r / gpus, 4),
                             "max_hours_with_these_gpus": round(h, 3), "max_gpus_for_these_hours": min(g, gpus)})
            if h >= self.policy.min_hours:
                fit_txt.append(f"{gpus} GPU(s) for {h * 60:.0f} min on {bk}")
            elif g >= 1:
                fit_txt.append(f"{g} GPU(s) for {hours:g} h on {bk}")
        msg = (f"{scope} $ cap {b.label()} would be exceeded: spent {f(s)}, committed by open leases {f(c)}, "
               f"remaining {f(rem)}; this request ({gpus} GPU x {hours:g} h) would cost {' or '.join(costs) or '?'}.")
        msg += (f" What fits now: {'; '.join(fit_txt)}." if fit_txt else
                " Nothing paid fits now" + ("; release or finish your open leases first." if c > spend.EPS else "."))
        have = {self._group(r["uuid"]) for r in self.pool() if r["state"] == "active"}
        free = [x for x in self.backend_names() if x in have and x not in cands and self._rate(x, gpus)[0] == 0]
        if free:
            msg += f" Free backends (not charged): {', '.join(free)}."
        return want, [], {"state": "denied", "reason": msg, "retryable": c > spend.EPS or bool(b.window),
                          "fits": fit_list, "budgets": self.budgets(p)}

    def _check_usd_extend(self, l: dict, hours: float) -> str | None:
        r = spend.rate(l)
        if r <= 0:
            return None
        for scope, b, s, c, rem in self._usd_state(l["user"], l["agent"]):
            if r * hours > rem + spend.EPS:
                rem = max(rem, 0.0)
                return (f"{scope} $ cap {b.label()}: extending L{l['id']} by {hours:g} h would cost "
                        f"{spend.fmt_usd(r * hours)} at {spend.fmt_usd(r)}/h, but only {spend.fmt_usd(rem)} is left "
                        f"(spent {spend.fmt_usd(s)}, committed {spend.fmt_usd(c)}): it fits {rem / r * 60:.0f} min")
        return None

    async def wait(self, p: Principal, lid, wait_s: float) -> dict:
        l = self.own_lease(p, lid)
        deadline = time.monotonic() + max(0.0, min(float(wait_s), 600))
        while l["state"] == "queued" and time.monotonic() < deadline:
            await self.wait_change(deadline - time.monotonic())
            l = self.store.lease(l["id"])
        return self.lease_view(l)

    def extend(self, p: Principal, lid, hours: float) -> dict:
        hours = as_hours(hours)
        l = self.own_lease(p, lid)
        if l["state"] != "granted":
            raise ApiError(409, f"L{l['id']} is {l['state']}, not granted")
        now = self.clock()
        waiting = len(self.store.leases("state='queued' AND gpus<=?", self.capacity()))
        d = self.policy.check_extend(l, float(hours), self._scope_leases(p.user, p.agent),
                                     self._user_leases(p.user, p.agent), waiting, now)
        if d.ok:
            why = self._check_usd_extend(l, float(hours))
            if why:
                d = Decision(False, reason=why)
        if not d.ok:
            v = self.lease_view(l)
            v.update(extended=False, reason=d.reason, retry_at=iso(d.retry_at))
            return v
        self.store.update_lease(l["id"], expires=max(l["expires"], now) + float(hours) * 3600,
                                extensions=l["extensions"] + 1, hours=l["hours"] + float(hours))
        self.notify()
        v = self.lease_view(self.store.lease(l["id"]))
        v["extended"] = True
        return v

    @staticmethod
    def _managed(l: dict | None, managed: bool, what: str):
        """refuse to end a managed lease (or its job) for a caller who does not say that it manages it"""
        if l and l.get("managed") and not managed and l["state"] in ("queued", "granted"):
            raise ApiError(409, f"{what} was not stopped: other work depends on it. {l['managed']}")

    def release(self, p: Principal, lid, managed: bool = False, bad: str = "", done: bool = False) -> dict:
        """bad: why the caller's program cannot run on this lease's machine: a rented one is then given back at once
        and its computer not rented again for a while, instead of being kept warm for the caller's next lease.
        done: the caller has no use for the machine soon: a rented one is given back at once too (nothing against it)"""
        l = self.own_lease(p, lid)
        self._managed(l, managed, f"L{l['id']}")
        if bad and l["state"] == "granted" and hasattr(self.runner, "machine_bad"):
            self.runner.machine_bad(l, bad[:300])
        if l["state"] in ("queued", "granted"):
            self.end_lease(dict(l, give_back=True) if done else l, "released", "released by agent")
            self.schedule()
        return self.lease_view(self.store.lease(l["id"]))

    def end_lease(self, l: dict, state: str, reason: str):
        now = self.clock()
        if l["state"] == "queued":
            state = "cancelled" if state == "released" else state
        self.store.update_lease(l["id"], state=state, ended=now, end_reason=reason)
        self._avoid.pop(l["id"], None)
        self._lease_notes.pop(l["id"], None)
        self._pricing.discard(l["id"])
        self._compared.pop(l["id"], None)
        for u in l["gpu_uuids"]:
            self.released_at[u] = now
        for j in self.store.jobs("lease_id=? AND state IN ('starting','running')", l["id"]):
            if j.get("expose"):   # at once, not when the job has stopped: the lease is over
                self._close_endpoints_soon(j["id"], f"L{l['id']} {state}")
            if j["container"]:
                self.spawn(self.runner.stop(j["container"]))
            elif j["state"] == "starting" and hasattr(self.runner, "abort_start") and \
                    j["id"] not in self._moving and self.runner.abort_start(j["id"], f"not started: {reason}"):
                pass   # its start raises; _start_job marks it cancelled
        for j in self.store.jobs("lease_id=? AND state='queued'", l["id"]):  # submitted, never started
            self.store.update_job(j["id"], state="cancelled", ended=now, error=f"not started: {reason}")
            self._specs.pop(j["id"], None)
            if j["snapshot"] and hasattr(self.runner, "drop_snapshot"):
                self.spawn(self.runner.drop_snapshot(j["id"]))
        if l["gpu_uuids"] and hasattr(self.runner, "lease_ended"):
            self.runner.lease_ended(l)   # e.g. a rented machine starts its keep-warm period
        log.info("L%d %s: %s", l["id"], state, reason)
        self.notify()
        if l["gpu_uuids"]:
            self._regrant_soon(l["gpu_uuids"])

    def _regrant_soon(self, uuids):
        """Hand released GPUs to queued work as soon as they are clear, not on the next tick: an exiting CUDA
        process stays visible to NVML for a moment, so the release-time view still shows the GPU busy (measured:
        0.38 s mean idle per hand-off with a 1 s tick). Re-read just those GPUs every 100 ms for up to 3 s."""
        self._regrant.update(uuids)
        if self._regrant_task is not None and not self._regrant_task.done():
            return
        try:
            self._regrant_task = self.spawn(self._regrant_loop())
        except RuntimeError:   # no event loop (direct calls in tests): the next tick does it
            self._regrant.clear()

    async def _regrant_loop(self):
        deadline = time.monotonic() + 3.0
        while self._regrant and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
            if not self._queue():
                break
            self.refresh_inventory()
            lingering = self._lingering()
            clear = {u for u in self._regrant if u not in lingering and not self._busy(u)}
            if clear:
                self._regrant -= clear
                self.schedule()
        self._regrant.clear()

    # ================================================================ scheduling
    def schedule(self):
        """FIFO by priority with EASY backfill (one reservation for the head of the queue)."""
        now = self.clock()
        pool = [r["uuid"] for r in self.pool() if r["state"] == "active"]
        held = self._held()
        lingering = self._lingering()
        free = [u for u in pool if u not in held and self._allocatable(u, now, lingering)]
        sizes: dict[str, int] = {}
        for u in pool:
            sizes[self._group(u)] = sizes.get(self._group(u), 0) + 1
        cap = max(sizes.values(), default=0)   # the most GPUs one lease can get (one backend / machine)
        queued = self._queue()
        self.eta = {}
        shadow, extra = None, 0
        for l in queued:
            n = l["gpus"]
            if n > cap:
                self.end_lease(l, "cancelled", f"the pool now has only {cap} GPU(s) on one machine")
                continue
            pick = self._fit(free, n, l)
            if not pick and self._sold_out(l, free):
                continue   # waits for the market, not for GPUs others hold: it holds nobody up
            if shadow is None:
                if pick:
                    self._grant(l, pick, now)
                    free = [u for u in free if u not in pick]
                    continue
                shadow, extra = self._shadow(n, len(free), now, set(pool), lingering)
                self.eta[l["id"]] = shadow
                continue
            if pick:
                if now + l["hours"] * 3600 <= shadow:
                    self._grant(l, pick, now)
                    free = [u for u in free if u not in pick]
                elif n <= extra:
                    extra -= n
                    self._grant(l, pick, now)
                    free = [u for u in free if u not in pick]

    def _group(self, uuid: str) -> str:
        return self.runner.group(uuid) if hasattr(self.runner, "group") else "local"

    def _fit(self, free: list[str], n: int, l: dict | None = None) -> list[str] | None:
        """n free GPUs that one lease may combine, i.e. on one backend the lease's agent may use; None if none fit.
        Pool order, or the backends' `priority` and then their price (_place), except that a backend may rank its
        GPUs for the lease (a rented machine still warm for this agent first; one warm for another agent last, so it
        is not given up needlessly)."""
        place = {}
        if l and self.priority is not None:
            place = self._place(free, n, l)
            if place is None:
                return None      # (the price lists are being read: _on_market schedules again)
        if l:
            avoid = self._avoid.get(l["id"], ())
            ok = [u for u in free if self._lease_gpu_ok(l, u) and self._rentable(l, u)]
            # GPUs it was just lost on: others first, but not at the price of waiting (on a rented backend the
            # same slot means a new machine anyway)
            free = sorted(ok, key=lambda u: (u in avoid, place.get(self._group(u), 0)))
        if l and hasattr(self.runner, "preference"):
            free = sorted(free, key=lambda u: self.runner.preference(l, u))   # stable: pool order within a rank
        by: dict[str, list[str]] = {}
        for u in free:
            g = by.setdefault(self._group(u), [])
            g.append(u)
            if len(g) == n:
                return g
        return None

    def _place(self, free: list[str], n: int, l: dict) -> dict[str, int] | None:
        """backend -> its place for this lease: by `priority`, then price now (RemoteBackend.price_now). None while
        the price list of a backend that may come first is still being read, unless a machine is up for the lease:
        the backend that answers first must not win for that alone."""
        by: dict[str, list[str]] = {}
        for u in free:
            if self._lease_gpu_ok(l, u):
                by.setdefault(self._group(u), []).append(u)
        by = {b: us for b, us in by.items() if len(us) >= n}
        self._pricing.discard(l["id"])
        self._compared.pop(l["id"], None)
        if len(by) < 2:
            return {}
        pr = {b: self.priority.get(b, 100.0) for b in by}
        warm = hasattr(self.runner, "ready_for") and any(self.runner.ready_for(l, u) for us in by.values() for u in us)
        if not warm and hasattr(self.runner, "reading_prices"):
            reading = {b for b in by if self.runner.reading_prices(l, b)}
            sure = [pr[b] for b, us in by.items() if b not in reading and sum(self._rentable(l, u) for u in us) >= n]
            if any(pr[b] <= min(sure, default=pr[b]) for b in reading):
                self._pricing.add(l["id"])
                return None
        now = {b: (self.runner.price_now(l, b) if hasattr(self.runner, "price_now") else None) or
                  {"rank": (0, 0, 0.0), "usd_per_hour": self.local_rate * n, "gpu_type": None} for b in by}
        order = sorted(by, key=lambda b: (pr[b], now[b]["rank"]))      # (stable: pool order when all is equal)
        if not warm:
            self._compared[l["id"]] = [{"backend": b, "priority": pr[b], "gpu_type": now[b]["gpu_type"],
                                        "usd_per_hour": now[b]["usd_per_hour"]} for b in order]
        return {b: i for i, b in enumerate(order)}

    def _queue(self) -> list[dict]:
        """Queued leases in service order: priority, then time (re)queued."""
        return sorted(self.store.leases("state='queued'"),
                      key=lambda l: (-l["priority"], l["queued_at"] or l["created"], l["id"]))

    def _shadow(self, need: int, nfree: int, now: float, pool: set, lingering=()) -> tuple[float, int]:
        events = [(max(l["expires"], now), sum(1 for u in l["gpu_uuids"] if u in pool))
                  for l in self.store.leases("state='granted'")]
        events += [(now + self.own_leftover, 1) for u in lingering if u in pool]
        events.sort()
        avail = nfree
        for t, k in events:
            avail += k
            if avail >= need:
                return t, avail - need
        return math.inf, 0  # can't be satisfied from leases alone (foreign use): no reservation

    def _grant(self, l: dict, uuids: list[str], now: float):
        dl = self.policy.claim_deadline
        if l.get("autorun_job"):  # submitted job: the coordinator itself claims the grant and starts the job
            self.store.update_lease(l["id"], state="granted", gpu_uuids=uuids, assigned=now, granted=now,
                                    claimed=now, expires=now + l["hours"] * 3600, last_active=now,
                                    notified_key=f"granted:{l['missed_claims']}")
            log.info("L%d granted %s to %s/%s for J%d", l["id"], uuids, l["user"], l["agent"], l["autorun_job"])
            self._granted_hook(l["id"])
            self.spawn(self._autostart(l["id"]))
            self.notify()
            return
        if dl > 0:  # unclaimed until the agent hears about it; provisional expiry covers the deadline
            self.store.update_lease(l["id"], state="granted", gpu_uuids=uuids, assigned=now, granted=None,
                                    claimed=None, expires=now + dl + l["hours"] * 3600, last_active=now)
        else:
            self.store.update_lease(l["id"], state="granted", gpu_uuids=uuids, assigned=now, granted=now,
                                    claimed=now, expires=now + l["hours"] * 3600, last_active=now)
        log.info("L%d granted %s to %s/%s", l["id"], uuids, l["user"], l["agent"])
        self._granted_hook(l["id"])
        self.notify()

    def _granted_hook(self, lid: int):
        if hasattr(self.runner, "lease_granted"):
            self.runner.lease_granted(self.store.lease(lid))
        self._price(self.store.lease(lid))

    def _price(self, l: dict):
        """Keep a granted lease's rate current: its backend's price, then its machine's once that exists."""
        r = self._lease_rate(l)
        if r is None:
            return
        rate, src = r
        if rate is None and l.get("usd_per_hour") is not None:
            return   # (keep the estimate it was admitted with until the machine's price is known)
        if (rate, src) != (l.get("usd_per_hour"), l.get("usd_rate_src")):
            self.store.update_lease(l["id"], usd_per_hour=rate, usd_rate_src=src)
            if rate is not None and l.get("usd_per_hour") is not None and abs(rate - l["usd_per_hour"]) > 1e-9:
                log.info("L%d: $%.4f/h (%s)", l["id"], rate, src)
        once = self.runner.lease_once(l) if hasattr(self.runner, "lease_once") else None
        if once and once != l.get("usd_once"):
            self.store.update_lease(l["id"], usd_once=once)
            log.info("L%d: $%.3f once (its machine's download)", l["id"], once)

    def _enforce_usd(self, now: float):
        """USD caps on running leases. When what the paid leases of a cap's scope will cost by their expiry would go
        past the cap, they are cut short to the time the cap is reached (their agent is told, and jobs that asked
        for a pre-expiry signal get it before then); once spent reaches the cap they are reclaimed (queued paid
        leases of the scope are cancelled). Leases of rate 0 are never touched."""
        paid = [l for l in self.store.leases("state='granted'") if spend.rate(l) > 0]
        done = set()
        for u, a in sorted({(l["user"], l["agent"]) for l in paid}):
            for scope, b, ls in self._usd_budgets(u, a):
                key = (scope, u, a if scope == "agent" else "", b.label())
                if key in done:
                    continue
                done.add(key)
                s = spend.spent(ls, b, now)
                if s >= b.usd - spend.EPS:
                    why = f"{scope} $ cap {b.label()} reached (spent {spend.fmt_usd(s)})"
                    for l in ls:
                        cur = self.store.lease(l["id"])
                        if cur["state"] in ("queued", "granted") and spend.rate(cur) > 0:
                            self.end_lease(cur, "reclaimed" if cur["state"] == "granted" else "cancelled", why)
                    continue
                running = [l for l in ls if l["state"] == "granted" and spend.rate(l) > 0 and l["claimed"] is not None]
                bn = spend.burn(running)
                if not running or bn <= 0:
                    continue
                if s + spend.committed(running, now) <= b.usd + spend.EPS:
                    continue
                t_cap = now + (b.usd - s) / bn * 3600
                for l in running:
                    if l["expires"] > t_cap + 1:
                        note = (f"L{l['id']} now ends at {iso(t_cap)[11:16]} (was {iso(l['expires'])[11:16]}): the "
                                f"{scope} $ cap {b.label()} is reached then at the rate your paid leases cost "
                                f"({spend.fmt_usd(bn)}/h; spent {spend.fmt_usd(s)} so far). Save your work before; "
                                f"it is stopped at the cap.")
                        self.store.update_lease(l["id"], expires=t_cap, cap_note=note, cap_notified=0)
                        log.info("L%d (%s/%s): cut to %s by the %s $ cap %s", l["id"], l["user"], l["agent"],
                                 iso(t_cap), scope, b.label())
                        self.notify()

    # ================================================================ enforcement loop
    async def tick(self):
        now = self.clock()
        if hasattr(self.runner, "tick"):
            try:
                await self.runner.tick()
            except Exception:
                log.exception("backend tick failed")
        self.refresh_inventory()
        await self._check_contention(now)
        running_by_lease: dict[int, int] = {}
        for j in self.store.jobs("state IN ('starting','running')"):
            running_by_lease[j["lease_id"]] = running_by_lease.get(j["lease_id"], 0) + 1
            if not j["detach"] and j["state"] == "running" and self.attached.get(j["id"], 0) == 0:
                since = self.detached_at.setdefault(j["id"], now)
                if now - since >= self.runner.attach_grace and j["container"]:
                    log.info("J%d: client detached for %.0fs; stopping", j["id"], now - since)
                    self.detached_at[j["id"]] = math.inf
                    self.spawn(self.runner.stop(j["container"]))
        for l in self.store.leases("state='granted'"):
            self._price(l)
        self._enforce_usd(now)
        self._send_expiry_signals(now)
        self._move_off_booting()
        for l in self.store.leases("state='granted'"):
            if l["claimed"] is None:
                if now - l["assigned"] >= self.policy.claim_deadline:
                    self._missed_claim(l, now)
                continue
            # only the lease's own work counts: another user's process on its GPUs must not keep it alive
            if running_by_lease.get(l["id"]) or l["id"] in self._own_active:
                self.store.update_lease(l["id"], last_active=now)
                l["last_active"] = now
            limit = self._idle_limit(l)
            aj = l.get("autorun_job")
            if aj and hasattr(self.runner, "booting_since") and self.runner.booting_since(aj) is not None:
                continue   # its machine is still starting: that time is not the job's (the clock moves on start)
            if l["id"] in self._launching.values():
                continue   # one of its jobs is being started (snapshot, `docker run`): the clock moves when it runs
            if now >= l["expires"] + self.policy.expiry_grace:
                self.end_lease(l, "expired", "lease time (plus grace) ran out")
            elif now - (l["last_active"] or l["granted"]) >= limit:
                self.end_lease(l, "reclaimed", f"idle (no jobs, no GPU activity) for {limit/60:.0f} min"
                               + (" while others were waiting for its GPUs" if limit < self.policy.idle_reclaim
                                  else ""))
        self._sample(now, running_by_lease)
        held = self._held()
        for r in self.pool():
            if r["state"] == "draining" and r["uuid"] not in held:
                self.store.x("DELETE FROM pool WHERE uuid=?", r["uuid"])
                log.info("pool: drained and removed %s", r["uuid"])
        if time.monotonic() - self._last_liveness > 30:
            self._last_liveness = time.monotonic()
            await self._sandbox_liveness()
            self._prune_files(now)
            if hasattr(self.runner, "prune_logs"):
                self.runner.prune_logs()
            if hasattr(self.runner, "prune_snapshots"):
                await self.runner.prune_snapshots(
                    keep={j["id"] for j in self.store.jobs("state='queued' AND snapshot=1")})
        self.schedule()

    def _sample(self, now: float, running_by_lease: dict[int, int]):
        """Record each pool GPU's SM utilization, its lease and whether a job runs there (gpuctl report)."""
        if self.sample_every <= 0 or now - self._last_sample < self.sample_every:
            return
        self._last_sample = now
        lease_of = {u: l["id"] for l in self.store.leases("state='granted'") for u in l["gpu_uuids"]}
        for r in self.pool():
            g = self.gpus.get(r["uuid"])
            if g is None:
                continue
            lid = lease_of.get(r["uuid"])
            self.store.x("INSERT INTO gpu_samples(t,uuid,util,mem_mib,lease_id,job) VALUES(?,?,?,?,?,?)", now,
                         r["uuid"], getattr(g, "util", None), getattr(g, "mem_used_mib", None), lid,
                         int(bool(lid and running_by_lease.get(lid))))
        if now - self._last_sample_prune > 3600:
            self._last_sample_prune = now
            self.store.x("DELETE FROM gpu_samples WHERE t < ?", now - self.sample_keep)

    def report(self, t0: float, t1: float, user: str | None = None) -> dict:
        from .report import usage_report
        pool = {r["uuid"]: getattr(self.gpus.get(r["uuid"]), "index", r["idx"]) for r in self.pool()}
        return usage_report(self.store, pool, t0, t1, user)

    async def _check_contention(self, now: float):
        """Find processes on granted leases' GPUs that are not the lease's own jobs (other users, other
        containers, host processes) and keep the per-lease contention record up to date."""
        dt_ = 0.0 if self._contention_t is None else min(max(now - self._contention_t, 0.0), 60.0)
        self._contention_t = now
        leases = self.store.leases("state='granted'")
        pids = sorted({pid for l in leases for u in l["gpu_uuids"]
                       for pid, _ in getattr(self.gpus.get(u), "procs", [])})
        try:
            owner = await self.runner.attribute(pids) if pids else {}
        except Exception as e:  # can't tell ours from theirs: better no verdict than a false alarm
            log.warning("GPU process attribution failed: %s", e)
            return
        own_active = set()
        hidden: dict[str, float] = {}  # uuid -> since when its memory is in use with no process visible
        for l in leases:
            lid, found = l["id"], []
            for u in l["gpu_uuids"]:
                g = self.gpus.get(u)
                if g is None:
                    continue
                # a process that exited between the NVML listing and its attribution is nobody's: counting
                # it as foreign would make the GPU sit out a settle period after this lease for nothing
                procs = [(p, m) for p, m in g.procs if owner.get(p) != GONE]
                # (a host token's lease on a remote machine is not cooperative: only its jobs run there)
                coop = l["sandbox"] is None and self._group(u) == "local"
                if coop:
                    # cooperative lease (host token): the agent runs on the GPU directly, so its processes
                    # can't be told apart from anyone else's; all of them count as its own, except other
                    # leases' job containers
                    mine = [(p, m) for p, m in procs if owner.get(p) in (None, lid)]
                else:
                    mine = [(p, m) for p, m in procs if owner.get(p) == lid]
                other = [(p, m) for p, m in procs if (p, m) not in mine]
                if mine:
                    own_active.add(lid)
                if other:
                    mem = sum(m for _, m in other if m > 0)
                    if mem == 0:  # NVML did not report per-process memory
                        mem = max(g.mem_used_mib - sum(m for _, m in mine if m > 0), 0)
                    found.append({"gpu": g.index, "uuid": u, "processes": len(other), "mem_mib": mem})
                elif not g.procs and g.mem_used_mib >= self.busy_mem and not coop:
                    # memory in use but no process visible (e.g. one in a PID namespace NVML can't map).
                    # The same shows for a moment while a CUDA process starts or exits (e.g. the lease's own
                    # job running nvcc -arch=native, ncu, nsys), so only a lasting state counts.
                    since = hidden.setdefault(u, self._hidden_since.get(u, now))
                    if now - since >= self.hidden_grace:
                        found.append({"gpu": g.index, "uuid": u, "processes": None, "mem_mib": g.mem_used_mib})
            if found:
                for f in found:
                    self.foreign_at[f["uuid"]] = now  # after this lease, the GPU must settle before a re-grant
                upd = {"foreign_json": json.dumps(found)}
                if l["foreign_since"] is None:
                    upd["foreign_since"] = now
                    log.warning("L%d (%s/%s): GPU %s also used outside the lease (%s)", lid, l["user"], l["agent"],
                                [f["gpu"] for f in found], ", ".join(f"{f['mem_mib']} MiB" for f in found))
                    for u in l["gpu_uuids"]:  # evidence, to tell real sharing from misattribution
                        for pid, mem in getattr(self.gpus.get(u), "procs", []):
                            if owner.get(pid) != lid:
                                log.warning("  pid %s (%s MiB) owner=%s: %s", pid, mem, owner.get(pid), _proc_info(pid))
                else:
                    upd["contended_s"] = l["contended_s"] + dt_
                self.store.update_lease(lid, **upd)
            elif l["foreign_since"] is not None:
                self.store.update_lease(lid, foreign_since=None, foreign_json=None,
                                        contended_s=l["contended_s"] + dt_)
                log.info("L%d: GPUs no longer shared (%.0f s contended in total)", lid, l["contended_s"] + dt_)
        self._own_active = own_active
        self._hidden_since = hidden

    @staticmethod
    def _foreign_text(l: dict) -> str:
        fs = json.loads(l["foreign_json"] or "[]")
        parts = [f"GPU {f['gpu']} ({f['mem_mib'] / 1024:.1f} GB"
                 + (f", {f['processes']} process{'es' if f['processes'] != 1 else ''}" if f["processes"] else "")
                 + ")" for f in fs]
        return (f"L{l['id']}: {', '.join(parts)} also in use by a process outside this lease (another user or "
                f"container) since {iso(l['foreign_since'])}. Memory and timings on {'it' if len(fs) == 1 else 'them'} "
                "may be affected. Keep going, or release the lease and request again (the coordinator will not "
                "re-grant a GPU until it has been free for a while).")

    def _missed_claim(self, l: dict, now: float):
        missed = l["missed_claims"] + 1
        self.store.update_lease(l["id"], missed_claims=missed)
        mins = self.policy.claim_deadline / 60
        if missed >= 2:
            self.end_lease(self.store.lease(l["id"]), "cancelled",
                           f"GPUs were granted twice but not claimed within {mins:g} min either time")
            return
        for u in l["gpu_uuids"]:
            self.released_at[u] = now
        self.store.update_lease(l["id"], state="queued", gpu_uuids=[], assigned=None, expires=None,
                                queued_at=now)
        log.info("L%d: grant not claimed within %g min; back to the end of the queue", l["id"], mins)
        self.notify()

    def _send_expiry_signals(self, now: float):
        """Send each opted-in job its signal once per expiry time (again after an extension)."""
        for j in self.store.jobs("state='running' AND notify_signal IS NOT NULL"):
            l = self.store.lease(j["lease_id"])
            if (l is None or l["state"] != "granted" or not j["container"] or now - j["created"] < 5
                    or now < l["expires"] - j["notify_before"] or j["notified_expires"] == l["expires"]):
                continue
            self.store.update_job(j["id"], notified_expires=l["expires"])
            log.info("J%d: sending %s (L%d expires in %.0fs)", j["id"], j["notify_signal"], l["id"],
                     l["expires"] - now)
            self.spawn(self.runner.signal(j["container"], j["notify_signal"]))

    async def _sandbox_liveness(self):
        """Release leases of agents whose (pinned) sandbox container is gone."""
        for t in self.store.q("SELECT * FROM tokens WHERE revoked=0 AND container IS NOT NULL"):
            if not self.store.leases(f"user=? AND agent=? AND state IN {OPEN}", t["user"], t["agent"]):
                continue
            sb = await self.sandbox(t["container"], max_age=0)
            if sb is None or not sb.running:
                for l in self.store.leases(f"user=? AND agent=? AND state IN {OPEN}", t["user"], t["agent"]):
                    self.end_lease(l, "revoked", f"sandbox {t['container']} is gone")

    async def reconcile(self):
        """After a restart: re-attach to running job containers, clean up the rest."""
        for l in self.store.leases("state='granted'"):
            self._granted_hook(l["id"])   # cloud backends: find (or rent again) the lease's machine
        conts = await self.runner.list_job_containers()
        for j in self.store.jobs("state IN ('starting','running')"):
            c = conts.pop(j["id"], None)
            l = self.store.lease(j["lease_id"])
            if c and c[1] and l and l["state"] == "granted":
                await self.runner.reattach(j["id"], c[0])
                log.info("reattached J%d (%s)", j["id"], c[0])
                if j.get("expose") and j["state"] == "running":
                    self._open_endpoints_soon(j["id"], reopen=True)
            else:
                if c:
                    await self.runner.remove(c[0])
                self.store.update_job(j["id"], state="lost", ended=self.clock(), error="lost across restart")
        for jid, (name, _) in conts.items():
            await self.runner.remove(name)
        # endpoints of jobs that are no longer running (ended while the coordinator was down, or lost): close what
        # may be left of them
        for j in self.store.jobs("endpoints IS NOT NULL AND state NOT IN ('queued','starting','running')"):
            if any(r.get("state") in ("ready", "opening") for r in self._ep_recs(j["id"]).values()):
                self._close_endpoints_soon(j["id"], "the job is no longer running")
        for l in self.store.leases("state='granted' AND autorun_job IS NOT NULL"):
            j = self.store.job(l["autorun_job"])
            if j and j["state"] == "queued":
                self.spawn(self._autostart(l["id"]))

    async def run(self):
        await self.reconcile()
        while True:
            try:
                await self.tick()
            except Exception:
                log.exception("tick failed")
            await asyncio.sleep(self.tick_s)

    # ================================================================ jobs
    async def submit_job(self, p: Principal, lid, argv: list[str], cwd: str | None = None,
                         env: dict | None = None, user: str | None = None, detach: bool = False,
                         notify_signal: str | None = None, notify_before: float | None = None,
                         snapshot: bool | None = None, sync=None, expose=None, workspace: bool | None = None,
                         files: str | None = None, outputs=None) -> dict:
        """notify_signal: opt-in signal (e.g. USR1) sent to the job's main process notify_before seconds
        before the lease expires, so it can checkpoint. Unhandled, most signals terminate a process.
        snapshot: start the job from a snapshot of the sandbox's filesystem (default: runner.snapshot).
        expose: TCP ports of the job to open as endpoints (URLs in the job's view) while it runs.
        workspace=False (always for a host token): the job runs on the lease's remote machine in its image, with
        no sandbox files copied; files (an upload id, POST /v1/files) is unpacked in its working directory, and
        outputs (paths relative to it) are brought back when it exits (GET /v1/jobs/J/outputs)."""
        expose = self._ports_arg(expose, "expose")
        workspace, files, outputs = self._job_mode(p, workspace, files, outputs, sync)
        l = self.own_lease(p, lid)
        if l["state"] == "queued" and l["id"] in self._lease_notes:
            # the coordinator moved this lease (its machine was lost): wait for its new GPUs, then run there
            deadline = time.monotonic() + 900
            while l["state"] == "queued" and time.monotonic() < deadline:
                await self.wait_change(min(5.0, deadline - time.monotonic()))
                l = self.store.lease(l["id"])
            if l["state"] == "granted":
                l = self._claim(l)
        if l["state"] != "granted":
            raise ApiError(409, f"L{l['id']} is {l['state']}"
                           + (f" ({self._lease_notes[l['id']]})" if l["id"] in self._lease_notes else "")
                           + "; request GPUs first")
        if l["autorun_job"]:
            raise ApiError(409, f"L{l['id']} only runs the submitted job J{l['autorun_job']} and ends with it; "
                                "submit another job, or request a lease")
        if not argv or not all(isinstance(a, str) for a in argv):
            raise ApiError(400, "argv must be a non-empty list of strings")
        if expose:
            self._check_expose(l, expose)
        if notify_signal:
            notify_signal = norm_signal(notify_signal)
            notify_before = float(notify_before if notify_before is not None else self.notify_before)
            if not 0 < notify_before <= 3600:
                raise ApiError(400, "notify_before must be in (0, 3600] seconds")
        else:
            notify_signal, notify_before = None, None
        env_wins = True   # (False below if the job gets only its sandbox's environment)
        if not workspace:
            if not l["gpu_uuids"] or self._group(l["gpu_uuids"][0]) == "local":
                raise ApiError(400, self._local_no_workspace(p, l))
            sb, user, warnings = None, None, []
            cwd = self._machine_cwd(cwd)
            if snapshot:
                warnings.append("--snapshot does not apply: a job without a workspace runs in the machine's image "
                                "and gets only its `files`")
            snapshot, env = False, dict(env or {})   # (only what the caller set for the job: no sandbox env)
        else:
            if not p.container:
                raise ApiError(400, "cannot run jobs: this token is not bound to a sandbox container "
                                    "(jobs are started next to the calling container)")
            sb = await self.sandbox(p.container, max_age=0)
            if sb is None or not sb.running:
                raise ApiError(409, f"sandbox container {p.container!r} is not running")
            cwd = cwd or sb.workdir
            asked_snapshot = snapshot
            snapshot = self._snapshot_choice(snapshot, env, sb)
            warnings = self._cwd_warnings(cwd, sb, snapshot)
            if l["gpu_uuids"] and self._group(l["gpu_uuids"][0]) != "local":
                warnings = []   # a remote job copies its working directory: the local-sharing warnings don't apply
            elif l.get("image"):
                if asked_snapshot:
                    warnings.append(f"--snapshot does not apply: the job runs in image {l['image']!r}, not your "
                                    f"sandbox's (it sees your sandbox's mounted volumes)")
                snapshot = False
            if env is None:
                env, env_wins = dict(e.split("=", 1) for e in sb.env if "=" in e), False
            # A sandbox that runs as a non-root user can't ask for another user (e.g. root) in its jobs.
            if user is None or (sb.user and sb.user.split(":")[0] not in ("0", "root")):
                user = sb.user
        now = self.clock()
        jid = self.store.x("INSERT INTO jobs(lease_id,user,agent,argv,cwd,detach,state,created,started,"
                           "notify_signal,notify_before,snapshot,expose,workspace,files,outputs) "
                           "VALUES(?,?,?,?,?,?,'starting',?,?,?,?,?,?,?,?,?)",
                           l["id"], p.user, p.agent, json.dumps(argv), cwd, int(bool(detach)), now, now,
                           notify_signal, notify_before, int(snapshot), json.dumps(expose) if expose else None,
                           int(workspace), files, json.dumps(outputs) if outputs else None)
        if cwd is None:
            cwd = f"{JOB_WORK}/J{jid}"
            self.store.update_job(jid, cwd=cwd)
        self.store.update_lease(l["id"], last_active=now)
        sync = self._sync_paths(sync)
        for attempt in range(3):
            only = not self.store.jobs("lease_id=? AND id<>? AND state IN ('starting','running')", l["id"], jid)
            ok = await self._start_job(l, jid, sb, argv, cwd, env, user, snapshot, sync=sync, requeue=only,
                                       env_wins=env_wins)
            if ok != "requeue":
                break
            # its rented machine could not be had: the same lease gets other GPUs, and the job starts there
            nl = await self._regrant_elsewhere(self.store.lease(l["id"]), f"J{jid}: its machine is unavailable")
            if nl is None:
                self.store.update_job(jid, state="failed", ended=self.clock(),
                                      error="the machine behind this lease's GPUs is unavailable, and no other GPUs "
                                            "were free in time: request again")
                ok = False
                break
            l = nl
            self.store.update_job(jid, started=self.clock())
            warnings.append(f"L{l['id']} moved to {', '.join(self._gpu_label(u) for u in l['gpu_uuids'])}: its first "
                            f"machine could not be had")
        if ok == "requeue":
            self.store.update_job(jid, state="failed", ended=self.clock(), error="no machine could be had")
            ok = False
        if not ok:
            v = self.job_view(self.store.job(jid))
            v["warnings"] = warnings
            return v
        t = self._ep_tasks.get(jid)
        if t is not None:   # the endpoints usually open in a second or two: answer with their URLs
            await asyncio.wait({t}, timeout=self.ep_reply_wait)
        v = self.job_view(self.store.job(jid))
        v["warnings"] = warnings + self.lease_view(self.store.lease(l["id"]))["warnings"]
        note = self.runner.job_note(jid) if hasattr(self.runner, "job_note") else None
        if note:
            v["notes"] = [note]
        if expose:
            v.setdefault("notes", []).append(ENDPOINT_NOTE)
        return v

    # ---------------------------------------------------------------- jobs without a workspace (gpulake.files)
    def _job_mode(self, p: Principal, workspace, files, outputs, sync=None) -> tuple[bool, str | None, list[str]]:
        """(workspace, upload id, outputs) of a job, checked. A host token has no sandbox: its jobs never have a
        workspace. A sandbox token's job has one unless it asks for none (or gives files / outputs)."""
        try:
            outputs = jobfiles.check_outputs(outputs)
        except jobfiles.FilesError as e:
            raise ApiError(e.status, e.msg) from None
        if workspace is not None and not isinstance(workspace, bool):
            raise ApiError(400, "workspace must be true or false")
        if files is not None and (not isinstance(files, str) or not files.strip()):
            raise ApiError(400, "files must be the id of an upload (POST /v1/files; `gpurun --file` does it)")
        files = files.strip() if files else None
        if p.container is None:
            if workspace:
                raise ApiError(400, "a host token has no sandbox workspace to copy: its jobs run in the lease "
                                    "machine's image; send inputs as `files` and get results back as `outputs`")
            workspace = False
        elif workspace is None:
            workspace = not (files or outputs)
        elif workspace and (files or outputs):
            raise ApiError(400, "files and outputs are for jobs without a workspace (workspace: false, "
                                "`--no-workspace`); a workspace job copies its working directory to the machine "
                                "and back")
        if not workspace and sync:
            raise ApiError(400, "sync copies sandbox directories: a job without a workspace takes `files` instead")
        if files:
            self._upload(p, files)
        return workspace, files, outputs

    @staticmethod
    def _machine_cwd(cwd) -> str | None:
        if cwd is None or cwd == "":
            return None   # JOB_WORK/J<id>, once the job has its id
        if not isinstance(cwd, str) or not cwd.startswith("/") or "\n" in cwd or ".." in cwd.split("/"):
            raise ApiError(400, "cwd of a job without a workspace must be an absolute path on the machine "
                                f"(default: {JOB_WORK}/J<id>, a new directory)")
        return cwd.rstrip("/") or "/"

    def _local_no_workspace(self, p: Principal, l: dict) -> str:
        remotes = [b for b in self.backend_names() if b != "local"]
        where = (f"request a lease on a remote backend ({', '.join(remotes)}; `--backend NAME`, with `--image NAME` "
                 f"for the server image), or `gpurun submit`, which picks one" if remotes else
                 "this server has no remote backends; to run image jobs on its own GPUs, give them to a "
                 "`provider: docker` backend (`gpus: [0, 1]`) instead of the local pool (README: host-process jobs)")
        if p.container is None:
            return (f"L{l['id']} is on this host's GPUs, which a host token uses directly (a cooperative lease: run "
                    f"your program on them yourself). A host token's jobs run on remote machines, in the lease's "
                    f"image, without a workspace: {where}")
        return (f"a job without a workspace (files / outputs / --no-workspace) runs on a remote machine, but L{l['id']} "
                f"is on this host's GPUs, where a job sees your sandbox's files anyway: run it with your workspace, "
                f"or {where}")

    def _upload(self, p: Principal, fid: str) -> dict:
        u = self.store.one("SELECT * FROM uploads WHERE id=?", fid)
        if not u or u["user"] != p.user or u["agent"] != p.agent:
            raise ApiError(404, f"no uploaded files {fid!r} for this agent (an upload no job uses is deleted after "
                                f"{self.files_ttl / 60:.0f} min)")
        return u

    async def upload_files(self, p: Principal, content) -> dict:
        """A job's input files: an uncompressed tar streamed in (at most runner.files_max_mb), kept until no job
        uses it any more (files_ttl after its last use)."""
        os.makedirs(self.upload_dir, mode=0o700, exist_ok=True)
        fid = jobfiles.new_id()
        path = os.path.join(self.upload_dir, fid + ".tar")
        try:
            n = await jobfiles.receive(content, path, self.files_max)
            entries, _ = await asyncio.get_running_loop().run_in_executor(None, jobfiles.check_tar, path)
        except jobfiles.FilesError as e:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise ApiError(e.status, e.msg) from None
        self.store.x("INSERT INTO uploads(id,user,agent,path,bytes,entries,created) VALUES(?,?,?,?,?,?,?)", fid,
                     p.user, p.agent, path, n, entries, self.clock())
        log.info("%s/%s uploaded %s: %d entries, %.1f MiB", p.user, p.agent, fid, entries, n / 2**20)
        return {"files": fid, "bytes": n, "entries": entries, "max_bytes": self.files_max,
                "hint": f"pass it as `files` with a job without a workspace; unpacked in the job's working directory. "
                        f"Deleted {self.files_ttl / 60:.0f} min after its last use"}

    def _files_path(self, fid: str | None) -> str | None:
        """The tar of an upload a job uses (marked used now); RunnerError if it is gone."""
        if not fid:
            return None
        u = self.store.one("SELECT * FROM uploads WHERE id=?", fid)
        if not u or not os.path.exists(u["path"]):
            raise RunnerError(f"the job's uploaded files {fid} are gone (deleted {self.files_ttl / 60:.0f} min after "
                              f"their last use): upload them again")
        self.store.x("UPDATE uploads SET used=? WHERE id=?", self.clock(), fid)
        return u["path"]

    def outputs_path(self, jid: int) -> str:
        """(Remote backends write j<id>.outputs.tar and .json in the log directory: gpulake.remote._fetch_outputs.)"""
        return os.path.join(os.path.expanduser(self.cfg["server"]["log_dir"]), f"j{jid}.outputs.tar")

    def outputs_file(self, p: Principal, jid) -> tuple[str, dict]:
        """(path of the tar, info) of a job's outputs, for download."""
        j = self.own_job(p, jid)
        if not j.get("outputs"):
            raise ApiError(404, f"J{j['id']} declared no outputs (`--output PATH`, outputs=[...])")
        if j["state"] in ("queued", "starting", "running"):
            raise ApiError(409, f"J{j['id']} is {j['state']}: its outputs are collected when it exits")
        info = json.loads(j["outputs_info"]) if j.get("outputs_info") else {}
        path = self.outputs_path(j["id"])
        if info.get("state") != "ready" or not os.path.exists(path):
            raise ApiError(404, f"J{j['id']} has no outputs to download: "
                                + (info.get("note") or info.get("state") or "none were collected"))
        return path, dict(info, job_id=f"J{j['id']}")

    def _collect_outputs_info(self, j: dict, code):
        """After a job ended: what its runner brought back of its outputs (written next to the tar)."""
        if not j.get("outputs"):
            return
        info = None
        try:
            with open(os.path.splitext(self.outputs_path(j["id"]))[0] + ".json") as f:
                info = json.load(f)
        except (OSError, ValueError):
            pass
        if info is None:
            info = {"state": "none", "note": "the job did not exit normally (its machine was lost or it was stopped "
                                             "before it ran): nothing was collected" if code is None else
                                     "nothing was collected"}
        self.store.update_job(j["id"], outputs_info=json.dumps(info))

    def _prune_files(self, now: float):
        """Uploads no queued or running job needs, unused for files_ttl; outputs older than outputs_keep."""
        for u in self.store.q("SELECT * FROM uploads"):
            if now - max(u["created"], u["used"] or 0) < self.files_ttl:
                continue
            if self.store.jobs("files=? AND state IN ('queued','starting','running')", u["id"]):
                continue
            try:
                os.unlink(u["path"])
            except OSError:
                pass
            self.store.x("DELETE FROM uploads WHERE id=?", u["id"])
            log.info("deleted upload %s of %s/%s (unused)", u["id"], u["user"], u["agent"])
        for j in self.store.jobs("outputs_info IS NOT NULL AND ended IS NOT NULL AND ended < ? "
                                 "AND outputs_info LIKE '%\"ready\"%'", now - self.outputs_keep):
            try:
                os.unlink(self.outputs_path(j["id"]))
            except OSError:
                pass
            info = dict(json.loads(j["outputs_info"]), state="expired",
                        note=f"deleted {self.outputs_keep / 3600:g} h after the job ended")
            self.store.update_job(j["id"], outputs_info=json.dumps(info))

    @staticmethod
    def _sync_paths(sync) -> list[str]:
        """Extra sandbox directories a job on a rented machine copies up and back (e.g. a grader's /tests and
        /logs/verifier); jobs on this host see the sandbox's files anyway."""
        if not sync:
            return []
        if not isinstance(sync, list) or len(sync) > 8 or not all(isinstance(x, str) and x.startswith("/")
                                                                  and ".." not in x.split("/") for x in sync):
            raise ApiError(400, "sync must be a list of up to 8 absolute paths")
        return [x.rstrip("/") or "/" for x in sync if x.rstrip("/")]

    async def _start_job(self, l: dict, jid: int, sb: Sandbox, argv, cwd, env, user, snapshot: bool,
                         pretaken: bool = False, requeue: bool = False, sync=(), env_wins: bool = True) -> bool | str:
        """Start job jid (state 'starting') on lease l. False if the runner could not start it; "requeue" (only
        when requeue=True) if the machine behind the lease's GPUs could not be had, so the job can wait for others.
        env_wins: env is what the caller set for this job (it beats a named image's env); False when it is only
        the sandbox's environment (the image's env beats it)."""
        try:
            kw = {"pretaken": True} if pretaken else {}
            if sync:
                kw["sync"] = list(sync)
            jr = self.store.job(jid)
            if jr and not jr.get("workspace", 1):   # no workspace: the upload goes in, the outputs come back
                kw.update(workspace=False, files=self._files_path(jr.get("files")),
                          outputs=json.loads(jr["outputs"]) if jr.get("outputs") else [])
            if l.get("image") and l["gpu_uuids"] and self._group(l["gpu_uuids"][0]) == "local":
                spec = self.local_images.get(l["image"])
                if spec is None:
                    raise RunnerError(f"this server no longer offers image {l['image']!r} for local jobs")
                kw["image"] = spec   # (the job runs in that image: no sandbox snapshot)
                kw["env_wins"] = env_wins
                snapshot = False
            self._launching[jid] = l["id"]
            try:
                j = self.store.job(jid)
                if l.get("autorun_job") == jid and j and j["attempts"] < self.retry_lost and \
                        self._group(l["gpu_uuids"][0]) != "local":
                    env = dict(env or {}, GPULAKE_MAY_MOVE="1")     # exit code 97 (UNFIT_EXIT) still gets another machine
                name = await self.runner.start(jid, l["id"], l["gpu_uuids"], sb, argv, cwd, env, user,
                                               snapshot=snapshot, **kw)
            finally:
                self._launching.pop(jid, None)
        except MachineUnavailable as e:
            if str(e).startswith(NO_CAPACITY) and not l.get("autorun_job"):
                # nothing broke, the cards asked for are sold out: said at once, so that others can be asked for (a
                # submitted job waits in the queue for them instead)
                self.store.update_job(jid, state="failed", ended=self.clock(),
                                      error=f"{e} -- ask again later, or for another GPU type (`gpurun offers`)"[-2000:])
                self.end_lease(self.store.lease(l["id"]), "released", str(e)[:500])
                return False
            if isinstance(e, GpuFault):   # a local GPU in a bad state: not scheduled for a while
                for u in e.gpu_uuids:
                    self._bad_until[u] = self.clock() + self.gpu_fault_cooldown
                    log.warning("GPU %s failed to start a job (%s); not scheduled for %.0f min", u, str(e)[:200],
                                self.gpu_fault_cooldown / 60)
            if requeue:
                return "requeue"
            self.store.update_job(jid, state="failed", ended=self.clock(),
                                  error=(f"{e} -- the machine behind this lease's GPUs is unavailable: release the "
                                         f"lease and request again (other GPUs will be tried)")[-2000:])
            return False
        except RunnerError as e:
            ended = self.store.lease(l["id"])["state"] != "granted"
            self.store.update_job(jid, state="cancelled" if ended else "failed", ended=self.clock(),
                                  error=str(e)[-2000:])
            return False
        wait = self.runner.boot_wait(jid) if hasattr(self.runner, "boot_wait") else 0.0
        if wait > 1:
            # the lease clock (and its charge) starts when its job can run, not at the grant: a rented machine's boot,
            # or a local `docker run` that a busy Docker host held up for minutes, is not the agent's time
            cur = self.store.lease(l["id"])
            if cur["granted"] is not None and not self.store.jobs("lease_id=? AND id<>? AND started IS NOT NULL",
                                                                   l["id"], jid):
                self.store.update_lease(l["id"], granted=cur["granted"] + wait, expires=cur["expires"] + wait)
                log.info("L%d: clock starts %.0fs later (J%d's machine or container was starting)", l["id"], wait,
                         jid)
            elif cur["expires"] is not None:
                # a later job on the lease: its time was used, but the job still gets the time asked for
                self.store.update_lease(l["id"], expires=cur["expires"] + wait)
                log.info("L%d: expiry moved %.0fs later (J%d's container took that long to start)", l["id"], wait,
                         jid)
        j0 = self.store.job(jid)
        t_run = self.clock()
        setup = max(0.0, t_run - j0["started"]) if j0 and j0["started"] is not None else None
        # run_s counts from here: a rented machine's boot and the copy are setup_s, not the job's run time
        self.store.update_job(jid, state="running", container=name, started=t_run, setup_s=setup,
                              snapshot_s=getattr(self.runner, "snapshot_s", {}).get(jid))
        self.detached_at[jid] = self.clock()
        if self.store.lease(l["id"])["state"] != "granted":  # lease ended while starting
            self.spawn(self.runner.stop(name))
        elif j0 and j0.get("expose"):
            self._open_endpoints_soon(jid)
        log.info("J%d started on L%d: %s", jid, l["id"], argv)
        return True

    # ---------------------------------------------------------------- submitted jobs
    INTERPRETERS = {"python", "python3", "bash", "sh", "zsh", "node", "ruby", "perl", "torchrun", "accelerate"}
    SCRIPT_EXT = (".py", ".sh", ".js", ".rb", ".pl")

    async def _missing_files(self, sb: Sandbox, cwd: str, argv: list[str]) -> list[str]:
        """Files the command names that do not exist in the sandbox: the program itself when given as a path
        (./run, build/bench), or the script an interpreter is to run (python bench.py). Only definite cases."""
        paths = []
        if "/" in argv[0]:
            paths.append(argv[0])
        elif os.path.basename(argv[0]) in self.INTERPRETERS or argv[0].startswith("python3."):
            for x in argv[1:]:
                if x.startswith("-"):
                    if x in ("-c", "-m"):
                        return []   # inline code or a module: nothing to check
                    continue
                if x.endswith(self.SCRIPT_EXT):
                    paths.append(x)
                break
        if not paths or not hasattr(self.runner, "exists_in"):
            return []
        try:
            return await self.runner.exists_in(sb, cwd, paths)
        except Exception:
            return []   # never block a submit on the check itself

    async def submit(self, p: Principal, gpus: int, hours: float, argv: list[str], purpose: str = "",
                     cwd: str | None = None, env: dict | None = None, user: str | None = None,
                     snapshot: bool | None = None, backend=None, gpu_type=None, sync=None, expose=None,
                     image=None, workspace: bool | None = None, files: str | None = None, outputs=None) -> dict:
        """Queue a job that starts by itself once `gpus` GPUs are free, and releases them when it exits.
        The caller does not wait: it gets the job id at once and polls (or is told on its next call).
        With snapshot, the sandbox is captured now, so the job runs what the agent had at submit time.
        expose: TCP ports opened as endpoints while it runs (its lease declares them, for any backend).
        workspace=False (always for a host token): see submit_job; the job runs on a remote backend only."""
        if not argv or not all(isinstance(a, str) for a in argv):
            raise ApiError(400, "argv must be a non-empty list of strings")
        expose = self._ports_arg(expose, "expose")
        if expose and not hasattr(self.runner, "expose"):
            raise ApiError(400, "this server cannot expose job ports")
        workspace, files, outputs = self._job_mode(p, workspace, files, outputs, sync)
        sb = None
        if workspace:
            if not p.container:
                raise ApiError(400, "cannot submit jobs: this token is not bound to a sandbox container "
                                    "(jobs are started next to the calling container)")
            sb = await self.sandbox(p.container, max_age=0)
            if sb is None or not sb.running:
                raise ApiError(409, f"sandbox container {p.container!r} is not running")
        want = self._want(backend, gpu_type, image, machine_only=not workspace)
        unfit = self._unfit(p, int(gpus), want)
        if unfit:
            return unfit
        if workspace:
            cwd = cwd or sb.workdir
            missing = await self._missing_files(sb, cwd, argv)
            if missing:   # fail now, not after waiting in the queue (and, on a rented GPU, after its machine boots)
                return {"state": "denied", "retryable": False,
                        "reason": f"{', '.join(missing)} not found in your sandbox (relative to {cwd}): build or "
                                  f"create it before submitting (the job runs exactly this command, from this "
                                  f"directory)"}
        else:
            cwd = self._machine_cwd(cwd)
        d, denial = self._admit(p, gpus, hours)
        if denial:
            return denial
        _, _, denial = self._admit_usd(p, int(gpus), d.hours, want)
        if denial:
            return denial
        if workspace:
            snapshot = self._snapshot_choice(snapshot, env, sb)
            warnings = self._cwd_warnings(cwd, sb, snapshot)
            if not snapshot and sb.shared_path(cwd):
                warnings.append("the job reads your files when it starts, not now: if you keep editing them while "
                                "it is queued, it runs the edited version (copy the candidate to its own directory, "
                                "or submit with --snapshot)")
            if user is None or (sb.user and sb.user.split(":")[0] not in ("0", "root")):
                user = sb.user
        else:
            warnings = (["--snapshot does not apply: a job without a workspace runs in the machine's image and gets "
                         "only its `files`"] if snapshot else [])
            snapshot, user, env = False, None, dict(env or {})
        now = self.clock()
        jid = self.store.x("INSERT INTO jobs(lease_id,user,agent,argv,cwd,detach,state,created,snapshot,expose,"
                           "workspace,files,outputs) VALUES(0,?,?,?,?,1,'queued',?,?,?,?,?,?)", p.user, p.agent,
                           json.dumps(argv), cwd, now, int(snapshot), json.dumps(expose) if expose else None,
                           int(workspace), files, json.dumps(outputs) if outputs else None)
        if cwd is None:
            cwd = f"{JOB_WORK}/J{jid}"
            self.store.update_job(jid, cwd=cwd)
        if files:   # (in use from now: not deleted while the job waits)
            self.store.x("UPDATE uploads SET used=? WHERE id=?", now, files)
        self.store.update_job(jid, error=None)
        self._specs[jid] = {"env": env, "user": user, "sync": self._sync_paths(sync)}
        if snapshot and hasattr(self.runner, "presnapshot"):
            try:
                if "cwd" in inspect.signature(self.runner.presnapshot).parameters:
                    await self.runner.presnapshot(jid, sb, cwd=cwd)
                else:
                    await self.runner.presnapshot(jid, sb)
            except RunnerError as e:
                self._specs.pop(jid, None)
                self.store.update_job(jid, state="failed", ended=self.clock(), error=str(e)[-2000:])
                return self.job_view(self.store.job(jid))
        d, denial = self._admit(p, gpus, hours)  # again: another call may have raced the snapshot
        usd_notes = []
        if not denial:
            want, usd_notes, denial = self._admit_usd(p, int(gpus), d.hours, want)
        if denial:
            self._specs.pop(jid, None)
            self.store.update_job(jid, state="cancelled", ended=self.clock(), error="denied: " + denial["reason"])
            if snapshot and hasattr(self.runner, "drop_snapshot"):
                await self.runner.drop_snapshot(jid)
            return denial
        lid = self._insert_lease(p, gpus, d, purpose or " ".join(argv)[:200], autorun_job=jid, want=want,
                                 ports=expose)
        self.store.update_job(jid, lease_id=lid)
        self.schedule()
        v = self.job_view(self.store.job(jid))
        v["warnings"] = warnings
        if d.notes or usd_notes:
            v["notes"] = d.notes + usd_notes
        return v

    async def _autostart(self, lid: int):
        l = self.store.lease(lid)
        if not l or l["state"] != "granted" or not l["autorun_job"]:
            return
        j = self.store.job(l["autorun_job"])
        if not j or j["state"] != "queued":
            return
        jid = j["id"]
        spec = self._specs.pop(jid, {})
        self._started_spec[jid] = spec
        ws = bool(j.get("workspace", 1))   # (a job without a workspace needs no sandbox)
        sb = await self.sandbox(l["sandbox"], max_age=0) if l["sandbox"] and ws else None
        if ws and (sb is None or not sb.running):
            self.store.update_job(jid, state="failed", ended=self.clock(), error="sandbox is not running")
            self.end_lease(self.store.lease(lid), "released", f"J{jid} could not start: sandbox is not running")
            self.schedule()
            return
        env, env_wins = spec.get("env"), True
        if env is None:  # after a coordinator restart the caller's env is gone: use the sandbox's
            env, env_wins = (dict(e.split("=", 1) for e in sb.env if "=" in e) if sb else {}), False
        user = spec.get("user", sb.user if sb else None)
        now = self.clock()
        self.store.update_job(jid, state="starting", started=now)
        self.store.update_lease(lid, last_active=now)
        ok = await self._start_job(self.store.lease(lid), jid, sb, j["argv"], j["cwd"], env, user,
                                   bool(j["snapshot"]), pretaken=bool(j["snapshot"]),
                                   requeue=self._requeues.get(jid, 0) < 3 or self._short(l), sync=spec.get("sync") or (),
                                   env_wins=env_wins)
        if ok == "requeue":   # its machine could not be had: back in the queue, in its old place, for other GPUs
            moved = self._moving.pop(jid, None)
            if not moved and not self._short(self.store.lease(lid)):   # (waiting for capacity is not an attempt)
                self._requeues[jid] = self._requeues.get(jid, 0) + 1
            l = self.store.lease(lid)
            if l["state"] == "granted":   # (first: ending a lease cancels the jobs still queued on it)
                self.end_lease(l, "released", moved or f"J{jid}: its machine is unavailable; the job waits for "
                                                       f"other GPUs")
            self._specs[jid] = spec
            self.store.update_job(jid, state="queued", started=None)
            p = Principal(l["user"], l["agent"], "", l["sandbox"])
            nl = self._insert_lease(p, l["gpus"], Decision(True, hours=l["hours"]), l["purpose"], autorun_job=jid,
                                    want=self._want_of(l), ports=self._lease_ports(l))
            self.store.update_lease(nl, queued_at=l["queued_at"] or l["created"])
            self.store.update_job(jid, lease_id=nl)
            if moved:
                self._avoid[nl] = set(l["gpu_uuids"])   # not back onto the machine it just left
            log.info("J%d requeued as L%d (attempt %d)", jid, nl, self._requeues[jid] + 1)
            self.schedule()
            return
        if not ok:
            l = self.store.lease(lid)
            if l["state"] == "granted":
                self.end_lease(l, "released", f"J{jid} failed to start")
                self.schedule()

    def _snapshot_choice(self, snapshot, env, sb) -> bool:
        if snapshot is None:  # per job > the sandbox's GPULAKE_SNAPSHOT > runner.snapshot
            sv = (env or {}).get("GPULAKE_SNAPSHOT")  # the caller's environment (gpurun forwards it) ...
            if sv is None:                               # ... else the sandbox container's
                sv = dict(e.split("=", 1) for e in sb.env if "=" in e).get("GPULAKE_SNAPSHOT")
            snapshot = (sv.strip().lower() in ("1", "true", "yes", "on")) if sv is not None \
                else bool(self.cfg["runner"].get("snapshot", False))
        return bool(snapshot)

    @staticmethod
    def _cwd_warnings(cwd, sb, snapshot) -> list[str]:
        if sb.shared_path(cwd):
            return []
        if snapshot:
            return [f"cwd {cwd} is not on a volume/bind mount of your sandbox: the job sees its files "
                    f"(snapshot), but files the job writes there are NOT copied back. "
                    f"Shared mounts: {sb.mounts or 'none'}"]
        return [f"cwd {cwd} is not on a volume/bind mount of your sandbox, so files you created "
                f"there are NOT visible to the job (unless you use --snapshot). "
                f"Shared mounts: {sb.mounts or 'none'}"]

    # ---------------------------------------------------------------- endpoints (expose)
    ep_reply_wait = 20.0   # a job start answers once its endpoints are open, or after this long

    def _ports_arg(self, v, what: str) -> list[int]:
        try:
            return parse_ports(v, what, self.hub.max_ports)
        except ValueError as e:
            raise ApiError(400, str(e)) from None

    @staticmethod
    def _lease_ports(l: dict) -> list[int] | None:
        return json.loads(l["ports"]) if l.get("ports") else None

    def _declares_ports(self, l: dict) -> str | None:
        """The lease's backend, if it opens ports only when its machine is created (Modal, Daytona)."""
        if not l.get("gpu_uuids") or not hasattr(self.runner, "declares_ports"):
            return None
        u = l["gpu_uuids"][0]
        return self._group(u) if self.runner.declares_ports(u) else None

    def _check_expose(self, l: dict, ports: list[int]):
        """A job may expose only ports its lease declared, when the lease declared any or its backend needs them."""
        if not hasattr(self.runner, "expose"):
            raise ApiError(400, "this server cannot expose job ports")
        declared, b = self._lease_ports(l), self._declares_ports(l)
        if declared is None and not b:
            return
        missing = [x for x in ports if x not in (declared or [])]
        if not missing:
            return
        why = (f"L{l['id']} runs on {b}, which opens a machine's ports only when it creates the machine, so they "
               f"must be declared when the lease is requested" if b else f"L{l['id']} declared only ports {declared}")
        want = ",".join(map(str, sorted(set(ports) | set(declared or []))))
        raise ApiError(400, f"port(s) {', '.join(map(str, missing))} not declared on L{l['id']} "
                            f"({'ports: ' + str(declared) if declared else 'no ports declared'}): {why}. Release it "
                            f"and request a lease with them (`gpurun request ... --ports {want}`, MCP "
                            f"gpu_request(ports=[...])), or use `gpurun submit --expose`, which declares them itself.")

    def _ep_recs(self, jid: int) -> dict:
        j = self.store.job(jid)
        return json.loads(j["endpoints"]) if j and j.get("endpoints") else {}

    def _ep_save(self, jid: int, recs: dict):
        self.store.update_job(jid, endpoints=json.dumps(recs))
        self.notify()

    def _ep_lock(self, jid: int) -> asyncio.Lock:
        return self._ep_locks.setdefault(jid, asyncio.Lock())

    def _open_endpoints_soon(self, jid: int, reopen: bool = False):
        try:
            t = self.spawn(self._open_endpoints(jid, reopen))
        except RuntimeError:   # no event loop (direct calls in tests)
            return
        self._ep_tasks[jid] = t
        t.add_done_callback(lambda t, jid=jid: self._ep_tasks.pop(jid, None) if self._ep_tasks.get(jid) is t else None)

    def _close_endpoints_soon(self, jid: int, why: str):
        self._ep_closing.add(jid)   # (now: an endpoint being opened is closed again at once)
        try:
            self.spawn(self._close_endpoints(jid, why))
        except RuntimeError:
            self._ep_closing.discard(jid)

    async def _open_endpoints(self, jid: int, reopen: bool = False):
        """One endpoint per exposed port of a running job. reopen (after a restart): what the previous run left is
        cleaned up first (an SSH forward kept by its server's shared connection), and the same ports are reused."""
        async with self._ep_lock(jid):
            j = self.store.job(jid)
            if not j or not j.get("expose"):
                return
            ports = json.loads(j["expose"])
            if reopen:
                for p, r in self._ep_recs(jid).items():
                    if r.get("state") == "ready":
                        await self._unexpose(jid, r)
                        self.hub.prefer(f"j{jid}:{p}", r.get("lport"))
            recs = {str(p): {"state": "opening"} for p in ports}
            self._ep_save(jid, recs)
            l = self.store.lease(j["lease_id"])
            sb = await self.sandbox(l["sandbox"]) if l and l.get("sandbox") else None
            for port in ports:
                if jid in self._ep_closing:
                    break
                try:
                    rec = await asyncio.wait_for(self.runner.expose(jid, port, self.hub, sb), self.hub.open_timeout)
                    rec = dict(rec, state="ready", port=port)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    msg = str(e) or (f"timed out after {self.hub.open_timeout:.0f}s"
                                     if isinstance(e, asyncio.TimeoutError) else type(e).__name__)
                    rec = {"state": "failed", "note": msg[-300:]}
                    log.warning("J%d: endpoint for port %d failed: %s", jid, port, msg[-300:])
                cur = self.store.job(jid)
                if jid in self._ep_closing or cur["state"] not in ("starting", "running"):
                    if rec["state"] == "ready":
                        await self._unexpose(jid, rec)
                    rec = {"state": "closed", "note": "the job ended"}
                elif rec["state"] == "ready":
                    log.info("J%d: port %d at %s", jid, port, rec.get("url"))
                recs[str(port)] = rec
                self._ep_save(jid, recs)

    async def _unexpose(self, jid: int, rec: dict):
        try:
            if rec.get("kind") in HUB_KINDS:
                await self.hub.close(rec.get("key") or f"j{jid}:{rec.get('port')}")
            elif hasattr(self.runner, "unexpose"):
                await asyncio.wait_for(self.runner.unexpose(jid, rec, self.hub), 60)
        except Exception as e:
            log.warning("J%d: closing the endpoint of port %s failed: %s", jid, rec.get("port"), e)

    async def _close_endpoints(self, jid: int, why: str):
        self._ep_closing.add(jid)
        try:
            async with self._ep_lock(jid):
                recs = self._ep_recs(jid)
                changed = False
                for p, r in recs.items():
                    if r.get("state") in ("ready", "opening"):
                        if r.get("state") == "ready":
                            await self._unexpose(jid, r)
                        recs[p] = {"state": "closed", "note": why}
                        changed = True
                await self.hub.close_job(jid)   # also anything opened but not recorded yet
                if changed:
                    self._ep_save(jid, recs)
                    log.info("J%d: endpoints closed (%s)", jid, why)
        finally:
            self._ep_closing.discard(jid)

    async def shutdown_endpoints(self):
        """Coordinator stopping: take down what it serves (an SSH forward would outlive it in its server's shared
        connection). The records stay: a restart re-opens them for the jobs it re-attaches."""
        for j in self.store.jobs("state IN ('starting','running') AND endpoints IS NOT NULL"):
            for r in self._ep_recs(j["id"]).values():
                if r.get("state") == "ready":
                    await self._unexpose(j["id"], r)
        await self.hub.shutdown()

    def on_job_exit(self, jid: int, code, error):
        j = self.store.job(jid)
        if not j:
            return
        now = self.clock()
        l0 = self.store.lease(j["lease_id"])
        if code is None and error and error.startswith(LOST) and l0 and l0.get("autorun_job") == jid \
                and j["attempts"] < self.retry_lost:
            self._rerun_lost(j, l0, error)
            return
        if code == UNFIT_EXIT and l0 and l0.get("autorun_job") == jid and l0["state"] == "granted" and \
                j["attempts"] < self.retry_lost and hasattr(self.runner, "machine_bad"):
            why = "the job cannot use this machine's GPU"
            if self.runner.machine_bad(l0, why):       # a rented one: given back, avoided, and the job runs on another
                self._rerun_lost(j, l0, LOST + why)
                return
        self._started_spec.pop(jid, None)
        if error is None and hasattr(self.runner, "exit_note"):
            error = self.runner.exit_note(jid, j["argv"], code)   # e.g. a tool missing on a rented machine
            if error and not self.has_local_gpus():
                error = error.replace(" `--backend local` runs on this host.", "")
        self.store.update_job(jid, state="exited" if code is not None else "lost", exit_code=code,
                              ended=now, error=error)
        self._collect_outputs_info(j, code)
        l = self.store.lease(j["lease_id"])
        if l and l["state"] != "granted" and l["granted"] is not None and (l["ended"] or 0) < now:
            # the lease ended before its job died: the GPUs were blocked until now, so charge them
            self.store.update_lease(l["id"], ended=now, last_active=now)
        else:
            self.store.update_lease(j["lease_id"], last_active=now)
            if l and l["state"] == "granted" and l["autorun_job"] == jid:
                self.end_lease(self.store.lease(l["id"]), "released",
                               f"J{jid} finished (exit code {code})" if code is not None else f"J{jid} ended: {error}")
        self.attached.pop(jid, None)
        self.detached_at.pop(jid, None)
        self._moving.pop(jid, None)
        if j.get("expose"):
            self._close_endpoints_soon(jid, "job ended")
        log.info("J%d exited: code=%s error=%s", jid, code, error)
        self.notify()
        self.schedule()

    def own_job(self, p: Principal, jid) -> dict:
        """A job of this agent by id, or "last" for its newest one."""
        mine = lambda n: self.store.jobs("id IN (SELECT id FROM jobs WHERE user=? AND agent=? ORDER BY id DESC "
                                         "LIMIT ?)", p.user, p.agent, n)[::-1]
        if str(jid).strip().lower() in ("last", "latest"):
            js = mine(1)
            if not js:
                raise ApiError(404, "you have no jobs yet")
            return js[0]
        j = self.store.job(parse_id(jid, "J"))
        if not j or j["user"] != p.user or j["agent"] != p.agent:
            recent = ", ".join(f"J{x['id']} ({x['state']})" for x in mine(4))
            raise ApiError(404, f"no job {jid} for this agent (job ids are shared by all agents, so yours are not "
                                f"consecutive). Yours, newest first: {recent or 'none yet'}; `last` means your newest")
        return j

    async def stop_job(self, p: Principal, jid, managed: bool = False) -> dict:
        j = self.own_job(p, jid)
        if j["state"] in ("queued", "starting", "running"):
            self._managed(self.store.lease(j["lease_id"]), managed, f"J{j['id']}")
        if j["state"] == "queued":
            l = self.store.lease(j["lease_id"])
            if l and l["state"] in ("queued", "granted"):
                self.end_lease(l, "released", f"J{j['id']} stopped before it started")
                self.schedule()
            return self.job_view(self.store.job(j["id"]))
        if j["state"] == "starting" and not j["container"]:   # e.g. waiting for its rented machine to boot
            l = self.store.lease(j["lease_id"])
            if l and l["state"] == "granted" and l.get("autorun_job") == j["id"]:
                self.end_lease(l, "released", f"J{j['id']} stopped before it started")
                self.schedule()
            elif hasattr(self.runner, "abort_start"):
                self.runner.abort_start(j["id"], "stopped before it started")
            for _ in range(50):
                if self.store.job(j["id"])["state"] == "starting":
                    await self.wait_change(0.2)
            return self.job_view(self.store.job(j["id"]))
        if j["state"] in ("starting", "running") and j["container"]:
            if j.get("expose"):
                self._close_endpoints_soon(j["id"], "job stopped")
            await self.runner.stop(j["container"])
            for _ in range(50):
                if self.store.job(j["id"])["state"] not in ("starting", "running"):
                    break
                await self.wait_change(0.2)
        return self.job_view(self.store.job(j["id"]))

    async def wait_job(self, p: Principal, jid, wait_s: float) -> dict:
        j = self.own_job(p, jid)
        deadline = time.monotonic() + max(0.0, min(float(wait_s), 600))
        while j["state"] in ("queued", "starting", "running") and time.monotonic() < deadline:
            await self.wait_change(deadline - time.monotonic())
            j = self.store.job(j["id"])
        return self.job_view(j)

    def attach(self, jid: int):
        self.attached[jid] = self.attached.get(jid, 0) + 1
        self.detached_at.pop(jid, None)

    def detach(self, jid: int):
        self.attached[jid] = max(0, self.attached.get(jid, 1) - 1)
        if self.attached[jid] == 0:
            self.detached_at[jid] = self.clock()

    def log_tail(self, jid: int, lines: int = 50) -> str:
        try:
            with open(self.runner.log_path(jid), "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 65536))
                data = f.read().decode(errors="replace")
        except OSError:
            return ""
        return "\n".join(data.splitlines()[-lines:])

    # ================================================================ views
    def lease_view(self, l: dict, owner: bool = True) -> dict:
        """owner=True: the lease's agent will see this view, which claims an unclaimed grant."""
        if owner:
            l = self._claim(l)
        now = self.clock()
        v = {"lease_id": f"L{l['id']}", "state": l["state"], "gpus": l["gpus"], "hours": round(l["hours"], 3),
             "purpose": l["purpose"], "requested_at": iso(l["created"]), "warnings": []}
        if l.get("ports"):
            v["ports"] = json.loads(l["ports"])
        if l.get("image"):
            v["image"] = l["image"]
        if l.get("managed"):
            v["managed"] = l["managed"]
        if l.get("usd_per_hour") is not None and (l["usd_per_hour"] > 0 or self._usd_budgets(l["user"], l["agent"])):
            v["usd_per_hour"] = round(l["usd_per_hour"], 4)   # all its GPUs; cost_usd: accrued while held
            v["usd_rate_source"] = l.get("usd_rate_src")
            v["cost_usd"] = round(spend.cost(l, -math.inf, now, now), 4)
            if l.get("usd_once"):
                v["once_usd"] = round(l["usd_once"], 4)       # (part of cost_usd)
        if l.get("want_backends") or l.get("want_gpu_type"):
            v["asked_for"] = {k: x for k, x in (("backend", json.loads(l["want_backends"]) if l.get("want_backends")
                                                 else None), ("gpu_type", l.get("want_gpu_type"))) if x}
        if l["granted"] is not None:
            v["backend"] = self._group(l["gpu_uuids"][0]) if l["gpu_uuids"] else None
            v["gpu_names"] = sorted({getattr(self.gpus.get(u), "name", "") for u in l["gpu_uuids"]})
            v["gpu_uuids"] = l["gpu_uuids"]
            if self._compared.get(l["id"]):
                v["compared"] = self._compared[l["id"]]      # which backends were weighed, and at what price
            v["gpu_indices"] = [getattr(self.gpus.get(u), "index", None) for u in l["gpu_uuids"]]
            v["granted_at"] = iso(l["granted"])
            v["expires_at"] = iso(l["expires"])
            if l.get("image") and l["gpu_uuids"]:
                img = self._images_of(v["backend"]).get(l["image"])
                if img:
                    v["image_ref"] = img["image"]
            end = l["ended"] if l["ended"] is not None else now
            v["charged_gpu_hours"] = round(l["gpus"] * (end - l["granted"]) / 3600, 3)
        if l["state"] == "granted" and l["claimed"] is None:  # only admins see this state
            v["unclaimed"] = True
            v["gpu_uuids"] = l["gpu_uuids"]
            v["claim_by"] = iso(l["assigned"] + self.policy.claim_deadline)
        elif l["state"] == "granted":
            left = l["expires"] - now
            v["minutes_left"] = round(left / 60, 1)
            v["cuda_visible_devices"] = ",".join(l["gpu_uuids"])
            if left <= self.policy.expiry_warning:
                v["warnings"].append(
                    f"lease expires in {max(left, 0)/60:.0f} min (hard stop {self.policy.expiry_grace/60:.0f} min "
                    "later): save your work, then gpu_extend or release")
            if l["foreign_since"] is not None:
                v["foreign"] = [dict(f, since=iso(l["foreign_since"])) for f in json.loads(l["foreign_json"] or "[]")]
                v["warnings"].append(self._foreign_text(l))
            if l["id"] in self._lease_notes:
                v["warnings"].append(self._lease_notes[l["id"]])
            if l.get("cap_note"):
                v["warnings"].append(l["cap_note"])
            if any(u in self._missing for u in l["gpu_uuids"]):
                v["warnings"].append("a GPU of this lease is no longer visible to the driver (failed or reset): "
                                     "release this lease and request again")
            if not l.get("autorun_job") and self._wanted_by_queue(l):
                lim = self._idle_limit(l)
                idle = now - (l["last_active"] or l["granted"])
                v["others_waiting"] = True
                v["warnings"].append(
                    f"other agents are waiting for these GPUs: this lease is reclaimed after {lim/60:.0f} min with no "
                    f"job running (idle {idle/60:.0f} min now). Release it while you think or edit, and use "
                    f"`gpurun submit` for each run instead of holding a lease.")
            v["hint"] = (f"Run GPU commands with `gpurun L{l['id']} -- <cmd>` (or the gpu_run tool). "
                         f"Release with `gpurun release L{l['id']}` as soon as you are done.")
            if l.get("autorun_job"):
                v["hint"] = f"Runs the submitted job J{l['autorun_job']} and ends when it exits."
        if l["state"] == "queued" and l["missed_claims"]:
            v["missed_claims"] = l["missed_claims"]
        if l["state"] == "queued":
            q = self._queue()
            v["queue_position"] = 1 + [x["id"] for x in q].index(l["id"])
            v["eta"] = iso(self.eta.get(l["id"]))
            v["waiting_for"] = self._why_waiting(l)
            v["hint"] = f"Queued. Wait with `gpurun wait L{l['id']}` (or gpu_wait)."
            if l.get("autorun_job"):
                v["hint"] = f"Queued; the submitted job J{l['autorun_job']} starts by itself when it is granted."
        if l["ended"] is not None:
            v["ended_at"] = iso(l["ended"])
            v["end_reason"] = l["end_reason"]
        if l.get("autorun_job"):
            v["job_id"] = f"J{l['autorun_job']}"
        if l.get("contended_s"):
            v["contended_s"] = round(l["contended_s"], 1)  # time its GPUs were shared with foreign processes
        return v

    def annotate(self, p: Principal, resp):
        """Attach notices about this agent's lease changes it has not seen yet to a response.

        Every agent-facing JSON response goes through here, so an agent learns that a queued request
        was granted (or that a lease expired, was reclaimed, ...) on its next call of any kind.
        Telling the agent about a grant claims it.
        """
        if not isinstance(resp, dict):
            return resp
        shown = set()
        for v in [resp] + list(resp.get("leases") or []) + list(resp.get("jobs") or []):
            if isinstance(v, dict) and ("requested_at" in v or "job_id" in v) and isinstance(v.get("lease_id"), str):
                shown.add(v["lease_id"])
        now = self.clock()
        notices = []
        for l in self.store.leases("user=? AND agent=? AND (state IN ('queued','granted') OR ended > ?)",
                                   p.user, p.agent, now - 7 * 86400):
            key = f"{l['state']}:{l['missed_claims']}"
            if key != l["notified_key"]:
                if f"L{l['id']}" not in shown:
                    l = self._claim(l)
                    text = self._notice(l)
                    if text:
                        notices.append(text)
                self.store.update_lease(l["id"], notified_key=key)
            # cut short by a USD cap (the lease view carries it as a warning)
            if l["state"] == "granted" and l.get("cap_note") and not l.get("cap_notified"):
                if f"L{l['id']}" not in shown:
                    notices.append(l["cap_note"])
                self.store.update_lease(l["id"], cap_notified=1)
            # a new episode of foreign use on a granted lease's GPUs (the lease view carries it as a warning)
            if (l["state"] == "granted" and l["claimed"] is not None and l["foreign_since"] is not None
                    and l["foreign_notified"] != l["foreign_since"]):
                if f"L{l['id']}" not in shown:
                    notices.append(self._foreign_text(l))
                self.store.update_lease(l["id"], foreign_notified=l["foreign_since"])
        if notices:
            resp = dict(resp, notices=notices)
        return resp

    def _notice(self, l: dict) -> str | None:
        lid, st = f"L{l['id']}", l["state"]
        if l.get("autorun_job"):  # a submitted job: tell the agent about the job, not its lease
            j = self.store.job(l["autorun_job"])
            if st in ("queued", "granted") or not j:
                return None
            jv = self.job_view(j)
            if j["state"] in ("exited", "failed", "lost"):
                ran = f", ran {jv['run_s']:.0f}s" if jv.get("run_s") is not None else ""
                return (f"J{j['id']} ({' '.join(j['argv'])[:80]}) {j['state']}"
                        + (f" with exit code {j['exit_code']}" if j["exit_code"] is not None else "")
                        + f"{ran}. Output: `gpurun logs J{j['id']}`.")
            return f"J{j['id']} {j['state']}: {j['error'] or l['end_reason']}."
        if st == "granted":
            idx = [getattr(self.gpus.get(u), "index", None) for u in l["gpu_uuids"]]
            return (f"{lid} was granted: GPUs {idx}, the lease runs from now until {iso(l['expires'])}. "
                    f"Run jobs with `gpurun {lid} -- <cmd>` (or gpu_run); release it when done.")
        if st == "queued" and l["missed_claims"]:
            pos = 1 + [x["id"] for x in self._queue()].index(l["id"])
            return (f"{lid} was granted but not claimed within {self.policy.claim_deadline/60:g} min, so the GPUs "
                    f"went to the next request; it is back in the queue at position {pos}. Use gpu_wait / "
                    f"`gpurun wait {lid}` to be told as soon as it is granted again.")
        if st in ("expired", "reclaimed", "revoked", "cancelled"):
            return f"{lid} {st}: {l['end_reason']}."
        return None

    def job_view(self, j: dict) -> dict:
        v = {"job_id": f"J{j['id']}", "lease_id": f"L{j['lease_id']}", "state": j["state"], "argv": j["argv"],
             "cwd": j["cwd"], "detach": bool(j["detach"])}
        started = j.get("started")
        l = self.store.lease(j["lease_id"]) if j["lease_id"] else None
        if l and l.get("image"):
            v["image"] = l["image"]
        if l and l.get("autorun_job") == j["id"]:  # submitted
            v["submitted_at"] = iso(j["created"])
            v["gpus"], v["hours"] = l["gpus"], round(l["hours"], 3)
            if started is not None:
                v["queued_s"] = round(max(0.0, started - (j.get("setup_s") or 0) - j["created"]), 1)
            if j["state"] == "queued" and l["state"] == "queued":
                q = self._queue()
                ids = [x["id"] for x in q]
                if l["id"] in ids:
                    v["queue_position"] = 1 + ids.index(l["id"])
                    v["eta"] = iso(self.eta.get(l["id"]))
                v["hint"] = (f"Queued; it starts by itself. Keep working, then `gpurun job J{j['id']} --wait 600` "
                             f"(exits with the job's exit code) and `gpurun logs J{j['id']}`.")
        if j["state"] == "queued" and l and l["state"] == "queued":
            v["waiting_for"] = self._why_waiting(l)
        if j["state"] == "starting":
            note = self.runner.start_note(j["id"]) if hasattr(self.runner, "start_note") else None
            if note:
                v["waiting_for"] = [note]
        if l and l["gpu_uuids"] and j["state"] != "queued":
            v["gpu_indices"] = [getattr(self.gpus.get(u), "index", None) for u in l["gpu_uuids"]]
            v["gpus_on"] = [self._gpu_label(u) for u in l["gpu_uuids"]]
        if started is not None:
            v["started_at"] = iso(started)
            end = j["ended"] if j["ended"] is not None else (self.clock() if j["state"] == "running" else None)
            if end is not None and j["state"] != "starting":
                v["run_s"] = round(end - started, 1)
        if j.get("setup_s"):
            v["setup_s"] = round(j["setup_s"], 1)
        if j.get("attempts"):
            v["attempts"] = j["attempts"] + 1   # this run included
            v["rerun_because"] = j.get("retry_reason")   # before it ran: machine boot, copying the working directory
        if j["exit_code"] is not None:
            v["exit_code"] = j["exit_code"]
        if j["ended"] is not None:
            v["ended_at"] = iso(j["ended"])
        if j["error"]:
            v["error"] = j["error"]
        if j.get("snapshot"):
            v["snapshot"] = True
            if j.get("snapshot_s") is not None:
                v["snapshot_s"] = round(j["snapshot_s"], 1)
        if j.get("notify_signal"):
            v["notify_signal"] = j["notify_signal"]
            v["notify_before_s"] = j["notify_before"]
            v["signal_sent"] = j["notified_expires"] is not None
        if j.get("expose"):
            ports = json.loads(j["expose"])
            recs = json.loads(j["endpoints"]) if j.get("endpoints") else {}
            v["expose"] = ports
            v["endpoints"] = {str(p): recs[str(p)]["url"] for p in ports if recs.get(str(p), {}).get("state") == "ready"}
            notes = {}
            for p in ports:
                r = recs.get(str(p))
                if r is None:
                    if j["state"] in ("queued", "starting"):
                        notes[str(p)] = "opened when the job runs"
                elif r.get("state") != "ready":
                    notes[str(p)] = r.get("state", "?") + (f": {r['note']}" if r.get("note") else "")
            if notes:
                v["endpoint_notes"] = notes
        if not j.get("workspace", 1):
            v["workspace"] = False
        if j.get("files"):
            u = self.store.one("SELECT bytes, entries FROM uploads WHERE id=?", j["files"])
            v["files"] = dict({"id": j["files"]}, **(u or {"note": "deleted"}))
        if j.get("outputs"):
            v["outputs"] = json.loads(j["outputs"])
            info = json.loads(j["outputs_info"]) if j.get("outputs_info") else None
            if info is None:
                v["outputs_state"] = "pending" if j["state"] in ("queued", "starting", "running") else "none"
            else:
                v["outputs_state"] = info.get("state")
                for k in ("bytes", "missing", "note"):
                    if info.get(k):
                        v["outputs_" + k] = info[k]
            if v["outputs_state"] == "ready":
                v["outputs_download"] = (f"gpurun outputs J{j['id']} [-d DIR] (or GET /v1/jobs/J{j['id']}/outputs: "
                                         f"a tar); kept {self.outputs_keep / 3600:g} h")
        return v

    def budgets(self, p: Principal) -> list[dict]:
        now = self.clock()
        al, ul = self.policy.agent_limits(p.user, p.agent), self.policy.user_limits(p.user, p.agent)
        return (self.policy.budget_report("agent", al.budgets, self._scope_leases(p.user, p.agent), now)
                + self.policy.budget_report("user", ul.budgets, self._user_leases(p.user, p.agent), now)
                + [spend.report(scope, b, ls, now) for scope, b, ls in self._usd_budgets(p.user, p.agent)])

    def spent_usd(self, user: str, agent: str | None = None) -> float:
        """What this agent's (or user's) leases have cost, all time."""
        now = self.clock()
        q = "user=? AND granted IS NOT NULL AND usd_per_hour > 0"
        rows = self.store.leases(q, user) if agent is None else self.store.leases(q + " AND agent=?", user, agent)
        return sum(spend.cost(l, -math.inf, now, now) for l in rows)

    def pool_summary(self) -> dict:
        now = self.clock()
        pool = self.pool()
        held = self._held()
        lingering = self._lingering()
        return {"pool_gpus": len([r for r in pool if r["state"] == "active"]),
                "free_gpus": len([r for r in pool if r["state"] == "active" and r["uuid"] not in held
                                  and self._allocatable(r["uuid"], now, lingering)]),
                "queued_requests": len(self.store.leases("state='queued'"))}

    def gpu_types(self, p: Principal | None = None) -> list[str]:
        """every GPU type a request of this agent may name"""
        allowed = self.policy.agent_limits(p.user, p.agent).backends if p else None
        out: dict[str, None] = {}
        for r in self.pool():
            g = self.gpus.get(r["uuid"])
            if r["state"] == "active" and g is not None and (allowed is None or self._group(r["uuid"]) in allowed):
                out.update(dict.fromkeys(getattr(g, "types", None) or [g.name]))
        return list(out)

    def gpu_models(self, p: Principal | None = None) -> list[dict]:
        """The pool's GPU models (those the agent's leases may use), with the compile flags an agent needs to
        build for them in its GPU-less sandbox (where nvcc -arch=native silently falls back to a default
        architecture)."""
        allowed = self.policy.agent_limits(p.user, p.agent).backends if p else None
        groups: dict[tuple, dict] = {}
        for r in self.pool():
            g = self.gpus.get(r["uuid"])
            if r["state"] != "active" or g is None:
                continue
            backend = self._group(r["uuid"])
            if allowed is not None and backend not in allowed:
                continue
            m = groups.setdefault((g.name, g.compute_cap, g.mem_total_mib, backend), {
                "backend": backend, "name": g.name, "count": 0, "compute_capability": g.compute_cap or None,
                "memory_gib": round(g.mem_total_mib / 1024, 1) or None, "max_sm_clock_mhz": g.max_sm_clock_mhz or None,
                "sm_count": getattr(g, "sm_count", 0) or None, "peak_mem_bw_gbps": getattr(g, "mem_bw_gbps", 0) or None})
            if backend != "local" and hasattr(self.runner, "health_of"):
                h = self.runner.health_of(backend) or {}
                if not h.get("ok", True):
                    m["unavailable"] = ("spend limit reached" if h.get("spend_limit_reached") else
                                        f"sitting out after {h.get('failures')} failure(s) in a row until "
                                        f"{iso(h['unavailable_until'])[11:16] if h.get('unavailable_until') else '?'}"
                                        f" (last: {(h.get('last_error') or '')[:120]}); other backends are used")
            if len(getattr(g, "types", None) or []) > 1:
                m["gpu_types"] = list(g.types)   # any of them can be asked for (--gpu-type); `gpurun offers`: prices now
            imgs = self._images_of(backend)
            if imgs:
                m["images"] = {k: x["image"] for k, x in imgs.items()}
            rt = self._rate(backend, 1)[0]
            if rt:
                m["usd_per_gpu_hour"] = round(rt, 4)
            if backend != "local" and hasattr(self.runner, "tools_of"):
                tools = self.runner.tools_of(backend)
                m["tools"] = tools if tools is not None else "known once a machine has started"
            if backend != "local":
                img = self.runner.image_of(backend)
                owned = getattr(self.runner, "host_of", lambda b: None)(backend)
                m["where"] = ((f"on the server {owned} (backend {backend}): a job there "
                               f"runs in a container with only its leased GPUs, in ") if owned else
                              f"rented on demand ({backend}): a job there runs in ") + (
                              f"{img if img.startswith('your') else 'image ' + img}, with your working directory "
                              f"copied over (--sync DIR copies another directory too)"
                              + ("; --backend local keeps a job on this host" if self.has_local_gpus() else ""))
            m["count"] += 1
            if g.compute_cap and "." in g.compute_cap:
                major, minor = g.compute_cap.split(".", 1)
                m["nvcc_arch"] = f"sm_{major}{minor}"
                if int(major) >= 9:  # arch-specific features (Hopper wgmma/TMA, Blackwell tcgen05) need the 'a' target
                    m["nvcc_arch_specific"] = f"sm_{major}{minor}a"
                m["torch_cuda_arch_list"] = g.compute_cap
        return list(groups.values())

    def gpu_info(self, p: Principal | None = None) -> dict:
        models = self.gpu_models(p)
        local_only = all("where" not in m for m in models)
        out = {"gpus": models, "cuda_driver": (getattr(self.inv, "cuda_driver", "") or None) if local_only else None,
               "server": self.pool_summary(),
               "choose": "request / batch / submit take --backend (" + ", ".join(sorted({m["backend"] for m in models}))
                         + ") and --gpu-type (a model, e.g. a substring of a name above, or a compute capability; "
                           "several, comma-separated, in order of preference; `gpurun offers`: prices now); "
                           "leave them out and the scheduler picks"
                         + ("; --image NAME runs the lease's machine (or local job) in one of the `images` listed "
                            "(only backends offering it are used)" if any(m.get("images") for m in models) else "")
                         + (" (local GPUs first)" if self.has_local_gpus() else
                            " (this server has no GPUs of its own: every GPU is on another machine, a server reached "
                            "over SSH or one rented when a lease is granted)")}
        archs = sorted({m["nvcc_arch"] for m in models if m.get("nvcc_arch")})
        if archs:
            tl = ";".join(sorted({m["torch_cuda_arch_list"] for m in models if m.get("torch_cuda_arch_list")}))
            out["hint"] = (f"Compile in your sandbox, without a GPU: nvcc -arch={archs[0]}"
                           + (f" (or {', '.join(archs[1:])})" if archs[1:] else "")
                           + "; never -arch=native here (no GPU in the sandbox, so nvcc silently builds for a "
                           f"default architecture). PyTorch extensions: export TORCH_CUDA_ARCH_LIST=\"{tl}\"."
                           + (f" The driver supports CUDA up to {out['cuda_driver']}." if out["cuda_driver"] else ""))
        return out

    def status(self, p: Principal) -> dict:
        now = self.clock()
        mine = self.store.leases("user=? AND agent=? AND (state IN ('queued','granted') OR ended > ?)",
                                 p.user, p.agent, now - 86400)
        jobs = self.store.jobs("user=? AND agent=? AND (state IN ('queued','starting','running') OR ended > ?)",
                               p.user, p.agent, now - 3600)
        lim = self.policy.agent_limits(p.user, p.agent)
        snap = bool(self.cfg["runner"].get("snapshot", False))
        sb = self._sb_cache.get(p.container, (0, None))[1] if p.container else None
        if sb is not None:
            sv = dict(e.split("=", 1) for e in sb.env if "=" in e).get("GPULAKE_SNAPSHOT")
            if sv is not None:
                snap = sv.strip().lower() in ("1", "true", "yes", "on")
        return {"agent": f"{p.user}/{p.agent}", "sandbox": p.container,
                "job_defaults": {"snapshot": snap},
                "leases": [self.lease_view(l) for l in mine[-10:]],
                "jobs": [self.job_view(j) for j in jobs[-10:]],
                "server": self.pool_summary(), "gpu_models": self.gpu_models(p), "budgets": self.budgets(p),
                "spent_usd": round(self.spent_usd(p.user, p.agent), 4),
                "limits": {"max_gpus_per_lease": lim.max_gpus_per_lease,
                           "max_hours_per_lease": lim.max_hours_per_lease,
                           "max_concurrent_gpus": lim.max_concurrent_gpus,
                           "idle_reclaim_min": self.policy.idle_reclaim / 60}}

    def admin_status(self) -> dict:
        now = self.clock()
        held = self._held()
        lingering = self._lingering()
        gpus = []
        pool = {r["uuid"]: r for r in self.pool()}
        shared = {f["uuid"]: dict(f, since=iso(l["foreign_since"]))
                  for l in self.store.leases("state='granted' AND foreign_since IS NOT NULL")
                  for f in json.loads(l["foreign_json"] or "[]")}
        for u, g in sorted(self.gpus.items(), key=lambda kv: kv[1].index):
            st = pool.get(u, {}).get("state", "unmanaged")
            gpus.append({"index": g.index, "uuid": u, "pool": st,
                         "lease": f"L{held[u]}" if u in held else None,
                         "lingering_job": f"J{lingering[u]}" if u in lingering else None,
                         "busy": self._busy(u), "mem_used_mib": g.mem_used_mib, "util": g.util,
                         "foreign_on_lease": shared.get(u),
                         "allocatable": st == "active" and u not in held
                                        and self._allocatable(u, now, lingering)})
        return {"gpus": gpus, "summary": self.pool_summary(),
                "leases": [dict(self.lease_view(l, owner=False), agent=f"{l['user']}/{l['agent']}")
                           for l in self.store.leases(f"state IN {OPEN}")],
                "jobs": [self.job_view(j) for j in self.store.jobs("state IN ('starting','running')")],
                "backends": self.runner.describe() if hasattr(self.runner, "describe") else [],
                "usd_caps": self.caps_report()}

    # ================================================================ billing: what costs money now
    LINGER_S = 60.0   # a job container whose job ended this long ago and still runs is left over (a stop that failed)

    async def _job_containers(self) -> list[dict]:
        """this instance's local job containers (Docker, labelled gpulake.job) with their job and lease"""
        local = getattr(self.runner, "local", self.runner)
        if not hasattr(local, "list_job_containers"):
            return []
        try:
            conts = await local.list_job_containers()
        except Exception as e:
            log.warning("billing: listing job containers failed: %s", e)
            return []
        out, now = [], self.clock()
        for jid, (name, running) in sorted(conts.items()):
            j = self.store.job(jid)
            l = self.store.lease(j["lease_id"]) if j and j.get("lease_id") else None
            ended = (j or {}).get("ended")
            live = bool(j) and j["state"] in ("queued", "starting", "running")
            out.append({"job_id": f"J{jid}", "container": name, "running": bool(running),
                        "state": j["state"] if j else "unknown", "lease_id": f"L{l['id']}" if l else None,
                        "agent": f"{l['user']}/{l['agent']}" if l else None,
                        "left_over": bool(running) and not live and (ended is None or now - ended >= self.LINGER_S)})
        return out

    async def billing(self, list_now: bool = False) -> dict:
        """GET /admin/billing: per backend the machines that exist (state, lease or idle, $/h, since, keep-warm
        deadline), those given up whose terminate is not confirmed, the provider's machines under our prefix that we
        do not know (orphans, from the last listing; list_now: listed now), the open leases with their $/h, and this
        host's job containers (left_over: its job ended, the container still runs)."""
        remotes = list(getattr(self.runner, "remotes", []))
        if list_now:
            await asyncio.gather(*(r.refresh_listing() for r in remotes if not r.owned))
        now = time.time()
        backends = [r.billing_view(now) for r in remotes]
        leases = [dict(self.lease_view(l, owner=False), agent=f"{l['user']}/{l['agent']}")
                  for l in self.store.leases(f"state IN {OPEN}")]
        return {"at": now, "backends": backends, "leases": leases,
                "jobs": [dict(self.job_view(j), agent=f"{j['user']}/{j['agent']}")
                         for j in self.store.jobs("state IN ('starting','running')")],
                "containers": await self._job_containers(),
                "usd_per_hour": round(sum(b["usd_per_hour"] for b in backends), 4)}

    async def billing_sweep(self, idle_now: bool = False, owners=None, containers: bool = True, machines=None) -> dict:
        """POST /admin/billing/sweep: every cloud backend's forced sweep (PodBackend.sweep) side by side, and this
        host's left-over job containers removed (containers). A machine or a container of a lease that is open is
        never touched. -> {terminated, remaining, removed_containers, errors, billing (the report after it)}"""
        remotes = [r for r in getattr(self.runner, "remotes", []) if not r.owned]
        res = await asyncio.gather(*(r.sweep(idle_now=idle_now, owners=owners, machines=machines) for r in remotes),
                                   return_exceptions=True)
        out = {"terminated": [], "remaining": [], "removed_containers": [], "errors": []}
        for r, x in zip(remotes, res):
            if isinstance(x, BaseException):
                out["errors"].append({"backend": r.name, "error": str(x)[:300] or type(x).__name__})
                continue
            out["terminated"] += [dict(t, backend=r.name, provider=x["provider"]) for t in x["terminated"]]
            out["remaining"] += [dict(t, backend=r.name, provider=x["provider"]) for t in x["remaining"]]
            if x.get("error"):
                out["errors"].append({"backend": r.name, "error": x["error"]})
        if containers:
            local = getattr(self.runner, "local", self.runner)
            for c in await self._job_containers():
                if c["left_over"] and hasattr(local, "remove"):
                    try:
                        await local.remove(c["container"])
                        out["removed_containers"].append(c["container"])
                        log.info("billing sweep: removed left-over job container %s (%s %s)", c["container"],
                                 c["job_id"], c["state"])
                    except Exception as e:
                        out["errors"].append({"container": c["container"], "error": str(e)[:300]})
        out["billing"] = await self.billing()
        return out

    async def give_back_all(self, why: str = "everything is given back") -> dict:
        """POST /admin/billing/give_back: end every lease and terminate every rented machine, leased or not, each
        confirmed with its provider. For a program that quits. -> {remaining: [{backend, id}], errors}"""
        for l in self.store.leases("state IN ('queued','granted')"):
            self.end_lease(l, "revoked", why)
        remotes = [r for r in getattr(self.runner, "remotes", []) if not r.owned]
        res = await asyncio.gather(*(r.give_back_all() for r in remotes), return_exceptions=True)
        out = {"remaining": [], "errors": []}
        for r, x in zip(remotes, res):
            if isinstance(x, BaseException):
                out["errors"].append({"backend": r.name, "error": str(x)[:300] or type(x).__name__})
                x = list(r.gone)
            out["remaining"] += [{"backend": r.name, "id": mid} for mid in x]
        return out

    def caps_report(self) -> list[dict]:
        """Caps set by an admin (gpuctl token create --usd, gpuctl cap), with what has been spent against them."""
        now, out = self.clock(), []
        for c in self.store.q("SELECT * FROM usd_caps ORDER BY user, agent"):
            b = Budget(0.0, c["window"], usd=c["usd"], since=c["since"])
            ls = self._usd_leases(c["user"], c["agent"] or None, max(spend.window_start(b, now), 0.0))
            out.append(dict(spend.report("agent" if c["agent"] else "user", b, ls, now),
                            user=c["user"], agent=c["agent"] or None, since=iso(c["since"]),
                            window_s=c["window"] or None))
        return out
