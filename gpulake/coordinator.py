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

from .config import parse_duration
from .inventory import resolve
from .policy import Decision, Policy, usage
from .runner import GpuFault, MachineUnavailable, GONE, RunnerError, Sandbox

LOST = "machine lost: "   # (gpulake.remote.LOST) a job error meaning the machine failed, not the job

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
        self._moving: dict[int, str] = {}       # job -> why it is being moved off a booting machine
        self._avoid: dict[int, set] = {}        # requeued lease -> GPUs it must not get (the ones it left)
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
        Host token: only accepted from this machine's loopback; cannot run jobs."""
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
                      want: tuple | None = None) -> int:
        now = self.clock()
        lid = self.store.x("INSERT INTO leases(user,agent,gpus,hours,purpose,state,priority,created,queued_at,"
                           "sandbox,autorun_job) VALUES(?,?,?,?,?,'queued',?,?,?,?,?)", p.user, p.agent, int(gpus),
                           d.hours, (purpose or "")[:500], self.policy.priority(p.user, p.agent), now, now,
                           p.container, autorun_job)
        if want and (want[0] or want[1]):
            self.store.update_lease(lid, want_backends=json.dumps(want[0]) if want[0] else None,
                                    want_gpu_type=want[1])
        log.info("L%d requested by %s/%s: %d GPU x %.2fh (%s)%s%s", lid, p.user, p.agent, gpus, d.hours, purpose,
                 f" to run J{autorun_job}" if autorun_job else "",
                 f" on {want[0] or 'any backend'}{', ' + want[1] if want[1] else ''}" if want and any(want) else "")
        return lid

    # ---------------------------------------------------------------- where a lease may run
    def backend_names(self) -> list[str]:
        return ["local"] + [r.name for r in getattr(self.runner, "remotes", [])]

    def _want(self, backend=None, gpu_type=None) -> tuple:
        """An agent's choice of backends ("runpod", "local,vast", ["vast"]) and GPU type ("4090", "H200", "8.9",
        "sm_89"), checked. (None, None): the scheduler picks."""
        names = None
        if backend:
            names = [x.strip() for x in (backend.split(",") if isinstance(backend, str) else backend) if x.strip()]
            bad = [x for x in names if x not in self.backend_names()]
            if bad:
                raise ApiError(400, f"unknown backend {', '.join(bad)}; this server has: "
                                    f"{', '.join(self.backend_names())} (omit it to let the scheduler pick)")
        return names or None, (str(gpu_type).strip() or None) if gpu_type else None

    @staticmethod
    def _type_ok(g, gpu_type: str | None) -> bool:
        if not gpu_type:
            return True
        t = gpu_type.lower().replace("nvidia", "").strip()
        cc = (getattr(g, "compute_cap", "") or "")
        return bool(t) and (t in (g.name or "").lower() or t == cc or t == "sm_" + cc.replace(".", ""))

    def _gpu_ok(self, uuid: str, user: str, agent: str, want_backends, want_type) -> bool:
        """May a lease of this agent, asking for these backends / GPU type, get this GPU?"""
        b = self._group(uuid)
        allowed = self.policy.agent_limits(user, agent).backends
        if allowed is not None and b not in allowed:
            return False
        if want_backends and b not in want_backends:
            return False
        return self._type_ok(self.gpus.get(uuid), want_type) if want_type else True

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
                                want=(json.loads(l["want_backends"]) if l["want_backends"] else None,
                                      l["want_gpu_type"]))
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
            else:
                why = "free, but reserved for a request ahead of yours" if ahead else "free (being assigned now)"
            reasons.setdefault(why, []).append(self._gpu_label(u))
        if not reasons:
            out.append("no GPU in the pool matches this request right now")
        for why, labels in reasons.items():
            out.append(f"{', '.join(labels)}: {why}")
        return out

    def _lease_gpu_ok(self, l: dict, uuid: str) -> bool:
        wb = json.loads(l["want_backends"]) if l.get("want_backends") else None
        return self._gpu_ok(uuid, l["user"], l["agent"], wb, l.get("want_gpu_type"))

    def _unfit(self, p: Principal, gpus: int, want: tuple) -> dict | None:
        """A denial when no machine in the pool could ever give this request its GPUs."""
        if not any(want) and gpus > self.capacity():
            return None   # simply more GPUs than the pool has: the policy's own denial says so
        sizes: dict[str, int] = {}
        for r in self.pool():
            if r["state"] == "active" and self._gpu_ok(r["uuid"], p.user, p.agent, *want):
                sizes[self._group(r["uuid"])] = sizes.get(self._group(r["uuid"]), 0) + 1
        if max(sizes.values(), default=0) >= gpus:
            return None
        asked = " and ".join(x for x in (f"backend {', '.join(want[0])}" if want[0] else "",
                                         f"GPU type {want[1]!r}" if want[1] else "") if x) or "your allowed backends"
        if want[0] and "local" in want[0] and not self.has_local_gpus():
            asked += " (this server has no GPUs of its own: all its GPUs are on other machines)"
        return {"state": "denied", "retryable": False,
                "reason": f"no machine here has {gpus} GPU(s) matching {asked}"
                          + (f" (most: {max(sizes.values())})" if sizes else ""),
                "options": self.gpu_models(p),
                "hint": "choose from options (backend / name / compute_capability), or omit --backend and "
                        "--gpu-type to let the scheduler pick"}

    def request(self, p: Principal, gpus: int, hours: float, purpose: str = "", backend=None,
                gpu_type=None) -> dict:
        want = self._want(backend, gpu_type)
        unfit = self._unfit(p, int(gpus), want)
        if unfit:
            return unfit
        d, denial = self._admit(p, gpus, hours)
        if denial:
            return denial
        lid = self._insert_lease(p, gpus, d, purpose, want=want)
        self.schedule()
        v = self.lease_view(self.store.lease(lid))
        if d.notes:
            v["notes"] = d.notes
        return v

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

    def release(self, p: Principal, lid) -> dict:
        l = self.own_lease(p, lid)
        if l["state"] in ("queued", "granted"):
            self.end_lease(l, "released", "released by agent")
            self.schedule()
        return self.lease_view(self.store.lease(l["id"]))

    def end_lease(self, l: dict, state: str, reason: str):
        now = self.clock()
        if l["state"] == "queued":
            state = "cancelled" if state == "released" else state
        self.store.update_lease(l["id"], state=state, ended=now, end_reason=reason)
        self._avoid.pop(l["id"], None)
        self._lease_notes.pop(l["id"], None)
        for u in l["gpu_uuids"]:
            self.released_at[u] = now
        for j in self.store.jobs("lease_id=? AND state IN ('starting','running')", l["id"]):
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
        Pool order, except that a backend may rank its GPUs for the lease (a rented machine still warm for this
        agent first; one warm for another agent last, so it is not given up needlessly)."""
        if l:
            avoid = self._avoid.get(l["id"], ())
            ok = [u for u in free if self._lease_gpu_ok(l, u)]
            # GPUs it was just lost on: others first, but not at the price of waiting (on a rented backend the
            # same slot means a new machine anyway)
            free = sorted(ok, key=lambda u: u in avoid)
        if l and hasattr(self.runner, "preference"):
            free = sorted(free, key=lambda u: self.runner.preference(l, u))   # stable: pool order within a rank
        by: dict[str, list[str]] = {}
        for u in free:
            g = by.setdefault(self._group(u), [])
            g.append(u)
            if len(g) == n:
                return g
        return None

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
                if l["sandbox"] is None:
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
                elif not g.procs and g.mem_used_mib >= self.busy_mem and l["sandbox"] is not None:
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
            else:
                if c:
                    await self.runner.remove(c[0])
                self.store.update_job(j["id"], state="lost", ended=self.clock(), error="lost across restart")
        for jid, (name, _) in conts.items():
            await self.runner.remove(name)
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
                         snapshot: bool | None = None, sync=None) -> dict:
        """notify_signal: opt-in signal (e.g. USR1) sent to the job's main process notify_before seconds
        before the lease expires, so it can checkpoint. Unhandled, most signals terminate a process.
        snapshot: start the job from a snapshot of the sandbox's filesystem (default: runner.snapshot)."""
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
        if notify_signal:
            notify_signal = norm_signal(notify_signal)
            notify_before = float(notify_before if notify_before is not None else self.notify_before)
            if not 0 < notify_before <= 3600:
                raise ApiError(400, "notify_before must be in (0, 3600] seconds")
        else:
            notify_signal, notify_before = None, None
        if not p.container:
            raise ApiError(400, "cannot run jobs: this token is not bound to a sandbox container "
                                "(jobs are started next to the calling container)")
        sb = await self.sandbox(p.container, max_age=0)
        if sb is None or not sb.running:
            raise ApiError(409, f"sandbox container {p.container!r} is not running")
        cwd = cwd or sb.workdir
        snapshot = self._snapshot_choice(snapshot, env, sb)
        warnings = self._cwd_warnings(cwd, sb, snapshot)
        if l["gpu_uuids"] and self._group(l["gpu_uuids"][0]) != "local":
            warnings = []   # a remote job copies its working directory: the local-sharing warnings don't apply
        if env is None:
            env = dict(e.split("=", 1) for e in sb.env if "=" in e)
        # A sandbox that runs as a non-root user can't ask for another user (e.g. root) in its jobs.
        if user is None or (sb.user and sb.user.split(":")[0] not in ("0", "root")):
            user = sb.user
        now = self.clock()
        jid = self.store.x("INSERT INTO jobs(lease_id,user,agent,argv,cwd,detach,state,created,started,"
                           "notify_signal,notify_before,snapshot) VALUES(?,?,?,?,?,?,'starting',?,?,?,?,?)",
                           l["id"], p.user, p.agent, json.dumps(argv), cwd, int(bool(detach)), now, now,
                           notify_signal, notify_before, int(snapshot))
        self.store.update_lease(l["id"], last_active=now)
        sync = self._sync_paths(sync)
        for attempt in range(3):
            only = not self.store.jobs("lease_id=? AND id<>? AND state IN ('starting','running')", l["id"], jid)
            ok = await self._start_job(l, jid, sb, argv, cwd, env, user, snapshot, sync=sync, requeue=only)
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
        v = self.job_view(self.store.job(jid))
        v["warnings"] = warnings + self.lease_view(self.store.lease(l["id"]))["warnings"]
        note = self.runner.job_note(jid) if hasattr(self.runner, "job_note") else None
        if note:
            v["notes"] = [note]
        return v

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
                         pretaken: bool = False, requeue: bool = False, sync=()) -> bool | str:
        """Start job jid (state 'starting') on lease l. False if the runner could not start it; "requeue" (only
        when requeue=True) if the machine behind the lease's GPUs could not be had, so the job can wait for others."""
        try:
            kw = {"pretaken": True} if pretaken else {}
            if sync:
                kw["sync"] = list(sync)
            self._launching[jid] = l["id"]
            try:
                name = await self.runner.start(jid, l["id"], l["gpu_uuids"], sb, argv, cwd, env, user,
                                               snapshot=snapshot, **kw)
            finally:
                self._launching.pop(jid, None)
        except MachineUnavailable as e:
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
                     snapshot: bool | None = None, backend=None, gpu_type=None, sync=None) -> dict:
        """Queue a job that starts by itself once `gpus` GPUs are free, and releases them when it exits.
        The caller does not wait: it gets the job id at once and polls (or is told on its next call).
        With snapshot, the sandbox is captured now, so the job runs what the agent had at submit time."""
        if not argv or not all(isinstance(a, str) for a in argv):
            raise ApiError(400, "argv must be a non-empty list of strings")
        if not p.container:
            raise ApiError(400, "cannot submit jobs: this token is not bound to a sandbox container "
                                "(jobs are started next to the calling container)")
        sb = await self.sandbox(p.container, max_age=0)
        if sb is None or not sb.running:
            raise ApiError(409, f"sandbox container {p.container!r} is not running")
        want = self._want(backend, gpu_type)
        unfit = self._unfit(p, int(gpus), want)
        if unfit:
            return unfit
        cwd = cwd or sb.workdir
        missing = await self._missing_files(sb, cwd, argv)
        if missing:   # fail now, not after waiting in the queue (and, on a rented GPU, after its machine boots)
            return {"state": "denied", "retryable": False,
                    "reason": f"{', '.join(missing)} not found in your sandbox (relative to {cwd}): build or create it "
                              f"before submitting (the job runs exactly this command, from this directory)"}
        d, denial = self._admit(p, gpus, hours)
        if denial:
            return denial
        snapshot = self._snapshot_choice(snapshot, env, sb)
        warnings = self._cwd_warnings(cwd, sb, snapshot)
        if not snapshot and sb.shared_path(cwd):
            warnings.append("the job reads your files when it starts, not now: if you keep editing them while it "
                            "is queued, it runs the edited version (copy the candidate to its own directory, "
                            "or submit with --snapshot)")
        if user is None or (sb.user and sb.user.split(":")[0] not in ("0", "root")):
            user = sb.user
        now = self.clock()
        jid = self.store.x("INSERT INTO jobs(lease_id,user,agent,argv,cwd,detach,state,created,snapshot) "
                           "VALUES(0,?,?,?,?,1,'queued',?,?)", p.user, p.agent, json.dumps(argv), cwd, now,
                           int(snapshot))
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
        if denial:
            self._specs.pop(jid, None)
            self.store.update_job(jid, state="cancelled", ended=self.clock(), error="denied: " + denial["reason"])
            if snapshot and hasattr(self.runner, "drop_snapshot"):
                await self.runner.drop_snapshot(jid)
            return denial
        lid = self._insert_lease(p, gpus, d, purpose or " ".join(argv)[:200], autorun_job=jid, want=want)
        self.store.update_job(jid, lease_id=lid)
        self.schedule()
        v = self.job_view(self.store.job(jid))
        v["warnings"] = warnings
        if d.notes:
            v["notes"] = d.notes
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
        sb = await self.sandbox(l["sandbox"], max_age=0) if l["sandbox"] else None
        if sb is None or not sb.running:
            self.store.update_job(jid, state="failed", ended=self.clock(), error="sandbox is not running")
            self.end_lease(self.store.lease(lid), "released", f"J{jid} could not start: sandbox is not running")
            self.schedule()
            return
        env = spec.get("env")
        if env is None:  # after a coordinator restart the caller's env is gone: use the sandbox's
            env = dict(e.split("=", 1) for e in sb.env if "=" in e)
        user = spec.get("user", sb.user)
        now = self.clock()
        self.store.update_job(jid, state="starting", started=now)
        self.store.update_lease(lid, last_active=now)
        ok = await self._start_job(self.store.lease(lid), jid, sb, j["argv"], j["cwd"], env, user,
                                   bool(j["snapshot"]), pretaken=bool(j["snapshot"]),
                                   requeue=self._requeues.get(jid, 0) < 3, sync=spec.get("sync") or ())
        if ok == "requeue":   # its machine could not be had: back in the queue, in its old place, for other GPUs
            moved = self._moving.pop(jid, None)
            if not moved:
                self._requeues[jid] = self._requeues.get(jid, 0) + 1
            l = self.store.lease(lid)
            if l["state"] == "granted":   # (first: ending a lease cancels the jobs still queued on it)
                self.end_lease(l, "released", moved or f"J{jid}: its machine is unavailable; the job waits for "
                                                       f"other GPUs")
            self._specs[jid] = spec
            self.store.update_job(jid, state="queued", started=None)
            p = Principal(l["user"], l["agent"], "", l["sandbox"])
            nl = self._insert_lease(p, l["gpus"], Decision(True, hours=l["hours"]), l["purpose"], autorun_job=jid,
                                    want=(json.loads(l["want_backends"]) if l["want_backends"] else None,
                                          l["want_gpu_type"]))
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
        self._started_spec.pop(jid, None)
        if error is None and hasattr(self.runner, "exit_note"):
            error = self.runner.exit_note(jid, j["argv"], code)   # e.g. a tool missing on a rented machine
            if error and not self.has_local_gpus():
                error = error.replace(" `--backend local` runs on this host.", "")
        self.store.update_job(jid, state="exited" if code is not None else "lost", exit_code=code,
                              ended=now, error=error)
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

    async def stop_job(self, p: Principal, jid) -> dict:
        j = self.own_job(p, jid)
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
        if l.get("want_backends") or l.get("want_gpu_type"):
            v["asked_for"] = {k: x for k, x in (("backend", json.loads(l["want_backends"]) if l.get("want_backends")
                                                 else None), ("gpu_type", l.get("want_gpu_type"))) if x}
        if l["granted"] is not None:
            v["backend"] = self._group(l["gpu_uuids"][0]) if l["gpu_uuids"] else None
            v["gpu_names"] = sorted({getattr(self.gpus.get(u), "name", "") for u in l["gpu_uuids"]})
            v["gpu_uuids"] = l["gpu_uuids"]
            v["gpu_indices"] = [getattr(self.gpus.get(u), "index", None) for u in l["gpu_uuids"]]
            v["granted_at"] = iso(l["granted"])
            v["expires_at"] = iso(l["expires"])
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
        return v

    def budgets(self, p: Principal) -> list[dict]:
        now = self.clock()
        al, ul = self.policy.agent_limits(p.user, p.agent), self.policy.user_limits(p.user, p.agent)
        return (self.policy.budget_report("agent", al.budgets, self._scope_leases(p.user, p.agent), now)
                + self.policy.budget_report("user", ul.budgets, self._user_leases(p.user, p.agent), now))

    def pool_summary(self) -> dict:
        now = self.clock()
        pool = self.pool()
        held = self._held()
        lingering = self._lingering()
        return {"pool_gpus": len([r for r in pool if r["state"] == "active"]),
                "free_gpus": len([r for r in pool if r["state"] == "active" and r["uuid"] not in held
                                  and self._allocatable(r["uuid"], now, lingering)]),
                "queued_requests": len(self.store.leases("state='queued'"))}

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
                         + ") and --gpu-type (a model, e.g. a substring of a name above, or a compute capability); "
                           "leave them out and the scheduler picks"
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
                "backends": self.runner.describe() if hasattr(self.runner, "describe") else []}
