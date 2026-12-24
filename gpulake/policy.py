"""Policy: admission control, extension control, priority.

Pure functions over lease rows (dicts from the store) so they are easy to test.

Accounting:
  * usage   = GPU-hours actually held (granted -> ended/now), clipped to the window
  * reserved = remaining declared time of granted leases + full size of queued ones
  A request is admitted if, for every budget, usage + reserved + request <= limit.
  On release only actual usage is charged; the unused reservation is freed.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field

from .config import deep_merge, parse_duration


@dataclass
class Budget:
    gpu_hours: float
    window: float  # seconds (USD caps of one agent token: 0, counted from `since` instead)
    usd: float | None = None      # a dollar budget (gpulake.spend) instead of GPU-hours
    since: float | None = None    # USD cap set on an agent token: counts what its leases cost from then on

    def label(self) -> str:
        if self.usd is not None and not self.window:
            import datetime as dt
            t = dt.datetime.fromtimestamp(self.since or 0).astimezone().strftime("%Y-%m-%d %H:%M")
            return f"${self.usd:.2f} since {t}"
        w = self.window
        unit = f"{w/86400:g}d" if w % 86400 == 0 else f"{w/3600:g}h" if w % 3600 == 0 else f"{w/60:g}m"
        if self.usd is not None:
            return f"${self.usd:.2f} / {unit}"
        return f"{self.gpu_hours:g} GPU-h / {unit}"


def parse_budgets(lst) -> list[Budget]:
    """[{gpu_hours, window}] and [{usd, window}] entries (one entry may carry both)."""
    out = []
    for b in lst or []:
        if "gpu_hours" not in b and "usd" not in b:
            raise ValueError(f"budget {b!r}: needs gpu_hours or usd")
        if "gpu_hours" in b:
            out.append(Budget(float(b["gpu_hours"]), parse_duration(b["window"])))
        if "usd" in b:
            out.append(Budget(0.0, parse_duration(b["window"]), usd=float(b["usd"])))
    return out


@dataclass
class Limits:
    max_gpus_per_lease: int | None = None
    max_hours_per_lease: float | None = None
    max_concurrent_gpus: int | None = None
    max_pending_requests: int | None = None
    max_extensions: int | None = None
    priority: float = 0
    budgets: list[Budget] = field(default_factory=list)
    backends: list[str] | None = None   # GPU backends this agent's leases may use ("local", "runpod", ...); None: any

    @classmethod
    def from_dict(cls, d: dict) -> "Limits":
        return cls(
            max_gpus_per_lease=d.get("max_gpus_per_lease"),
            max_hours_per_lease=d.get("max_hours_per_lease"),
            max_concurrent_gpus=d.get("max_concurrent_gpus"),
            max_pending_requests=d.get("max_pending_requests"),
            max_extensions=d.get("max_extensions"),
            priority=d.get("priority", 0) or 0,
            budgets=parse_budgets(d.get("budgets")),
            backends=list(d["backends"]) if d.get("backends") else None,
        )


@dataclass
class Decision:
    ok: bool
    hours: float | None = None
    reason: str = ""
    retry_at: float | None = None
    notes: list[str] = field(default_factory=list)
    retryable: bool = False  # denial clears by itself once open leases end or the budget window rolls


def usage(leases, start: float, end: float, now: float) -> float:
    """GPU-hours held inside [start, end]."""
    tot = 0.0
    for l in leases:
        if l["granted"] is None:
            continue
        s = l["granted"]
        e = min(l["ended"] if l["ended"] is not None else now, now)
        ov = min(e, end) - max(s, start)
        if ov > 0:
            tot += l["gpus"] * ov
    return tot / 3600


def reserved(leases, now: float) -> float:
    tot = 0.0
    for l in leases:
        if l["state"] == "granted":
            tot += l["gpus"] * max(0.0, l["expires"] - now) / 3600
        elif l["state"] == "queued":
            tot += l["gpus"] * l["hours"]
    return tot


def _fmt_t(t: float) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(t).astimezone().strftime("%H:%M")


class Policy:
    def __init__(self, pcfg: dict):
        self.cfg = pcfg
        self.idle_reclaim = parse_duration(pcfg["idle_reclaim"])
        self.idle_reclaim_contended = min(parse_duration(pcfg.get("idle_reclaim_contended", pcfg["idle_reclaim"])),
                                          self.idle_reclaim)
        self.claim_deadline = parse_duration(pcfg.get("claim_deadline", 0))
        self.expiry_warning = parse_duration(pcfg["expiry_warning"])
        self.expiry_grace = parse_duration(pcfg["expiry_grace"])
        self.min_hours = float(pcfg.get("min_hours", 0.05))

    def agent_limits(self, user: str, agent: str) -> Limits:
        d = self.cfg["defaults"]
        key = f"{user}/{agent}"
        for pat, over in (self.cfg.get("agents") or {}).items():
            if fnmatch.fnmatchcase(key, pat):
                d = deep_merge(d, over)
        return Limits.from_dict(d)

    def _user_cfg(self, user: str) -> dict:
        users = self.cfg.get("users") or {}
        return deep_merge(users.get("default") or {}, users.get(user) or {})

    def user_exempt(self, user: str, agent: str) -> bool:
        """Agents matching the user's `exempt_agents` patterns (e.g. "*.verify": graders) are outside the user's
        limits: their requests are not checked against them and their leases do not count toward them."""
        return any(fnmatch.fnmatchcase(agent, p) for p in self._user_cfg(user).get("exempt_agents") or [])

    def user_limits(self, user: str, agent: str | None = None) -> Limits:
        """The user's limits (shared by all its agents); none for an agent exempt from them."""
        if agent is not None and self.user_exempt(user, agent):
            return Limits()
        return Limits.from_dict(self._user_cfg(user))

    @property
    def max_window(self) -> float:
        ws = [Budget(0, parse_duration(b["window"])).window for b in self.cfg["defaults"].get("budgets", [])]
        for grp in ("agents", "users"):
            for v in (self.cfg.get(grp) or {}).values():
                ws += [parse_duration(b["window"]) for b in (v or {}).get("budgets", [])]
        return max(ws, default=0)

    # ------------------------------------------------------------------ budgets
    def _check_budgets(self, scope: str, budgets, leases, need: float, now: float) -> Decision | None:
        """Return a denial if `need` more GPU-hours would exceed any budget."""
        res = reserved(leases, now)
        for b in budgets:
            if b.usd is not None:   # dollars: checked by the coordinator (gpulake.spend), which knows the rates
                continue
            used = usage(leases, now - b.window, now, now)
            if used + res + need <= b.gpu_hours + 1e-9:
                continue
            avail = max(0.0, b.gpu_hours - used - res)
            msg = (f"{scope} budget {b.label()} exhausted: used {used:.2f}, reserved by open leases "
                   f"{res:.2f}, requested {need:.2f} GPU-h (available now: {avail:.2f}).")
            retry = None
            if need > b.gpu_hours:
                msg += " The request is larger than the whole budget; ask for fewer GPUs or hours."
            elif res + need > b.gpu_hours + 1e-9:
                msg += " Release or finish your open leases first."
            else:
                retry = self._retry_at(leases, b, res + need, now)
                if retry:
                    msg += f" The full request fits again at {_fmt_t(retry)}."
            return Decision(False, reason=msg, retry_at=retry, retryable=need <= b.gpu_hours)
        return None

    @staticmethod
    def _retry_at(leases, b: Budget, need_total: float, now: float) -> float | None:
        """Earliest t at which past usage still inside [t-window, now] leaves room for need_total."""
        step = max(60.0, b.window / 2000)
        t = now
        while t <= now + b.window:
            t += step
            if usage(leases, t - b.window, now, now) + need_total <= b.gpu_hours + 1e-9:
                return t
        return None

    def budget_report(self, scope: str, budgets, leases, now: float) -> list[dict]:
        res = reserved(leases, now)
        out = []
        for b in budgets:
            if b.usd is not None:
                continue
            used = usage(leases, now - b.window, now, now)
            out.append({"scope": scope, "budget": b.label(), "used_gpu_hours": round(used, 3),
                        "reserved_gpu_hours": round(res, 3),
                        "available_gpu_hours": round(max(0.0, b.gpu_hours - used - res), 3)})
            if scope == "user":
                out[-1]["note"] = "shared by all agents of this user: their GPU use counts here too"
        return out

    # ------------------------------------------------------------------ admission
    def admit(self, user, agent, gpus: int, hours: float, pool_capacity: int,
              agent_leases, user_leases, now: float) -> Decision:
        """agent_leases / user_leases: open leases + leases that overlap the longest window."""
        al, ul = self.agent_limits(user, agent), self.user_limits(user, agent)
        notes = []
        if gpus < 1:
            return Decision(False, reason="gpus must be >= 1")
        if hours <= 0:
            return Decision(False, reason="hours must be > 0")
        if pool_capacity == 0:
            return Decision(False, reason="the GPU pool is empty; ask an admin to add GPUs")
        if gpus > pool_capacity:
            return Decision(False, reason=f"the GPU pool has only {pool_capacity} GPU(s); you asked for {gpus}")
        if al.max_gpus_per_lease is not None and gpus > al.max_gpus_per_lease:
            return Decision(False, reason=f"max {al.max_gpus_per_lease} GPUs per lease for your agent")
        if hours < self.min_hours:
            hours = self.min_hours
            notes.append(f"time raised to the minimum, {self.min_hours * 60:g} min")
        if al.max_hours_per_lease is not None and hours > al.max_hours_per_lease:
            notes.append(f"hours clamped from {hours:g} to the per-lease max {al.max_hours_per_lease:g}; "
                         "use gpu_extend later if you need more")
            hours = float(al.max_hours_per_lease)

        open_a = [l for l in agent_leases if l["state"] in ("queued", "granted")]
        pending = [l for l in open_a if l["state"] == "queued"]
        if al.max_pending_requests is not None and len(pending) >= al.max_pending_requests:
            ids = ", ".join(f"L{l['id']}" for l in pending)
            return Decision(False, reason=f"you already have {len(pending)} queued request(s) ({ids}); "
                                          "wait for it or release it first", retryable=True)
        for lim, leases, scope in ((al, agent_leases, "agent"), (ul, user_leases, "user")):
            if lim.max_concurrent_gpus is None:
                continue
            held = sum(l["gpus"] for l in leases if l["state"] in ("queued", "granted"))
            if held + gpus > lim.max_concurrent_gpus:
                return Decision(False, reason=f"{scope} limit: at most {lim.max_concurrent_gpus} GPUs held or "
                                              f"queued at once; you have {held}",
                                retryable=gpus <= lim.max_concurrent_gpus)

        need = gpus * hours
        for lim, leases, scope in ((al, agent_leases, "agent"), (ul, user_leases, "user")):
            d = self._check_budgets(scope, lim.budgets, leases, need, now)
            if d:
                d.notes = notes
                return d
        return Decision(True, hours=hours, notes=notes)

    def check_extend(self, lease, extra_hours: float, agent_leases, user_leases,
                     queued_waiting: int, now: float) -> Decision:
        al, ul = self.agent_limits(lease["user"], lease["agent"]), self.user_limits(lease["user"], lease["agent"])
        if extra_hours <= 0:
            return Decision(False, reason="hours must be > 0")
        if al.max_extensions is not None and lease["extensions"] >= al.max_extensions:
            return Decision(False, reason=f"lease already extended {lease['extensions']} time(s) (max {al.max_extensions})")
        total = (lease["expires"] - lease["granted"]) / 3600 + extra_hours
        if al.max_hours_per_lease is not None and total > al.max_hours_per_lease + 1e-9:
            return Decision(False, reason=f"lease would last {total:.2f}h, over the per-lease max "
                                          f"{al.max_hours_per_lease:g}h; release and request again")
        if queued_waiting:
            return Decision(False, reason=f"{queued_waiting} request(s) are waiting for GPUs; finish up and "
                                          "release, then request again")
        need = lease["gpus"] * extra_hours
        for lim, leases, scope in ((al, agent_leases, "agent"), (ul, user_leases, "user")):
            d = self._check_budgets(scope, lim.budgets, leases, need, now)
            if d:
                return d
        return Decision(True, hours=extra_hours)

    def priority(self, user, agent) -> float:
        return self.agent_limits(user, agent).priority
