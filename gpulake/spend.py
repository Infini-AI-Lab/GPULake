"""Dollars: what leases cost, and USD caps (per agent token, per agent, per user).

A lease has a rate, usd_per_hour (for all its GPUs): its backend's `usd_per_gpu_hour` from the config when set
(local GPUs and owned servers; any backend may set it, overriding the provider's price), else what its rented machine
costs (the provider's price, apportioned per GPU when the machine holds more GPUs than the lease), estimated until the
machine exists. A lease accrues cost while it is held: rate x (granted -> ended, or now), the same time the GPU-hour
budgets charge (a rented machine's boot is not charged to the lease; the backend's spend_limit_usd counts every
machine's whole life, warm periods included). usd_once: the one-time charge of the machine rented for the lease (a
Vast.ai host's price for the download of the image and the weights), counted when the lease was granted.

  spent     = cost accrued inside the cap's window (a token's cap: since the cap was set)
  committed = what open leases may still cost: rate x time left (granted), rate x hours (queued)

A request is admitted if, for every cap, spent + committed + rate x hours <= cap. A lease of rate 0 (a free GPU)
always fits, whatever the cap (0 included), and is never stopped by one. Pure functions over lease rows.
"""
from __future__ import annotations

import math

EPS = 1e-6


def rate(l: dict) -> float:
    return float(l.get("usd_per_hour") or 0.0)


def cost(l: dict, start: float, end: float, now: float) -> float:
    """What the lease accrued inside [start, end]."""
    r = rate(l)
    if not r or l.get("granted") is None:
        return 0.0
    e = min(l["ended"] if l.get("ended") is not None else now, now)
    ov = min(e, end) - max(l["granted"], start)
    once = float(l.get("usd_once") or 0.0) if start <= l["granted"] <= end else 0.0
    return (r * ov / 3600 if ov > 0 else 0.0) + once


def window_start(b, now: float) -> float:
    """Where a USD budget starts counting: its rolling window, and never before a token cap was set."""
    s = now - b.window if b.window else -math.inf
    return max(s, b.since) if b.since is not None else s


def spent(leases, b, now: float) -> float:
    return sum(cost(l, window_start(b, now), now, now) for l in leases)


def committed(leases, now: float) -> float:
    tot = 0.0
    for l in leases:
        r = rate(l)
        if not r:
            continue
        if l["state"] == "granted" and l.get("expires") is not None:
            tot += r * max(0.0, l["expires"] - max(now, l.get("granted") or now)) / 3600
        elif l["state"] == "queued":
            tot += r * l["hours"]
    return tot


def burn(leases) -> float:
    """$/hour the scope's granted leases cost right now."""
    return sum(rate(l) for l in leases if l["state"] == "granted" and l.get("granted") is not None)


def report(scope: str, b, leases, now: float) -> dict:
    s, c = spent(leases, b, now), committed(leases, now)
    d = {"scope": scope, "budget": b.label(), "cap_usd": round(b.usd, 2), "spent_usd": round(s, 4),
         "committed_usd": round(c, 4), "remaining_usd": round(max(0.0, b.usd - s - c), 4)}
    if b.since is not None and not b.window:
        d["note"] = "this agent token's cap: what its leases cost since it was set"
    elif scope == "user":
        d["note"] = "shared by all agents of this user: their leases count here too"
    return d


def fits(r: float | None, hours: float, remaining: float) -> bool:
    """Does a lease at rate r (None: not known yet) for `hours` fit in what is left of a cap?"""
    if r is None:
        return remaining > EPS   # (enforced as it accrues once the machine's price is known)
    return r <= 0 or r * hours <= remaining + EPS


def fmt_usd(x: float) -> str:
    return f"${x:,.2f}" if abs(x) >= 0.995 or x == 0 else f"${x:.3f}"
