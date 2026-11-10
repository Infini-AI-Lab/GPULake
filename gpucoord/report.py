"""Usage report: how well the pool's GPU time was used over a window.

For each pool GPU, three nested measures of the window:
- held:   a lease had the GPU (nobody else could get it);
- job:    a job container was running on it (the lease was not idle);
- active: NVML saw a kernel running (mean SM utilization while one of our leases held the GPU, from
  periodic samples); outside: share of samples where no lease held it but something ran on it (other users).
held - job is time lost to agents holding GPUs while they think, edit or compile.
Per agent: queue waits, GPU time held vs time its jobs ran.
"""
from __future__ import annotations

import json
import statistics


def _union(iv: list[tuple[float, float]], t0: float, t1: float) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted((max(s, t0), min(e, t1)) for s, e in iv if e > t0 and s < t1):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _pct(x: float, d: float) -> float | None:
    return round(100 * x / d, 1) if d > 0 else None


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    return {"n": len(xs), "mean": round(statistics.mean(xs), 1), "p50": round(xs[len(xs) // 2], 1),
            "p90": round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 1), "max": round(xs[-1], 1)}


def usage_report(store, pool_uuids: dict[str, int], t0: float, t1: float, user: str | None = None) -> dict:
    """pool_uuids: uuid -> GPU index. Leases/jobs overlapping [t0, t1] (of `user`, if given)."""
    where, args = "granted IS NOT NULL AND granted < ? AND (ended IS NULL OR ended > ?)", [t1, t0]
    if user:
        where += " AND user=?"
        args.append(user)
    leases = store.leases(where, *args)
    lease_by_id = {l["id"]: l for l in leases}
    jobs = [j for j in store.jobs("lease_id IN (%s)" % ",".join(str(i) for i in lease_by_id) if lease_by_id else "0")
            if j.get("started") is not None or j["state"] != "queued"]
    span = t1 - t0
    gpus = []
    for u, idx in sorted(pool_uuids.items(), key=lambda kv: kv[1]):
        held = [(l["granted"], l["ended"] or t1) for l in leases if u in l["gpu_uuids"]]
        run = [((j.get("started") or j["created"]), j["ended"] or t1) for j in jobs
               if u in lease_by_id[j["lease_id"]]["gpu_uuids"]]
        samples = store.q("SELECT util, mem_mib, lease_id FROM gpu_samples WHERE uuid=? AND t>=? AND t<=?", u, t0, t1)
        utils = [r["util"] for r in samples if r["lease_id"] is not None and r["util"] is not None]  # while leased
        outside = [r for r in samples if r["lease_id"] is None and (r["util"] or 0) > 0]
        held_s, job_s = _union(held, t0, t1), _union(run, t0, t1)
        gpus.append({"gpu": idx, "uuid": u, "held_pct": _pct(held_s, span), "job_pct": _pct(job_s, span),
                     "idle_held_pct": _pct(max(held_s - job_s, 0), span),
                     "sm_util_mean": round(statistics.mean(utils), 1) if utils else None,
                     "sm_active_pct": _pct(sum(1 for x in utils if x > 0), len(utils)) if utils else None,
                     "outside_pct": _pct(len(outside), len(samples)) if samples else None,
                     "samples": len(samples)})
    agents: dict[str, dict] = {}
    for l in leases:
        a = agents.setdefault(f"{l['user']}/{l['agent']}", {"leases": 0, "submitted_jobs": 0, "jobs": 0,
                                                            "held_gpu_s": 0.0, "job_gpu_s": 0.0, "waits": []})
        a["leases"] += 1
        a["held_gpu_s"] += l["gpus"] * max(min(l["ended"] or t1, t1) - max(l["granted"], t0), 0)
        if l["created"] >= t0:
            a["waits"].append(l["granted"] - (l["queued_at"] if l["missed_claims"] else l["created"]))
        if l.get("autorun_job"):
            a["submitted_jobs"] += 1
    for j in jobs:
        l = lease_by_id[j["lease_id"]]
        a = agents[f"{l['user']}/{l['agent']}"]
        a["jobs"] += 1
        s, e = (j.get("started") or j["created"]), (j["ended"] or t1)
        a["job_gpu_s"] += l["gpus"] * max(min(e, t1) - max(s, t0), 0)
    out_agents = {}
    for k, a in sorted(agents.items()):
        out_agents[k] = {"leases": a["leases"], "jobs": a["jobs"], "submitted_jobs": a["submitted_jobs"],
                         "held_gpu_s": round(a["held_gpu_s"], 1), "job_gpu_s": round(a["job_gpu_s"], 1),
                         "used_pct_of_held": _pct(a["job_gpu_s"], a["held_gpu_s"]),
                         "queue_wait_s": _stats(a["waits"])}
    n = len(gpus)
    tot = lambda k: round(sum(g[k] or 0 for g in gpus) / n, 1) if n else None
    all_waits = [w for a in agents.values() for w in a["waits"]]
    utils = [g["sm_util_mean"] for g in gpus if g["sm_util_mean"] is not None]
    return {"window": {"from": t0, "to": t1, "seconds": round(span, 1)}, "user": user,
            "pool": {"gpus": n, "held_pct": tot("held_pct"), "job_pct": tot("job_pct"),
                     "idle_held_pct": tot("idle_held_pct"), "outside_pct": tot("outside_pct"),
                     "sm_util_mean": round(statistics.mean(utils), 1) if utils else None,
                     "queue_wait_s": _stats(all_waits)},
            "gpus": gpus, "agents": out_agents}


def format_report(r: dict) -> str:
    from datetime import datetime
    f = lambda t: datetime.fromtimestamp(t).isoformat(timespec="seconds")
    w, p = r["window"], r["pool"]
    q = p["queue_wait_s"]
    lines = [f"window {f(w['from'])} .. {f(w['to'])} ({w['seconds'] / 60:.1f} min)" + (f", user {r['user']}" if r["user"] else ""),
             f"pool {p['gpus']} GPU(s): held {p['held_pct']}%  running jobs {p['job_pct']}%  "
             f"held but idle {p['idle_held_pct']}%  SM util while leased {p['sm_util_mean']}%  "
             f"busy outside gpucoord {p['outside_pct']}%  "
             + (f"queue wait mean {q['mean']}s p90 {q['p90']}s max {q['max']}s (n={q['n']})" if q["n"] else "no requests"),
             "", f"{'gpu':>4} {'held%':>6} {'job%':>6} {'idle%':>6} {'util%':>6} {'active%':>8} {'outside%':>9}"]
    for g in r["gpus"]:
        lines.append(f"{g['gpu']:>4} {g['held_pct']!s:>6} {g['job_pct']!s:>6} {g['idle_held_pct']!s:>6} "
                     f"{g['sm_util_mean']!s:>6} {g['sm_active_pct']!s:>8} {g['outside_pct']!s:>9}")
    if r["agents"]:
        lines += ["", f"{'agent':<44} {'leases':>6} {'jobs':>5} {'held GPU-s':>10} {'job GPU-s':>9} {'used%':>6} {'wait mean/max s':>16}"]
        for k, a in r["agents"].items():
            qw = a["queue_wait_s"]
            lines.append(f"{k[:44]:<44} {a['leases']:>6} {a['jobs']:>5} {a['held_gpu_s']:>10} {a['job_gpu_s']:>9} "
                         f"{a['used_pct_of_held']!s:>6} {(str(qw.get('mean')) + '/' + str(qw.get('max'))) if qw['n'] else '-':>16}")
    return "\n".join(lines)


def to_json(r: dict) -> str:
    return json.dumps(r, indent=1)
