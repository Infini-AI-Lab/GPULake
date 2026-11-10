"""Summarize a harbor_demo.py run: real agents on different problems sharing one GPU.

    python3 experiments/timeshare/analyze_harbor.py DIR

Prints a per-trial table (reward, session, GPU jobs, GPU time used vs held, queue waits) and the shared
GPU's usage over the run (held / running jobs / SM utilization), and draws DIR/demo-timeline.png.
"""
import glob
import json
import os
import sqlite3
import statistics
import sys
from datetime import datetime


def T(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None


def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def total(iv):
    return sum(e - s for s, e in union(iv))


def main():
    d = sys.argv[1]
    meta = json.load(open(os.path.join(d, "meta.json")))
    con = sqlite3.connect(os.path.join(d, "coord.db"))
    con.row_factory = sqlite3.Row
    leases = [dict(r) for r in con.execute("SELECT * FROM leases")]
    jobs = [dict(r) for r in con.execute("SELECT j.*, l.agent AS lagent FROM jobs j JOIN leases l ON l.id=j.lease_id")]
    samples = [dict(r) for r in con.execute("SELECT t, util, job, lease_id FROM gpu_samples ORDER BY t")]
    trials = []
    for rp in sorted(glob.glob(os.path.join(d, "jobs", "*", "*", "result.json"))):
        r = json.load(open(rp))
        name = r["trial_name"]
        ae, ve = r.get("agent_execution") or {}, r.get("verifier") or {}
        a_name, v_name = f"{name}__env", f"{name}__env.verify"
        mine = lambda who: [x for x in leases if x["agent"] == who]
        al, vl = mine(a_name), mine(v_name)
        aj = [j for j in jobs if j["lagent"] == a_name and j["started"]]
        vj = [j for j in jobs if j["lagent"] == v_name and j["started"]]
        now = meta["t1"]
        trials.append({
            "trial": name, "task": r["task_name"].split("/")[-1], "agent": r["agent_info"]["name"],
            "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
            "exception": (r.get("exception_info") or {}).get("exception_type"),
            "session": (T(ae.get("started_at")), T(ae.get("finished_at"))),
            "verify": (T(ve.get("started_at")), T(ve.get("finished_at"))),
            "jobs": [(j["started"], j["ended"] or now) for j in aj],
            "submitted": sum(1 for j in aj if any(x["autorun_job"] == j["id"] for x in al)),
            "cancelled": sum(1 for x in al if x["autorun_job"] and not x["granted"]),
            "held": [(x["granted"], x["ended"] or now) for x in al if x["granted"]],
            "waits": [x["granted"] - x["created"] for x in al if x["granted"]],
            "vjobs": [(j["started"], j["ended"] or now) for j in vj],
            "vheld": [(x["granted"], x["ended"] or now) for x in vl if x["granted"]],
        })
    if not trials:
        raise SystemExit("no trial results yet")
    t0 = min(t["session"][0] for t in trials if t["session"][0])
    t1 = max(max(x for x in (t["session"][1], t["verify"][1]) if x) for t in trials)
    span = t1 - t0
    # pool (one GPU): union over all trials' agents and verifiers
    runs = [iv for t in trials for iv in t["jobs"] + t["vjobs"]]
    helds = [iv for t in trials for iv in t["held"] + t["vheld"]]
    win = [s for s in samples if t0 <= s["t"] <= t1]
    util = [s["util"] for s in win if s["util"] is not None and s["lease_id"]]  # while one of our leases held it
    sess_iv = [t["session"] for t in trials if t["session"][0] and t["session"][1]]
    peak = max(sum(1 for s, e in sess_iv if s <= x < e) for x, _ in sess_iv)
    lines = [f"{len(trials)} trials ({', '.join(sorted({t['agent'] for t in trials}))}), 1 GPU (GPU {meta['gpu']}), "
             f"{span / 60:.1f} min from first agent start to last verification; up to {peak} agents at once",
             f"GPU: lease held {100 * total(helds) / span:.0f}%, running jobs {100 * total(runs) / span:.0f}%, "
             f"held but idle {100 * max(total(helds) - total(runs), 0) / span:.0f}%"
             + (f", SM util while leased {statistics.mean(util):.0f}% (active in {100 * sum(1 for u in util if u > 0) / len(util):.0f}% of samples)"
                if util else ""), "",
             "| task | agent | reward | session | GPU jobs (submitted / on leases) | GPU job time | lease held | "
             "queue wait mean / max |", "|---|---|---|---|---|---|---|---|"]
    for t in sorted(trials, key=lambda t: (t["agent"], t["task"])):
        s0, s1 = t["session"]
        w = t["waits"]
        lines.append(f"| {t['task']} | {t['agent']} | {t['reward']}{' (' + t['exception'] + ')' if t['exception'] else ''} | "
                     f"{(s1 - s0) / 60:.1f} min | {len(t['jobs'])} ({t['submitted']} / {len(t['jobs']) - t['submitted']})"
                     + (f", {t['cancelled']} cancelled" if t["cancelled"] else "") + " | "
                     f"{total(t['jobs']):.0f} s | {total(t['held']):.0f} s | "
                     + (f"{statistics.mean(w):.0f} / {max(w):.0f} s" if w else "-") + " |")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(d, "summary.md"), "w").write(text + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        return
    trials.sort(key=lambda t: t["session"][0] or 0)
    n = len(trials)
    fig, (ax0, ax) = plt.subplots(2, 1, figsize=(12, 1.6 + 0.42 * n), sharex=True,
                                  gridspec_kw={"height_ratios": [1, max(n / 3, 2)]})
    if win:  # ours (a lease holds the GPU) vs someone else's process on it
        xs = [(s["t"] - t0) / 60 for s in win]
        ax0.fill_between(xs, [(s["util"] or 0) if s["lease_id"] else 0 for s in win], step="post", color="#F58518",
                         alpha=0.8, label="our jobs")
        if any(not s["lease_id"] and s["util"] for s in win):
            ax0.fill_between(xs, [0 if s["lease_id"] else (s["util"] or 0) for s in win], step="post", color="#9D9D9D",
                             alpha=0.7, label="another user (outside gpucoord)")
            ax0.legend(loc="upper left", fontsize=7, frameon=False)
    ax0.set_ylabel("SM util %", fontsize=8)
    ax0.set_ylim(0, 105)
    ax0.set_title(f"{n} agents on different problems sharing GPU {meta['gpu']}", fontsize=10, loc="left")
    for i, t in enumerate(trials):
        y = n - i
        s0, s1 = t["session"]
        if s0 and s1:
            ax.broken_barh([((s0 - t0) / 60, (s1 - s0) / 60)], (y - 0.4, 0.8), color="#D9D9D9")
        v0, v1 = t["verify"]
        if v0 and v1:
            ax.broken_barh([((v0 - t0) / 60, (v1 - v0) / 60)], (y - 0.4, 0.8), color="#B279A2", alpha=0.5)
        ax.broken_barh([((s - t0) / 60, (e - s) / 60) for s, e in union(t["held"] + t["vheld"])], (y - 0.4, 0.8),
                       color="#E45756", alpha=0.35)
        ax.broken_barh([((s - t0) / 60, max((e - s) / 60, 0.05)) for s, e in t["jobs"] + t["vjobs"]], (y - 0.3, 0.6),
                       color="#F58518")
    ax.set_yticks(range(1, n + 1))
    ax.set_yticklabels([f"{t['task'][:24]} ({t['agent'].split('-')[0]}) r={t['reward']}" for t in reversed(trials)], fontsize=7)
    ax.set_xlabel("minutes")
    ax.grid(axis="x", alpha=0.3)
    fig.legend(handles=[Patch(color="#D9D9D9", label="agent working (no GPU)"),
                        Patch(color="#F58518", label="its GPU job running"),
                        Patch(color="#E45756", alpha=0.35, label="lease held"),
                        Patch(color="#B279A2", alpha=0.5, label="verification")],
               loc="upper right", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "demo-timeline.png"), dpi=130)
    print("figure: demo-timeline.png")


if __name__ == "__main__":
    main()
