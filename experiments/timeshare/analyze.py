"""Summarize a timeshare experiment directory (from run.py): a metrics table and timeline figures.

    python3 experiments/timeshare/analyze.py DIR      # needs matplotlib for the figures

DIR holds run directories (<policy>-n<N>/); they may be symlinks into other sweeps' directories, e.g. to
combine reruns, and each run is read from the coord.db next to its real directory.

Per run (policy, N agents on 1 GPU):
  makespan        until the last agent finished
  session         mean time an agent took for its fixed amount of work
  blocked         mean time an agent spent neither thinking nor editing (waiting for the GPU, or for its job)
  gpu busy        share of the makespan a job ran on the GPU
  held / idle     share of the makespan a lease held the GPU / held it while no job ran
  steps/min       GPU steps completed per minute
  overhead        mean (job run time - requested GPU work) per step: container start, CUDA init
"""
import glob
import json
import os
import sqlite3
import statistics
import sys

COL = {"cpu": "#4C78A8", "job": "#F58518", "held": "#E45756", "wait": "#D9D9D9"}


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


def load(run_dir, db):
    r = json.load(open(os.path.join(run_dir, "result.json")))
    user, t0, t1 = f"{r['policy']}-n{r['n']}", r["t0"], r["t1"]
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    leases = [dict(x) for x in con.execute("SELECT * FROM leases WHERE user=?", (user,))]
    jobs = [dict(x) for x in con.execute(
        "SELECT j.*, l.agent AS lagent FROM jobs j JOIN leases l ON l.id=j.lease_id WHERE l.user=?", (user,))]
    agents = []
    for ag in r["agents"]:
        name = ag["agent"]
        evs = ag["events"]
        start = next(e["t"] for e in evs if e["ev"] == "start")
        end = next((e["t"] for e in evs if e["ev"] == "end"), t1)
        cpu = [(e["t0"], e["t1"]) for e in evs if e["ev"] == "cpu"]
        run = [(j["started"], j["ended"] or t1) for j in jobs if j["lagent"] == name and j["started"]]
        held = [(l["granted"], l["ended"] or t1) for l in leases if l["agent"] == name and l["granted"]]
        work = sum(i["gpu"] for i in ag["workload"]["iterations"])
        agents.append({"agent": name, "start": start, "end": end, "cpu": cpu, "run": run, "held": held,
                       "ok": any(e["ev"] == "end" and e.get("ok") for e in evs), "gpu_work": work,
                       "steps": len(ag["workload"]["iterations"])})
    return r, agents


def metrics(r, agents):
    t0 = min(a["start"] for a in agents)
    t1 = max(a["end"] for a in agents)
    span = t1 - t0
    runs = [iv for a in agents for iv in a["run"]]
    helds = [iv for a in agents for iv in a["held"]]
    busy, held = total(runs), total(helds)
    sess = [a["end"] - a["start"] for a in agents]
    blocked = [(a["end"] - a["start"]) - total(a["cpu"]) for a in agents]
    steps = sum(a["steps"] for a in agents)
    overhead = (sum(e - s for s, e in runs) - sum(a["gpu_work"] for a in agents)) / max(len(runs), 1)
    rep = r["report"]["pool"]
    return {"policy": r["policy"], "n": r["n"], "ok": all(a["ok"] for a in agents), "makespan_s": span,
            "session_mean_s": statistics.mean(sess), "blocked_mean_s": statistics.mean(blocked),
            "gpu_busy_pct": 100 * busy / span, "held_pct": 100 * held / span,
            "idle_held_pct": 100 * max(held - busy, 0) / span, "steps_per_min": 60 * steps / span,
            "overhead_s": overhead, "jobs": len(runs),
            "sm_util_mean": rep.get("sm_util_mean") if r["params"]["gpu_mode"] == "kernel" else None,
            "queue_wait_mean_s": rep["queue_wait_s"].get("mean"), "queue_wait_max_s": rep["queue_wait_s"].get("max")}


def table(rows):
    h = ("| policy | agents | makespan | mean session | mean blocked | GPU busy | lease held | held idle | "
         "steps/min | overhead/step | SM util |\n|---|---|---|---|---|---|---|---|---|---|---|")
    out = [h]
    for m in rows:
        out.append(f"| {m['policy']} | {m['n']} | {m['makespan_s']:.0f} s | {m['session_mean_s']:.0f} s | "
                   f"{m['blocked_mean_s']:.0f} s | {m['gpu_busy_pct']:.0f}% | {m['held_pct']:.0f}% | "
                   f"{m['idle_held_pct']:.0f}% | {m['steps_per_min']:.1f} | {m['overhead_s']:.1f} s | "
                   + (f"{m['sm_util_mean']:.0f}%" if m["sm_util_mean"] is not None else "n/a") + " |"
                   + ("" if m["ok"] else " (FAILED)"))
    return "\n".join(out)


def timeline(ax, r, agents, xmax=None):
    t0 = min(a["start"] for a in agents)
    for i, a in enumerate(agents):
        y = len(agents) - i
        ax.broken_barh([(a["start"] - t0, a["end"] - a["start"])], (y - 0.4, 0.8), color=COL["wait"])
        ax.broken_barh([(s - t0, e - s) for s, e in union(a["held"])], (y - 0.4, 0.8), color=COL["held"], alpha=0.35)
        ax.broken_barh([(s - t0, e - s) for s, e in a["run"]], (y - 0.4, 0.8), color=COL["job"])
        ax.broken_barh([(s - t0, e - s) for s, e in a["cpu"]], (y - 0.15, 0.3), color=COL["cpu"], zorder=3)
    ax.set_yticks(range(1, len(agents) + 1))
    ax.set_yticklabels([a["agent"] for a in reversed(agents)], fontsize=7)
    ax.set_title(f"{r['policy']}: {r['n']} agents, 1 GPU", fontsize=10, loc="left")
    if xmax:
        ax.set_xlim(0, xmax)
    ax.grid(axis="x", alpha=0.3)


def main():
    d = sys.argv[1]
    runs = []
    for rd in sorted(glob.glob(os.path.join(d, "*-n*"))):
        if os.path.exists(os.path.join(rd, "result.json")):
            # a run dir may be a symlink into another sweep: use that sweep's coordinator database
            db = os.path.join(os.path.dirname(os.path.realpath(rd)), "coord.db")
            r, agents = load(rd, db)
            runs.append((r, agents, metrics(r, agents)))
    order = {"hold": 0, "batch": 1, "submit": 2}
    runs.sort(key=lambda x: (x[0]["n"], order.get(x[0]["policy"], 9)))
    rows = [m for _, _, m in runs]
    md = table(rows)
    print(md)
    json.dump(rows, open(os.path.join(d, "metrics.json"), "w"), indent=1)
    open(os.path.join(d, "metrics.md"), "w").write(md + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print("(no matplotlib: skipping figures)")
        return
    for n in sorted({r["n"] for r, _, _ in runs}):
        sel = [(r, a) for r, a, _ in runs if r["n"] == n]
        xmax = max(max(x["end"] for x in a) - min(x["start"] for x in a) for _, a in sel) * 1.02
        fig, axes = plt.subplots(len(sel), 1, figsize=(11, 0.9 + 0.32 * n * len(sel) + 0.5 * len(sel)), sharex=True)
        axes = axes if len(sel) > 1 else [axes]
        for ax, (r, a) in zip(axes, sel):
            timeline(ax, r, a, xmax)
        axes[-1].set_xlabel("seconds")
        fig.legend(handles=[Patch(color=COL["cpu"], label="agent thinking / editing (CPU)"),
                            Patch(color=COL["job"], label="its job running on the GPU"),
                            Patch(color=COL["held"], alpha=0.35, label="lease held"),
                            Patch(color=COL["wait"], label="agent blocked")],
                   loc="upper center", ncol=4, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(d, f"timeline-n{n}.png"), dpi=130)
        plt.close(fig)
    pols = [p for p in ("hold", "batch", "submit") if any(m["policy"] == p for m in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for p in pols:
        ms = sorted([m for m in rows if m["policy"] == p], key=lambda m: m["n"])
        ns = [m["n"] for m in ms]
        axes[0].plot(ns, [m["makespan_s"] / 60 for m in ms], "o-", label=p)
        axes[1].plot(ns, [m["gpu_busy_pct"] for m in ms], "o-", label=p)
        axes[2].plot(ns, [m["blocked_mean_s"] / 60 for m in ms], "o-", label=p)
    for ax, t in zip(axes, ("makespan (min)", "GPU busy with jobs (%)", "mean time an agent is blocked (min)")):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("agents sharing 1 GPU")
        ax.grid(alpha=0.3)
    axes[1].set_ylim(0, 105)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(d, "summary.png"), dpi=130)
    print("figures:", ", ".join(sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.png")))))


if __name__ == "__main__":
    main()
