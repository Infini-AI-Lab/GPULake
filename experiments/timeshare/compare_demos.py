"""Compare two harbor_demo.py runs (e.g. --playbook share vs hold) over the agent phase: sessions, waits for
the GPU, GPU time held vs used by agents' jobs (verification excluded).

    python3 experiments/timeshare/compare_demos.py DIR_A DIR_B [--exclude TASK,...]
"""
import argparse
import glob
import json
import os
import sqlite3
import statistics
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
    return sum(e - s for s, e in out)


def run(d, exclude):
    meta = json.load(open(os.path.join(d, "meta.json")))
    con = sqlite3.connect(os.path.join(d, "coord.db"))
    con.row_factory = sqlite3.Row
    leases = [dict(r) for r in con.execute("SELECT * FROM leases WHERE agent NOT LIKE '%.verify'")]
    jobs = [dict(r) for r in con.execute("SELECT j.*, l.agent la FROM jobs j JOIN leases l ON l.id=j.lease_id "
                                         "WHERE l.agent NOT LIKE '%.verify' AND j.started IS NOT NULL")]
    rows = []
    for rp in glob.glob(os.path.join(d, "jobs", "*", "*", "result.json")):
        r = json.load(open(rp))
        task = r["task_name"].split("/")[-1]
        if task in exclude:
            continue
        ae = r.get("agent_execution") or {}
        s0, s1 = T(ae.get("started_at")), T(ae.get("finished_at"))
        ag = r["trial_name"] + "__env"
        ls = [l for l in leases if l["agent"] == ag]
        js = [j for j in jobs if j["la"] == ag]
        first_req = min((l["created"] for l in ls), default=None)
        first_gpu = min((l["granted"] for l in ls if l["granted"]), default=None)
        rows.append({"task": task, "agent": r["agent_info"]["name"],
                     "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
                     "s0": s0, "s1": s1, "first_wait": (first_gpu - first_req) if first_req and first_gpu else None,
                     "held": [(l["granted"], l["ended"] or s1) for l in ls if l["granted"]],
                     "run": [(j["started"], j["ended"] or s1) for j in js]})
    t0, t1 = min(x["s0"] for x in rows), max(x["s1"] for x in rows)
    held = union([iv for x in rows for iv in x["held"]])
    used = union([iv for x in rows for iv in x["run"]])
    sess = [(x["s1"] - x["s0"]) / 60 for x in rows]
    waits = [x["first_wait"] for x in rows if x["first_wait"] is not None]
    return {"dir": os.path.basename(d.rstrip("/")), "playbook": meta.get("playbook", "share"), "agents": len(rows),
            "solved": sum(1 for x in rows if x["reward"] == 1.0), "all_done_min": (t1 - t0) / 60,
            "session_mean_min": statistics.mean(sess), "session_max_min": max(sess),
            "first_gpu_wait_mean_s": statistics.mean(waits) if waits else None,
            "first_gpu_wait_max_s": max(waits) if waits else None,
            "gpu_held_pct": 100 * held / (t1 - t0), "gpu_job_pct": 100 * used / (t1 - t0),
            "held_idle_pct_of_held": 100 * (held - used) / held if held else None,
            "agent_gpu_job_s": sum(sum(e - s for s, e in x["run"]) for x in rows),
            "agent_lease_held_s": sum(sum(e - s for s, e in x["held"]) for x in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--exclude", default="")
    a = ap.parse_args()
    ex = {t for t in a.exclude.split(",") if t}
    rs = [run(d, ex) for d in a.dirs]
    keys = [("agents", "agents compared", "{}"), ("solved", "solved (reward 1.0)", "{}"),
            ("all_done_min", "all agent sessions done after", "{:.1f} min"),
            ("session_mean_min", "mean agent session", "{:.1f} min"), ("session_max_min", "longest session", "{:.1f} min"),
            ("first_gpu_wait_mean_s", "mean wait for first GPU", "{:.0f} s"),
            ("first_gpu_wait_max_s", "max wait for first GPU", "{:.0f} s"),
            ("agent_lease_held_s", "GPU time held by agents' leases", "{:.0f} s"),
            ("agent_gpu_job_s", "GPU time agents' jobs ran", "{:.0f} s"),
            ("held_idle_pct_of_held", "held but idle (share of held)", "{:.0f}%")]
    print("| | " + " | ".join(f"{r['playbook']}" for r in rs) + " |")
    print("|---|" + "---|" * len(rs))
    for k, label, fmt in keys:
        print(f"| {label} | " + " | ".join(fmt.format(r[k]) if r[k] is not None else "-" for r in rs) + " |")


if __name__ == "__main__":
    main()
