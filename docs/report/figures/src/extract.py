"""Extract the lease and job timelines the report's figures use from GPULake run directories.

    python3 extract.py NAME RUN_DIR [NAME RUN_DIR ...]      # writes ../data/NAME.json

A run directory is harbor_demo's output: coord.db (the coordinator's SQLite ledger) and jobs/ (Harbor's trials,
for each agent's harness and reward). Times are seconds from the run's first lease request.
"""
import glob
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def harness_of(run):
    """trial name -> harness, from the Harbor job directory each trial ran in."""
    out = {}
    for job in glob.glob(os.path.join(run, "jobs", "*")):
        h = "Claude Code" if "claude" in os.path.basename(job) else "Codex" if "codex" in os.path.basename(job) else None
        for trial in glob.glob(os.path.join(job, "*__*")):
            out[os.path.basename(trial)] = h
    return out


def reward_of(run):
    out = {}
    for f in glob.glob(os.path.join(run, "jobs", "*", "*__*", "verifier", "reward.json")):
        try:
            out[f.split(os.sep)[-3]] = json.load(open(f)).get("reward")
        except (OSError, ValueError):
            pass
    return out


def extract(run):
    db = sqlite3.connect(f"file:{os.path.join(run, 'coord.db')}?mode=ro", uri=True)
    idx = dict(db.execute("SELECT uuid, idx FROM pool").fetchall())
    rows = db.execute("SELECT id, agent, created, granted, ended, expires, gpu_uuids FROM leases ORDER BY id").fetchall()
    t0 = min(r[2] for r in rows)
    rel = lambda t: None if t is None else round(t - t0, 2)   # noqa: E731
    harness, reward = harness_of(run), reward_of(run)
    leases, agents = [], {}
    for lid, agent, created, granted, ended, expires, uuids in rows:
        verify = agent.endswith(".verify")
        key = agent[: -len(".verify")] if verify else agent
        key = key[: -len("__env")] if key.endswith("__env") else key
        agents.setdefault(key, {"key": key, "task": key.split("__")[0], "harness": harness.get(key),
                                "reward": reward.get(key)})
        leases.append({"id": lid, "agent": key, "verify": verify, "created": rel(created), "granted": rel(granted),
                       "ended": rel(ended if ended is not None else expires),
                       "gpus": sorted(idx.get(u, -1) for u in json.loads(uuids or "[]"))})
    jobs = [{"lease": lid, "started": rel(s), "ended": rel(e)}
            for lid, s, e in db.execute("SELECT lease_id, started, ended FROM jobs WHERE started IS NOT NULL")]
    return {"t0": t0, "gpus": sorted(idx.values()), "agents": list(agents.values()), "leases": leases, "jobs": jobs}


if __name__ == "__main__":
    args = sys.argv[1:]
    assert args and len(args) % 2 == 0, __doc__
    os.makedirs(os.path.join(HERE, "..", "data"), exist_ok=True)
    for name, run in zip(args[::2], args[1::2]):
        d = extract(run)
        path = os.path.join(HERE, "..", "data", f"{name}.json")
        json.dump(d, open(path, "w"), separators=(",", ":"))
        print(f"{name}: {len(d['agents'])} agents, {len(d['leases'])} leases, {len(d['jobs'])} jobs -> {path}")
