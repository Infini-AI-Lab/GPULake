"""gpucoord.timeline: data extraction from a coordinator database, and the page renders."""
import json

from gpucoord.store import Store
from gpucoord.timeline import load, render

U0, U1 = "GPU-aaaa", "GPU-bbbb"


def _db(tmp_path):
    p = str(tmp_path / "coord.db")
    s = Store(p)
    s.x("INSERT INTO pool(uuid, idx, state) VALUES(?,?,?)", U0, 2, "active")
    s.x("INSERT INTO pool(uuid, idx, state) VALUES(?,?,?)", U1, 3, "active")

    def lease(agent, created, granted, ended, uuids, state="ended", purpose="p"):
        return s.x("INSERT INTO leases(user,agent,gpus,hours,purpose,state,gpu_uuids,created,granted,ended,end_reason) "
                   "VALUES(?,?,?,?,?,?,?,?,?,?,?)", "demo", agent, len(uuids) or 1, 1.0, purpose, state,
                   json.dumps(uuids), created, granted, ended, "released by agent")

    def job(lid, agent, created, started, ended, state="exited"):
        s.x("INSERT INTO jobs(lease_id,user,agent,argv,cwd,detach,state,created,started,ended,exit_code) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)", lid, "demo", agent, json.dumps(["python3", "bench.py"]), "/app", 0,
            state, created, started, ended, 0)

    a, b = "serve-qwen__AAA__env", "serve-ming__BBB__env"
    l1 = lease(a, 1000, 1000, 1100, [U0])
    job(l1, a, 1001, 1001, 1090)
    l2 = lease(b, 1050, 1100, 1200, [U0])          # waited 50 s for GPU 2
    job(l2, b, 1100, 1105, 1250)                   # recorded past the lease end: clipped to 1200
    l3 = lease(b, 1210, None, 1220, [], state="cancelled")
    job(l3, b, 1210, 1210, 1220, state="cancelled")  # lease never granted: never ran
    lease(a + ".verify", 1300, 1300, 1400, [U1], purpose="harbor verifier")
    for t, u in ((1000, 10), (1050, 90), (1100, 50)):
        s.x("INSERT INTO gpu_samples(t,uuid,util,mem_mib,lease_id,job) VALUES(?,?,?,?,?,?)", t, U0, u, 100, 1, 1)
    return p


def test_load(tmp_path):
    jobs = tmp_path / "jobs"
    (jobs / "demo-claude-code" / "serve-qwen__AAA").mkdir(parents=True)
    (jobs / "demo-codex" / "serve-ming__BBB").mkdir(parents=True)
    d = load(_db(tmp_path), harbor_jobs=str(jobs))
    assert [g["idx"] for g in d["gpus"]] == [2, 3]
    assert d["color_by"] == "agent"
    ag = {a["key"]: a for a in d["agents"]}
    assert set(ag) == {"serve-qwen__AAA", "serve-ming__BBB"}             # the verifier folds into its trial
    assert ag["serve-qwen__AAA"]["job"] == "demo-claude-code" and ag["serve-ming__BBB"]["job"] == "demo-codex"
    assert ag["serve-qwen__AAA"]["label"] == "serve-qwen (AAA)"
    ls = {l["id"]: l for l in d["leases"]}
    t0 = d["t0"]
    assert ls[2]["granted"] - ls[2]["requested"] == 50 and ls[2]["gpus"] == [2]
    assert ls[4]["verify"] and ls[4]["agent"] == "serve-qwen__AAA" and ls[4]["gpus"] == [3]
    js = {j["id"]: j for j in d["jobs"]}
    assert abs(js[2]["end"] - (1200 - t0)) < 0.01                       # clipped to its lease
    assert js[3]["start"] is None                                       # its lease was never granted
    assert d["gpus"][0]["util"] and not d["gpus"][1]["util"]
    page = render(d)
    assert page.startswith("<!doctype html>") and '"color_by":"agent"' in page and "</script>" in page


def test_many_agents_color_by_job(tmp_path):
    p = str(tmp_path / "coord.db")
    s = Store(p)
    s.x("INSERT INTO pool(uuid, idx, state) VALUES(?,?,?)", U0, 0, "active")
    jobs = tmp_path / "jobs"
    for i in range(10):
        trial = f"t{i}__X{i}"
        (jobs / ("demo-claude-code" if i % 2 else "demo-codex") / trial).mkdir(parents=True)
        s.x("INSERT INTO leases(user,agent,gpus,hours,state,gpu_uuids,created,granted,ended) VALUES(?,?,?,?,?,?,?,?,?)",
            "demo", trial + "__env", 1, 1.0, "ended", json.dumps([U0]), 100 * i, 100 * i, 100 * i + 50)
    d = load(p, harbor_jobs=str(jobs))
    assert d["color_by"] == "job" and d["color_groups"] == ["demo-claude-code", "demo-codex"]
    assert {a["slot"] for a in d["agents"]} == {0, 1}
    assert load(p)["color_by"] == "repeat"                              # no labels: slots repeat
