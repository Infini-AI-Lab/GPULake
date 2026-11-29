"""gpulake.monitor: the live state (open leases, recent samples, budget, Harbor results) and the HTTP server."""
import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

from gpulake import monitor
from gpulake.store import Store

U0 = "GPU-aaaa"


def _live(tmp_path):
    """A run in progress: agent A holds GPU 2 and runs a job, B waits, a third trial is graded already."""
    now = time.time()
    p = str(tmp_path / "coord.db")
    s = Store(p)
    s.x("INSERT INTO pool(uuid, idx, state) VALUES(?,?,?)", U0, 2, "active")

    def lease(agent, created, granted, ended, state):
        return s.x("INSERT INTO leases(user,agent,gpus,hours,purpose,state,gpu_uuids,created,granted,ended) "
                   "VALUES(?,?,?,?,?,?,?,?,?,?)", "demo", agent, 1, 0.5, "bench", state,
                   json.dumps([U0] if granted else []), created, granted, ended)
    la = lease("task-a__AAA__env", now - 300, now - 280, None, "granted")
    s.x("INSERT INTO jobs(lease_id,user,agent,argv,cwd,detach,state,created,started) VALUES(?,?,?,?,?,?,?,?,?)",
        la, "demo", "task-a__AAA__env", json.dumps(["python3", "bench.py"]), "/app", 0, "running", now - 270, now - 270)
    lease("task-b__BBB__env", now - 60, None, None, "queued")
    lease("task-c__CCC__env", now - 900, now - 900, now - 600, "released")
    for k in range(30):   # one old sample (outside the 10-minute window) and recent ones
        s.x("INSERT INTO gpu_samples(t,uuid,util,mem_mib,lease_id,job) VALUES(?,?,?,?,?,?)",
            now - 2000 if k == 0 else now - 30 + k, U0, 80, 4096, la, 1)
    (tmp_path / "coord.yaml").write_text(json.dumps({"policy": {"defaults": {"budgets": [{"gpu_hours": 0.5, "window": "8h"}]}}}))
    for trial, res in (("task-a__AAA", None), ("task-c__CCC", {"finished_at": "x", "agent_execution": {"finished_at": "x"},
                                                              "verifier_result": {"rewards": {"reward": 2.5}}})):
        d = tmp_path / "jobs" / "demo-codex" / trial
        d.mkdir(parents=True)
        if res:
            (d / "result.json").write_text(json.dumps(res))
    return p


def test_state(tmp_path):
    db = _live(tmp_path)
    src = monitor.Source(db, str(tmp_path / "jobs"), str(tmp_path / "coord.yaml"))
    d = src.state()
    states = {l["agent"]: l["state"] for l in d["leases"]}
    assert states == {"task-a__AAA": "granted", "task-b__BBB": "queued", "task-c__CCC": "released"}
    assert [j["end"] for j in d["jobs"]] == [None]
    g = d["gpus"][0]
    assert len(g["recent"]) == 29 and g["latest"]["util"] == 80 and g["latest"]["mem"] == 4096
    assert d["budget"] == {"gpu_hours": 0.5, "window": "8h"}
    assert d["trials"]["task-c__CCC"] == {"job": "demo-codex", "agent_done": True, "done": True, "reward": 2.5,
                                          "exception": None}
    assert d["trials"]["task-a__AAA"]["reward"] is None and not d["trials"]["task-a__AAA"]["agent_done"]
    assert {a["job"] for a in d["agents"]} == {"demo-codex", None}


def test_waiting_for_database(tmp_path):
    d = monitor.Source(str(tmp_path / "nothing.db")).state()
    assert d["waiting_for"].endswith("nothing.db")


def test_server(tmp_path):
    db = _live(tmp_path)
    monitor.Handler.source = monitor.Source(db, str(tmp_path / "jobs"), str(tmp_path / "coord.yaml"))
    monitor.Handler.page = monitor._PAGE.replace("__TITLE__", "t").encode()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), monitor.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "__INIT__" not in page and '"task-b__BBB"' in page   # the state is inlined
        st = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert len(st["leases"]) == 3
    finally:
        httpd.shutdown()


def test_every_trial_listed_with_fixed_colors(tmp_path):
    """Trials that have not asked for a GPU yet are listed; an agent's color does not change when others appear."""
    db = _live(tmp_path)
    (tmp_path / "jobs" / "demo-claude-code" / "task-z__ZZZ").mkdir(parents=True)   # launched, no lease yet
    src = monitor.Source(db, str(tmp_path / "jobs"), str(tmp_path / "coord.yaml"))
    d1 = src._state()
    keys = [a["key"] for a in d1["agents"]]
    assert "task-z__ZZZ" in keys and len(keys) == 4
    slots1 = {a["key"]: a["slot"] for a in d1["agents"]}
    st = Store(db)   # task-z asks for the GPU now
    st.x("INSERT INTO leases(user,agent,gpus,hours,purpose,state,gpu_uuids,created) VALUES(?,?,?,?,?,?,?,?)",
         "demo", "task-z__ZZZ__env", 1, 0.5, "x", "queued", "[]", time.time())
    slots2 = {a["key"]: a["slot"] for a in src._state()["agents"]}
    assert slots1 == slots2


def test_per_agent_budgets_follow_the_policy(tmp_path):
    """harbor_demo's per-task budgets ("*/<task>__*" patterns) reach each agent, also one with no lease yet."""
    db = _live(tmp_path)
    (tmp_path / "coord.yaml").write_text(json.dumps({"policy": {
        "defaults": {"budgets": [{"gpu_hours": 100, "window": "8h"}]},
        "agents": {"*/task-a__*": {"budgets": [{"gpu_hours": 1.0, "window": "8h"}]},
                   "*/task-d__*": {"budgets": [{"gpu_hours": 2.0, "window": "8h"}]},
                   "*/*.verify": {"budgets": [{"gpu_hours": 100, "window": "8h"}]}}}}))
    d = tmp_path / "jobs" / "demo-codex" / "task-d__DDD"   # a trial that has not asked for a GPU yet
    d.mkdir(parents=True)
    st = monitor.Source(db, str(tmp_path / "jobs"), str(tmp_path / "coord.yaml")).state()
    got = {a["key"]: a.get("budget_h") for a in st["agents"]}
    assert got == {"task-a__AAA": 1.0, "task-b__BBB": 100.0, "task-c__CCC": 100.0, "task-d__DDD": 2.0}
    assert st["budget"] == {"gpu_hours": 100, "window": "8h"}
