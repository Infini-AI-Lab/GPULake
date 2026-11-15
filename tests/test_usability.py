"""What agents see and how little they must guess (found by mining real agent transcripts): why a request waits,
idle leases given up sooner while others wait, `last` and helpful errors for job ids, durations like 5m,
and a submit refused at once when the program it names does not exist."""
import importlib.machinery
import importlib.util
import os

import pytest

from gpucoord.coordinator import ApiError
from gpucoord.runner import Sandbox
from test_core import P, make

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_client():
    loader = importlib.machinery.SourceFileLoader("gpurun_client", os.path.join(ROOT, "client", "gpurun"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    m = importlib.util.module_from_spec(spec)
    loader.exec_module(m)
    return m


def test_durations_accept_units_and_plain_hours():
    h = load_client().hours_arg
    assert h("5m") == pytest.approx(5 / 60) and h("90s") == pytest.approx(90 / 3600)
    assert h("1.5h") == 1.5 and h("0.1") == 0.1 and h("2d") == 48
    with pytest.raises(Exception):
        h("five minutes")


async def test_queued_request_says_what_its_gpus_are_doing():
    c, clock, inv, _ = make(pool=(0, 1))
    c.request(P("a"), 1, 1, "")                       # another agent holds GPU 0
    inv.set_busy("GPU-fake-1")                        # someone outside the coordinator uses GPU 1
    await c.tick()
    v = c.request(P("b"), 1, 1, "")
    assert v["state"] == "queued"
    why = " | ".join(v["waiting_for"])
    assert "GPU 0: in use by another agent's lease until" in why
    assert "GPU 1: busy with work outside this coordinator" in why
    inv.set_busy("GPU-fake-1", False)
    clock.advance(10)
    await c.tick()
    v = c.lease_view(c.store.lease(int(v["lease_id"][1:])))
    assert any("GPU 1: just freed by work outside this coordinator; usable from" in w for w in v["waiting_for"])


async def test_idle_lease_reclaimed_sooner_only_while_others_wait():
    c, clock, *_ = make(pool=(0,))
    l1 = c.request(P("a"), 1, 2, "")
    for _ in range(4):                                # 8 idle minutes, nobody waiting: kept (limit 15 min)
        clock.advance(120)
        await c.tick()
    assert c.store.lease(int(l1["lease_id"][1:]))["state"] == "granted"
    q = c.request(P("b"), 1, 1, "")                   # now someone waits for that GPU
    v = c.lease_view(c.store.lease(int(l1["lease_id"][1:])))
    assert v["others_waiting"] and any("reclaimed after 5 min" in w for w in v["warnings"])
    clock.advance(1)
    await c.tick()
    l = c.store.lease(int(l1["lease_id"][1:]))
    assert l["state"] == "reclaimed" and "while others were waiting" in l["end_reason"]
    assert c.store.lease(int(q["lease_id"][1:]))["state"] == "granted"


async def test_own_queued_request_does_not_shorten_own_idle_limit():
    c, clock, *_ = make(pool=(0,))
    l1 = c.request(P("a"), 1, 1, "")
    assert c.request(P("a"), 1, 0.5, "")["state"] == "queued"   # the agent's own next request waits behind it
    clock.advance(6 * 60)
    await c.tick()
    assert c.store.lease(int(l1["lease_id"][1:]))["state"] == "granted"


async def test_job_ids_last_and_a_helpful_not_found():
    c, clock, inv, runner = make(pool=(0, 1))
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/app", "", [], ["/app"])
    p = P("a", container="sb1")
    j1 = await c.submit(p, 1, 0.1, ["true"])
    other = P("z", container="sb1")
    await c.submit(other, 1, 0.1, ["true"])
    assert c.own_job(p, "last")["id"] == int(j1["job_id"][1:])
    with pytest.raises(ApiError) as e:
        c.own_job(p, "J999")
    assert f"Yours, newest first: {j1['job_id']}" in str(e.value) and "`last`" in str(e.value)


async def test_submit_refused_at_once_when_its_program_is_missing():
    c, clock, inv, runner = make(pool=(0,))
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/app", "", [], ["/app"])
    seen = []

    async def exists_in(sb, cwd, paths):
        seen.append((cwd, paths))
        return [x for x in paths if "missing" in x]
    runner.exists_in = exists_in
    p = P("a", container="sb1")
    v = await c.submit(p, 1, 0.1, ["./runs/missing/run", "--n", "4"], cwd="/app")
    assert v["state"] == "denied" and "./runs/missing/run not found in your sandbox" in v["reason"]
    v = await c.submit(p, 1, 0.1, ["python3", "-u", "missing.py"])
    assert v["state"] == "denied"
    v = await c.submit(p, 1, 0.1, ["python3", "-c", "print(1)"])   # inline code: nothing to check
    assert v["state"] != "denied"
    assert seen == [("/app", ["./runs/missing/run"]), ("/app", ["missing.py"])]
