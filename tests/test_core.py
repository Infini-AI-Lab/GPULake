"""Scheduler / policy / enforcement tests with a fake clock, GPUs and runner."""
import asyncio
import json

import pytest

from gpulake import mcp
from gpulake.config import deep_merge, load_config
from gpulake.coordinator import ApiError, Coordinator, Principal
from gpulake.inventory import FakeInventory
from gpulake.runner import FakeRunner, Sandbox
from gpulake.store import Store

H = 3600.0


class Clock:
    def __init__(self):
        self.t = 1_700_000_000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def make(over=None, pool=(0, 1), n=4):
    cfg = load_config(None)
    cfg = deep_merge(cfg, {"pool": {"initial": list(pool), "settle": "60s"}})
    cfg = deep_merge(cfg, over or {})
    clock = Clock()
    inv = FakeInventory(n)
    runner = FakeRunner()
    c = Coordinator(cfg, Store(":memory:"), inv, runner, clock)
    runner.on_exit = c.on_job_exit
    return c, clock, inv, runner


def P(agent="a1", user="alice", container=None):
    return Principal(user, agent, "h", container)


async def test_grant_queue_release():
    c, clock, *_ = make()
    v1 = c.request(P("a1"), 2, 0.5, "bench")
    assert v1["state"] == "granted" and len(v1["gpu_uuids"]) == 2
    v2 = c.request(P("a2"), 1, 0.5, "x")
    assert v2["state"] == "queued" and v2["queue_position"] == 1
    assert v2["eta"] is not None  # reservation at L1's expiry
    clock.advance(600)
    r = c.release(P("a1"), v1["lease_id"])
    assert r["state"] == "released" and r["charged_gpu_hours"] == pytest.approx(2 * 600 / H, abs=1e-3)
    v2 = await c.wait(P("a2"), v2["lease_id"], 0)
    assert v2["state"] == "granted"


async def test_request_larger_than_pool_or_limit():
    c, *_ = make()
    assert "only 2 GPU" in c.request(P(), 3, 1, "")["reason"]
    c2, *_ = make({"policy": {"defaults": {"max_gpus_per_lease": 1}}})
    assert "max 1 GPUs per lease" in c2.request(P(), 2, 1, "")["reason"]


async def test_hours_clamped_with_note():
    c, *_ = make()
    v = c.request(P(), 1, 5, "")
    assert v["state"] == "granted" and v["hours"] == 2 and "clamped" in v["notes"][0]


async def test_rolling_budget_and_retry_at():
    c, clock, *_ = make()  # default: 2 GPU-h per 8h per agent
    t0 = clock.t
    l1 = c.request(P(), 2, 0.5, "")["lease_id"]
    clock.advance(0.5 * H)
    c.release(P(), l1)                       # used 1.0
    l2 = c.request(P(), 2, 0.5, "")          # 1.0 used + 1.0 need = 2.0 -> ok
    assert l2["state"] == "granted"
    clock.advance(0.5 * H)
    c.release(P(), l2["lease_id"])           # used 2.0
    d = c.request(P(), 1, 0.5, "")
    assert d["state"] == "denied" and "budget" in d["reason"]
    # 0.5 GPU-h must age out: L1 held 2 GPUs from t0, so at t0 + 8h + 0.25h
    import datetime as dt
    retry = dt.datetime.fromisoformat(d["retry_at"]).timestamp()
    assert t0 + 8.25 * H <= retry <= t0 + 8.25 * H + 120
    clock.t = retry
    assert c.request(P(), 1, 0.5, "")["state"] == "granted"


async def test_reservation_counts_against_budget_and_refund():
    c, clock, *_ = make()
    v = c.request(P(), 2, 1, "")             # reserves the whole 2 GPU-h budget
    assert v["state"] == "granted"
    c.release(P(), v["lease_id"])            # released immediately -> ~0 charged
    assert c.request(P(), 2, 0.9, "")["state"] == "granted"


async def test_user_budget_spans_agents():
    c, *_ = make({"policy": {"users": {"default": {"budgets": [{"gpu_hours": 1, "window": "8h"}]}}}})
    assert c.request(P("a1"), 1, 1, "")["state"] == "granted"
    d = c.request(P("a2"), 1, 0.5, "")
    assert d["state"] == "denied" and d["reason"].startswith("user budget")


async def test_user_budget_exempt_agents():
    """A shared pool for a user's coding agents that its graders (*.verify) neither draw on nor are refused by."""
    c, clock, *_ = make({"policy": {"users": {"alice": {"budgets": [{"gpu_hours": 1, "window": "48h"}],
                                                        "exempt_agents": ["*.verify"]}}}})
    l1 = c.request(P("t1"), 1, 0.5, "")
    assert l1["state"] == "granted"
    v = c.request(P("t1.verify"), 1, 2, "")          # bigger than the whole pool: not checked against it
    assert v["state"] == "granted"
    clock.advance(0.5 * H)
    c.release(P("t1"), l1["lease_id"])
    c.release(P("t1.verify"), v["lease_id"])         # 1 GPU-h of grading: not charged to the pool
    user = [b for b in c.budgets(P("t2")) if b["scope"] == "user"]
    assert user[0]["used_gpu_hours"] == pytest.approx(0.5, abs=1e-3) and "shared" in user[0]["note"]
    assert not [b for b in c.budgets(P("t2.verify")) if b["scope"] == "user"]
    assert c.request(P("t2"), 1, 0.5, "")["state"] == "granted"      # 0.5 + 0.5 = the whole pool
    d = c.request(P("t3"), 1, 0.1, "")
    assert d["state"] == "denied" and d["reason"].startswith("user budget")
    assert c.request(P("t3.verify"), 1, 0.5, "")["state"] in ("granted", "queued")


async def test_max_pending_and_concurrency():
    c, *_ = make({"pool": {"initial": [0]}})
    assert c.request(P("a1"), 1, 1, "")["state"] == "granted"
    assert c.request(P("a2"), 1, 1, "")["state"] == "queued"
    d = c.request(P("a2"), 1, 1, "")
    assert d["state"] == "denied"  # one pending max (and concurrency 2 would also allow)
    assert "queued request" in d["reason"]


async def test_easy_backfill():
    c, clock, *_ = make()
    a = c.request(P("a"), 1, 1, "")            # holds GPU0 for 1h
    assert a["state"] == "granted"
    b = c.request(P("b"), 2, 1, "")            # head: needs both -> reserved at a's expiry
    assert b["state"] == "queued"
    short = c.request(P("c"), 1, 0.5, "")      # ends before the reservation -> backfilled
    assert short["state"] == "granted"
    c.release(P("c"), short["lease_id"])
    long_ = c.request(P("d"), 1, 2, "")        # would delay the head -> must wait
    assert long_["state"] == "queued"
    clock.advance(H)
    c.release(P("a"), a["lease_id"])
    assert (await c.wait(P("b"), b["lease_id"], 0))["state"] == "granted"
    assert (await c.wait(P("d"), long_["lease_id"], 0))["state"] == "queued"


async def test_expiry_stops_jobs():
    c, clock, inv, runner = make()
    sb = Sandbox("id1", "sb1", "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    runner.sandboxes["sb1"] = sb
    p = P(container="sb1")
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    j = await c.submit_job(p, lid, ["python", "x.py"], detach=True)
    assert j["state"] == "running"
    clock.advance(0.5 * H - 5 * 60)
    assert any("expires in" in w for w in c.lease_view(c.store.lease(int(lid[1:])))["warnings"])
    clock.advance(5 * 60 + 60)                 # past expiry, within grace
    await c.tick()
    assert c.store.lease(int(lid[1:]))["state"] == "granted"
    clock.advance(120)
    await c.tick()
    await asyncio.sleep(0)
    assert c.store.lease(int(lid[1:]))["state"] == "expired"
    assert runner.stopped == [j_name(j)]
    assert c.store.job(int(j["job_id"][1:]))["state"] == "exited"


def j_name(j):
    return "gpulake-j" + j["job_id"][1:]


async def test_idle_reclaim_unless_gpu_busy():
    c, clock, inv, _ = make()
    l1 = c.request(P("a"), 1, 2, "")
    l2 = c.request(P("b"), 1, 2, "")
    inv.set_busy(l2["gpu_uuids"][0])           # b uses its GPU directly (cooperative mode)
    for _ in range(9):
        clock.advance(120)
        await c.tick()
    assert c.store.lease(int(l1["lease_id"][1:]))["state"] == "reclaimed"
    assert c.store.lease(int(l2["lease_id"][1:]))["state"] == "granted"


async def test_foreign_use_blocks_allocation_until_settled():
    c, clock, inv, _ = make()
    inv.set_busy("GPU-fake-0")                 # someone outside the coordinator
    await c.tick()
    v = c.request(P(), 2, 1, "")
    assert v["state"] == "queued"
    inv.set_busy("GPU-fake-0", False)
    clock.advance(30)
    await c.tick()
    assert c.store.lease(int(v["lease_id"][1:]))["state"] == "queued"   # settling
    clock.advance(31)
    await c.tick()
    assert c.store.lease(int(v["lease_id"][1:]))["state"] == "granted"


async def test_own_leftover_is_not_foreign():
    c, clock, inv, _ = make()
    v = c.request(P("a"), 1, 1, "")
    u = v["gpu_uuids"][0]
    inv.set_busy(u)
    c.release(P("a"), v["lease_id"])
    await c.tick()                             # still busy right after release (our job exiting)
    inv.set_busy(u, False)
    clock.advance(5)
    await c.tick()
    assert c.request(P("b"), 2, 1, "")["state"] == "granted"


async def test_pool_drain_and_shrink():
    c, clock, *_ = make()
    v = c.request(P("a"), 1, 1, "")
    held = v["gpu_uuids"][0]
    r = c.pool_remove(held)
    assert r == {"draining": held, "held_by": v["lease_id"]}
    assert c.capacity() == 1
    assert "only 1 GPU" in c.request(P("b"), 2, 1, "")["reason"]
    c.release(P("a"), v["lease_id"])
    await c.tick()
    assert [r["uuid"] for r in c.pool()] != [] and held not in [r["uuid"] for r in c.pool()]
    c.pool_add(held)
    assert c.capacity() == 2


async def test_pool_shrink_cancels_impossible_queued():
    c, *_ = make()
    c.request(P("a"), 1, 1, "")
    q = c.request(P("b"), 2, 1, "")
    assert q["state"] == "queued"
    c.pool_remove("GPU-fake-1", now_mode=False)
    assert c.store.lease(int(q["lease_id"][1:]))["state"] == "cancelled"


async def test_extend_rules():
    c, clock, *_ = make()
    v = c.request(P("a"), 1, 0.5, "")
    e = c.extend(P("a"), v["lease_id"], 0.5)
    assert e["extended"] and e["hours"] == 1
    e = c.extend(P("a"), v["lease_id"], 2)
    assert not e["extended"] and "per-lease max" in e["reason"]
    c.request(P("b"), 2, 0.5, "")              # someone waits
    e = c.extend(P("a"), v["lease_id"], 0.25)
    assert not e["extended"] and "waiting" in e["reason"]


async def test_foreground_job_stopped_when_client_detaches():
    c, clock, inv, runner = make()
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    p = P(container="sb1")
    lid = c.request(p, 1, 1, "")["lease_id"]
    j = await c.submit_job(p, lid, ["sleep", "100"], cwd="/tmp", detach=False)
    assert "not on a volume" in j["warnings"][0]
    jid = int(j["job_id"][1:])
    c.attach(jid)
    clock.advance(60)
    await c.tick()
    assert runner.stopped == []
    c.detach(jid)
    clock.advance(16)
    await c.tick()
    await asyncio.sleep(0)
    assert runner.stopped == [f"gpulake-j{jid}"]


async def test_ownership_and_job_requires_sandbox():
    c, *_ = make()
    v = c.request(P("a"), 1, 1, "")
    with pytest.raises(ApiError):
        c.release(P("b"), v["lease_id"])
    with pytest.raises(ApiError) as e:   # no sandbox (host token) on this host's GPUs: a cooperative lease, no jobs
        await c.submit_job(P("a"), v["lease_id"], ["true"])
    assert "this host's GPUs, which a host token uses directly" in e.value.msg


async def test_token_pinning():
    c, clock, inv, runner = make()
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/w", "", [], [], ["172.18.0.2"])
    runner.sandboxes["sb2"] = Sandbox("id2", "sb2", "img", "/w", "", [], [], ["172.18.0.3"])
    tok = c.create_token("alice", "a1")
    p = await c.authenticate(tok, "172.18.0.2")
    assert p.container == "sb1"
    with pytest.raises(ApiError) as e:
        await c.authenticate(tok, "172.18.0.3")
    assert e.value.status == 403
    c.revoke_tokens(agent="a1")
    with pytest.raises(ApiError):
        await c.authenticate(tok, "127.0.0.1")


async def test_sandbox_gone_releases_leases():
    c, clock, inv, runner = make()
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/w", "", [], [], ["172.18.0.2"])
    tok = c.create_token("alice", "a1")
    p = await c.authenticate(tok, "172.18.0.2")
    v = c.request(p, 1, 1, "")
    del runner.sandboxes["sb1"]
    await c.tick()
    assert c.store.lease(int(v["lease_id"][1:]))["state"] == "revoked"


async def test_mcp_rpc():
    c, *_ = make()
    p = P()
    init = await mcp.handle_rpc(c, p, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                       "params": {"protocolVersion": "2025-06-18"}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert await mcp.handle_rpc(c, p, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tl = await mcp.handle_rpc(c, p, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert {t["name"] for t in tl["result"]["tools"]} >= {"gpu_request", "gpu_run", "gpu_release"}
    r = await mcp.handle_rpc(c, p, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                    "params": {"name": "gpu_request",
                                               "arguments": {"gpus": 1, "hours": 0.5, "purpose": "t"}}})
    body = json.loads(r["result"]["content"][0]["text"])
    assert body["state"] == "granted" and not r["result"]["isError"]
    r = await mcp.handle_rpc(c, p, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                    "params": {"name": "gpu_release", "arguments": {"lease_id": "L999"}}})
    assert r["result"]["isError"]


# ---------------------------------------------------------------- pre-expiry signal
async def _job_on_lease(c, runner, hours=0.5, **kw):
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    p = P(container="sb1")
    lid = c.request(p, 1, hours, "")["lease_id"]
    j = await c.submit_job(p, lid, ["python", "train.py"], detach=True, **kw)
    return p, lid, j


async def test_notify_signal_sent_once_and_again_after_extend():
    c, clock, inv, runner = make()
    p, lid, j = await _job_on_lease(c, runner, notify_signal="usr1", notify_before=300)
    assert j["notify_signal"] == "SIGUSR1" and j["signal_sent"] is False
    clock.advance(0.5 * H - 301)
    await c.tick(); await asyncio.sleep(0)
    assert runner.signals == []
    clock.advance(2)
    await c.tick(); await asyncio.sleep(0)
    await c.tick(); await asyncio.sleep(0)
    assert runner.signals == [(j_name(j), "SIGUSR1")]          # once, not every tick
    c.extend(p, lid, 0.5)
    await c.tick(); await asyncio.sleep(0)
    assert len(runner.signals) == 1                              # new expiry is 30 min away
    clock.advance(0.5 * H)
    await c.tick(); await asyncio.sleep(0)
    assert len(runner.signals) == 2                              # signalled again before the new expiry


async def test_notify_signal_is_opt_in_and_validated():
    c, clock, inv, runner = make()
    p, lid, j = await _job_on_lease(c, runner)
    clock.advance(0.5 * H - 10)
    await c.tick(); await asyncio.sleep(0)
    assert runner.signals == [] and "notify_signal" not in j
    with pytest.raises(ApiError) as e:
        await c.submit_job(p, lid, ["true"], notify_signal="KILL")
    assert e.value.status == 400


# ---------------------------------------------------------------- GPU handoff between agents
async def test_gpus_not_reassigned_until_old_jobs_are_gone():
    c, clock, inv, runner = make()
    runner.stuck = True                                          # docker stop does not kill it (yet)
    p, lid, j = await _job_on_lease(c, runner, hours=1)
    held = c.lease_view(c.store.lease(int(lid[1:])))["gpu_uuids"][0]
    c.request(P("other"), 1, 1, "")                              # takes the second pool GPU
    clock.advance(600)
    c.release(p, lid)
    await asyncio.sleep(0)
    b = c.request(P("b"), 1, 1, "")
    assert b["state"] == "queued"                                # old job still on the GPU
    assert c.admin_status()["gpus"][[g["uuid"] for g in c.admin_status()["gpus"]].index(held)][
        "lingering_job"] == j["job_id"]
    clock.advance(20)
    runner.finish(int(j["job_id"][1:]), 137)                     # container finally gone
    assert c.store.lease(int(b["lease_id"][1:]))["state"] == "granted"
    old = c.store.lease(int(lid[1:]))
    assert old["ended"] == clock.t                               # old agent is charged until then


# ---------------------------------------------------------------- identity
async def test_sandbox_token_rejected_from_host_and_host_token_from_sandbox():
    c, clock, inv, runner = make()
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/w", "", [], [], ["172.18.0.2"])
    tok = c.create_token("alice", "a1", container="sb1")
    with pytest.raises(ApiError) as e:
        await c.authenticate(tok, "127.0.0.1")
    assert e.value.status == 403 and "belongs to a sandbox" in e.value.msg
    assert (await c.authenticate(tok, "172.18.0.2")).container == "sb1"
    htok = c.create_token("alice", "hostagent", host=True)
    p = await c.authenticate(htok, "127.0.0.1")
    assert p.container is None
    with pytest.raises(ApiError) as e:
        await c.authenticate(htok, "172.18.0.2")
    assert e.value.status == 403
    lid = c.request(p, 1, 0.5, "")["lease_id"]
    with pytest.raises(ApiError) as e:   # (its jobs run on remote machines: tests/test_hostjobs.py)
        await c.submit_job(p, lid, ["true"])
    assert "which a host token uses directly" in e.value.msg


async def test_unpinned_token_rejected_from_unknown_address():
    c, clock, inv, runner = make()
    tok = c.create_token("alice", "a1")
    with pytest.raises(ApiError) as e:
        await c.authenticate(tok, "192.168.1.50")
    assert e.value.status == 403


async def test_two_live_sandboxes_cannot_share_an_agent_identity():
    c, clock, inv, runner = make()
    runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/w", "", [], [], ["172.18.0.2"])
    runner.sandboxes["sb2"] = Sandbox("id2", "sb2", "img", "/w", "", [], [], ["172.18.0.3"])
    c.create_token("alice", "a1", container="sb1")
    assert await c.identity_conflict("alice", "a1", "sb2") == "sb1"
    t2 = c.create_token("alice", "a1")                          # unbound; would pin to sb2
    with pytest.raises(ApiError) as e:
        await c.authenticate(t2, "172.18.0.3")
    assert "already in use" in e.value.msg
    del runner.sandboxes["sb1"]                                  # old sandbox gone -> name is free again
    c._sb_cache.clear()
    assert (await c.authenticate(t2, "172.18.0.3")).container == "sb2"


async def test_respect_foreign_off_allows_shared_gpus():
    c, clock, inv, _ = make({"pool": {"respect_foreign": False}})
    inv.set_busy("GPU-fake-0")
    await c.tick()
    assert c.request(P(), 2, 1, "")["state"] == "granted"


# ---------------------------------------------------------------- notices + claim deadline
def lease(c, v):
    return c.store.lease(int(v["lease_id"][1:]))


async def test_queued_grant_is_claimed_when_any_call_tells_the_agent():
    c, clock, *_ = make(pool=(0,))
    a = c.request(P("a"), 1, 1, "")
    b = c.request(P("b"), 1, 0.5, "")
    assert b["state"] == "queued"
    clock.advance(600)
    c.release(P("a"), a["lease_id"])
    lb = lease(c, b)
    assert lb["state"] == "granted" and lb["claimed"] is None and lb["granted"] is None   # not started yet
    assert c.admin_status()["leases"][0]["unclaimed"] is True
    clock.advance(120)
    r = c.annotate(P("b"), {"anything": 1})                    # e.g. the agent's next unrelated call
    assert len(r["notices"]) == 1 and r["notices"][0].startswith(f"{b['lease_id']} was granted")
    lb = lease(c, b)
    assert lb["claimed"] == clock.t and lb["granted"] == clock.t           # clock starts at the claim
    assert lb["expires"] == clock.t + 0.5 * H
    assert "notices" not in c.annotate(P("b"), {})                         # told only once
    assert "notices" not in c.annotate(P("a"), {})                         # nothing for other agents


async def test_waiting_agent_claims_on_wake_without_a_notice():
    c, clock, *_ = make(pool=(0,))
    a = c.request(P("a"), 1, 1, "")
    b = c.request(P("b"), 1, 1, "")
    w = asyncio.create_task(c.wait(P("b"), b["lease_id"], 30))
    await asyncio.sleep(0)
    c.release(P("a"), a["lease_id"])
    v = c.annotate(P("b"), await w)
    assert v["state"] == "granted" and "notices" not in v and lease(c, b)["claimed"] is not None


async def test_unclaimed_grant_goes_to_the_back_of_the_queue():
    c, clock, *_ = make(pool=(0,))
    a = c.request(P("a"), 1, 1, "")
    b = c.request(P("b"), 1, 1, "")
    d = c.request(P("d"), 1, 1, "")
    c.release(P("a"), a["lease_id"])
    assert lease(c, b)["state"] == "granted"
    clock.advance(301)
    await c.tick()
    assert lease(c, b)["state"] == "queued" and lease(c, d)["state"] == "granted"   # d went first
    r = c.annotate(P("b"), {})
    assert "not claimed within 5 min" in r["notices"][0] and "position 1" in r["notices"][0]
    assert c.lease_view(lease(c, b))["missed_claims"] == 1


async def test_second_missed_claim_cancels():
    c, clock, *_ = make(pool=(0,))
    a = c.request(P("a"), 1, 1, "")
    b = c.request(P("b"), 1, 1, "")
    c.release(P("a"), a["lease_id"])
    for _ in range(2):
        clock.advance(301)
        await c.tick()
    lb = lease(c, b)
    assert lb["state"] == "cancelled" and "not claimed" in lb["end_reason"]
    r = c.annotate(P("b"), {})
    assert r["notices"][0].startswith(f"{b['lease_id']} cancelled")
    assert c.pool_summary()["free_gpus"] == 1


async def test_unclaimed_time_is_not_charged_and_lease_does_not_expire_early():
    c, clock, *_ = make(pool=(0,))
    a = c.request(P("a"), 1, 1, "")
    b = c.request(P("b"), 1, 0.05, "")                        # 3 minutes
    c.release(P("a"), a["lease_id"])
    clock.advance(240)                                        # longer than the lease, shorter than deadline
    await c.tick()
    assert lease(c, b)["state"] == "granted"
    v = c.lease_view(lease(c, b))                             # agent looks -> claimed now
    assert v["charged_gpu_hours"] == 0 and v["minutes_left"] == 3


async def test_notice_for_lease_that_ended_while_agent_was_away():
    c, clock, *_ = make()
    v = c.request(P("a"), 1, 0.5, "")
    clock.advance(0.5 * H + 200)
    await c.tick()
    r = c.annotate(P("a"), {})
    assert r["notices"] == [f"{v['lease_id']} expired: lease time (plus grace) ran out."]
    assert "notices" not in c.annotate(P("a"), {})


async def test_claim_deadline_disabled_starts_clock_at_grant():
    c, clock, *_ = make({"policy": {"claim_deadline": 0}}, pool=(0,))
    a = c.request(P("a"), 1, 1, "")
    b = c.request(P("b"), 1, 1, "")
    clock.advance(60)
    c.release(P("a"), a["lease_id"])
    lb = lease(c, b)
    assert lb["claimed"] == lb["granted"] == clock.t
    clock.advance(600)                                        # past the 5 min deadline, before idle reclaim
    await c.tick()
    assert lease(c, b)["state"] == "granted"                  # never requeued


async def test_mcp_tool_results_carry_notices():
    c, clock, *_ = make(pool=(0,))
    a = c.request(P("a"), 1, 1, "")
    b = c.request(P("b"), 1, 1, "")
    c.release(P("a"), a["lease_id"])
    r = await mcp.handle_rpc(c, P("b"), {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                         "params": {"name": "gpu_extend", "arguments": {"lease_id": "L999", "hours": 1}}})
    assert r["result"]["isError"]                              # errors don't carry notices ...
    r = await mcp.handle_rpc(c, P("b"), {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                         "params": {"name": "gpu_request", "arguments": {"gpus": 1, "hours": 0.1, "purpose": "x"}}})
    body = json.loads(r["result"]["content"][0]["text"])
    assert any(n.startswith(f"{b['lease_id']} was granted") for n in body["notices"])   # ... but this does


async def test_denials_say_whether_they_clear_by_themselves():
    c, *_ = make({"policy": {"defaults": {"max_concurrent_gpus": 1}}})
    assert c.request(P("a1"), 1, 0.1, "")["state"] == "granted"
    d = c.request(P("a1"), 1, 0.1, "")              # own lease ends -> fits again
    assert d["state"] == "denied" and d["retryable"] is True
    d = c.request(P("a2"), 2, 0.1, "")              # larger than the cap: never fits
    assert d["state"] == "denied" and d["retryable"] is False
    c2, *_ = make()                                 # 2 GPU-h per 8h
    assert c2.request(P(), 2, 1, "")["state"] == "granted"
    d = c2.request(P(), 1, 0.5, "")                 # budget reserved by an open lease
    assert d["state"] == "denied" and d["retryable"] is True
    d = make()[0].request(P(), 1, 0.1, "")
    assert "retryable" not in d                     # only on denials
    c3, *_ = make({"policy": {"defaults": {"budgets": [{"gpu_hours": 0.5, "window": "8h"}]}}})
    d = c3.request(P(), 1, 1, "")                   # bigger than the whole budget
    assert d["state"] == "denied" and d["retryable"] is False


# ---------------------------------------------------------------- foreign processes on leased GPUs
def SB(agent="a1"):
    return P(agent, container=f"sb-{agent}")


async def test_foreign_process_on_leased_gpu_is_reported_once_per_episode():
    c, clock, inv, runner = make()
    p = SB()
    v = c.annotate(p, c.request(p, 1, 1, "bench"))      # as the API does: the agent has seen the grant
    lid, u = int(v["lease_id"][1:]), v["gpu_uuids"][0]
    runner.pid_lease[100] = lid
    inv.set_procs(u, [(100, 2000)])                      # our own job: no warning
    await c.tick()
    assert "notices" not in c.annotate(p, {})
    inv.set_procs(u, [(100, 2000), (777, 3600)])         # someone else's process shows up
    clock.advance(5)
    await c.tick()
    n = c.annotate(p, {})["notices"]
    assert len(n) == 1 and f"GPU {inv.state[u].index} (3.5 GB, 1 process)" in n[0] and "outside this lease" in n[0]
    assert "notices" not in c.annotate(p, {})            # told once per episode
    view = c.lease_view(c.store.lease(lid))
    assert view["foreign"][0]["mem_mib"] == 3600 and any("outside this lease" in w for w in view["warnings"])
    st = c.admin_status()
    assert [g["foreign_on_lease"]["mem_mib"] for g in st["gpus"] if g["uuid"] == u] == [3600]
    for _ in range(4):
        clock.advance(10)
        await c.tick()
    assert c.store.lease(lid)["contended_s"] == pytest.approx(40)
    inv.set_procs(u, [(100, 2000)])                      # it goes away: episode closed
    clock.advance(10)
    await c.tick()
    l = c.store.lease(lid)
    assert l["foreign_since"] is None and l["contended_s"] == pytest.approx(50)
    assert "foreign" not in c.lease_view(l) and c.lease_view(l)["contended_s"] == 50
    inv.set_procs(u, [(100, 2000), (888, 500)])          # a new episode is reported again
    clock.advance(10)
    await c.tick()
    assert len(c.annotate(p, {})["notices"]) == 1
    r = c.release(p, v["lease_id"])
    assert r["contended_s"] == pytest.approx(50)         # kept on the ended lease (usage reports)


async def test_foreign_process_does_not_keep_an_idle_lease_alive():
    c, clock, inv, runner = make()
    a, b = SB("a"), SB("b")
    la, lb = c.request(a, 1, 2, ""), c.request(b, 1, 2, "")
    runner.pid_lease[100] = int(lb["lease_id"][1:])
    inv.set_procs(la["gpu_uuids"][0], [(777, 3600)])     # only a foreign process on a's GPU
    inv.set_procs(lb["gpu_uuids"][0], [(100, 2000)])     # b's own job process
    for _ in range(9):
        clock.advance(120)
        await c.tick()
    assert c.store.lease(int(la["lease_id"][1:]))["state"] == "reclaimed"
    assert c.store.lease(int(lb["lease_id"][1:]))["state"] == "granted"


async def test_contended_gpu_settles_before_regrant():
    c, clock, inv, runner = make(pool=(0,))
    p = SB()
    v = c.request(p, 1, 1, "")
    u = v["gpu_uuids"][0]
    inv.set_procs(u, [(777, 3600)])
    await c.tick()
    inv.set_procs(u, [])                                 # foreign process gone, lease released
    c.release(p, v["lease_id"])
    clock.advance(1)
    await c.tick()
    q = c.request(SB("a2"), 1, 1, "")
    assert q["state"] == "queued"                        # the GPU must be free for `settle` (60 s) first
    clock.advance(61)
    await c.tick()
    assert c.store.lease(int(q["lease_id"][1:]))["state"] == "granted"


async def test_contention_memory_fallback_and_attribution_failure():
    c, clock, inv, runner = make()
    p = SB()
    v = c.request(p, 1, 1, "")
    lid, u = int(v["lease_id"][1:]), v["gpu_uuids"][0]
    inv.set_procs(u, [(777, -1)], extra_mem_mib=5000)    # NVML gives no per-process memory
    await c.tick()
    assert json.loads(c.store.lease(lid)["foreign_json"])[0]["mem_mib"] == 5000
    inv.set_procs(u, [])
    clock.advance(5)
    await c.tick()

    async def broken(pids):
        raise RuntimeError("docker down")
    runner.attribute = broken                            # can't tell ours from theirs: no false alarm
    inv.set_procs(u, [(100, 2000)])
    clock.advance(5)
    await c.tick()
    assert c.store.lease(lid)["foreign_since"] is None


async def test_cooperative_lease_keeps_counting_all_gpu_use_as_its_own():
    c, clock, inv, runner = make()
    p = P()                                              # host token: no sandbox
    v = c.annotate(p, c.request(p, 1, 1, ""))
    inv.set_procs(v["gpu_uuids"][0], [(555, 3000)])      # its own process, run directly on the GPU
    await c.tick()
    assert c.store.lease(int(v["lease_id"][1:]))["foreign_since"] is None
    assert "notices" not in c.annotate(p, {})


# ---------------------------------------------------------------- sandbox snapshots for jobs
async def test_snapshot_choice_precedence():
    async def run(over=None, sb_env=(), **kw):
        c, clock, inv, runner = make(over)
        runner.sandboxes["sb1"] = Sandbox("id1", "sb1", "img", "/work", "", list(sb_env), ["/work"], ["172.18.0.2"])
        p = P(container="sb1")
        lid = c.request(p, 1, 1, "")["lease_id"]
        j = await c.submit_job(p, lid, ["true"], detach=True, **kw)
        return bool(runner.snapshots), j
    assert (await run())[0] is False                                         # default: off
    used, j = await run({"runner": {"snapshot": True}})                      # deployment default
    assert used and j["snapshot"] is True
    assert (await run({"runner": {"snapshot": True}}, snapshot=False))[0] is False   # per job wins
    assert (await run(sb_env=["GPULAKE_SNAPSHOT=1"]))[0] is True           # sandbox container env
    assert (await run({"runner": {"snapshot": True}}, sb_env=["GPULAKE_SNAPSHOT=0"]))[0] is False
    assert (await run(env={"GPULAKE_SNAPSHOT": "yes"}))[0] is True        # caller's env (gpurun forwards it)
    assert (await run(sb_env=["GPULAKE_SNAPSHOT=1"], snapshot=False))[0] is False
    used, j = await run(snapshot=True, cwd="/opt/x")                         # outside the shared mounts
    assert used and "NOT copied back" in j["warnings"][0]


# ------------------------------------------------------------------ submitted jobs (gpurun submit)
def _sbx(c, runner, name="sb1"):
    runner.sandboxes[name] = Sandbox("id-" + name, name, "img", "/work", "", [], ["/work"], ["172.18.0.2"])
    return P(container=name)


async def _settle():
    for _ in range(10):
        await asyncio.sleep(0)


async def test_submit_runs_when_free_and_releases_on_exit():
    c, clock, inv, runner = make()
    p = _sbx(c, runner)
    v = await c.submit(p, 1, 0.1, ["python", "bench.py"], purpose="bench v1")
    await _settle()
    jid = int(v["job_id"][1:])
    j = c.job_view(c.store.job(jid))
    assert j["state"] == "running" and j["gpus"] == 1 and j["queued_s"] == 0 and len(j["gpu_indices"]) == 1
    lid = c.store.job(jid)["lease_id"]
    assert c.store.lease(lid)["claimed"] is not None          # nobody has to claim it
    assert "notices" not in c.annotate(p, {})                  # no "granted" notice for a submitted job
    clock.advance(30)
    runner.finish(jid, 0)
    l = c.store.lease(lid)
    assert l["state"] == "released" and "finished (exit code 0)" in l["end_reason"]
    assert l["ended"] - l["granted"] == pytest.approx(30)     # charged only while the job ran
    n = c.annotate(p, {})["notices"]
    assert len(n) == 1 and n[0].startswith(f"J{jid} (python bench.py) exited with exit code 0, ran 30s")
    assert "notices" not in c.annotate(p, {})


async def test_submit_queues_then_starts_by_itself():
    c, clock, inv, runner = make(pool=(0,))
    p, q = _sbx(c, runner, "sb1"), _sbx(c, runner, "sb2")
    q = P("a2", container="sb2")
    hold = c.request(q, 1, 1, "hog")
    assert hold["state"] == "granted"
    v = await c.submit(p, 1, 0.05, ["true"])
    await _settle()
    assert v["state"] == "queued" and v["queue_position"] == 1 and "hint" in v
    assert c.job_view(c.store.job(int(v["job_id"][1:])))["state"] == "queued"
    clock.advance(120)
    c.release(q, hold["lease_id"])
    await _settle()
    jv = c.job_view(c.store.job(int(v["job_id"][1:])))
    assert jv["state"] == "running" and jv["queued_s"] == 120
    assert runner.started[-1]["cwd"] == "/work" and runner.started[-1]["argv"] == ["true"]
    st = c.status(p)
    assert [x["job_id"] for x in st["jobs"]] == [v["job_id"]]


async def test_submit_stop_while_queued_cancels():
    c, clock, inv, runner = make(pool=(0,))
    p = _sbx(c, runner)
    c.request(P("a2", container="sb1"), 1, 1, "hog")
    v = await c.submit(p, 1, 0.05, ["true"], snapshot=True)
    jid = int(v["job_id"][1:])
    assert runner.presnapshots == [jid]                       # captured at submit time
    out = await c.stop_job(p, v["job_id"])
    assert out["state"] == "cancelled" and "stopped before it started" in out["error"]
    await _settle()
    assert runner.dropped == [jid]                             # its snapshot is thrown away
    assert c.store.lease(c.store.job(jid)["lease_id"])["state"] == "cancelled"
    assert not runner.started


async def test_submit_snapshot_is_pretaken_and_lease_is_job_only():
    c, clock, inv, runner = make()
    p = _sbx(c, runner)
    v = await c.submit(p, 1, 0.05, ["true"], snapshot=True)
    await _settle()
    assert runner.started[-1]["snapshot"] is True and runner.started[-1]["pretaken"] is True
    lid = c.store.job(int(v["job_id"][1:]))["lease_id"]
    with pytest.raises(ApiError, match="only runs the submitted job"):
        await c.submit_job(p, f"L{lid}", ["sh"])


async def test_submit_start_failure_frees_gpus():
    c, clock, inv, runner = make(pool=(0,))
    p = _sbx(c, runner)
    runner.fail_start = "no such image"
    v = await c.submit(p, 1, 0.05, ["true"])
    await _settle()
    j = c.store.job(int(v["job_id"][1:]))
    assert j["state"] == "failed" and "no such image" in j["error"]
    assert c.store.lease(j["lease_id"])["state"] == "released"
    assert "failed" in c.annotate(p, {})["notices"][0]
    runner.fail_start = None
    assert c.request(P("a2", container="sb1"), 1, 1, "")["state"] == "granted"


async def test_submit_needs_a_sandbox_and_obeys_policy():
    c, clock, inv, runner = make()
    v = await c.submit(P(), 1, 0.1, ["true"])   # no sandbox: only remote machines would do, and there are none
    assert v["state"] == "denied" and "remote machine" in v["reason"] and not c.store.jobs()
    p = _sbx(c, runner)
    assert (await c.submit(p, 3, 0.1, ["true"]))["state"] == "denied"
    assert not c.store.jobs()                                   # a denial leaves no job behind


async def test_submitted_job_past_its_time_is_stopped():
    c, clock, inv, runner = make()
    p = _sbx(c, runner)
    v = await c.submit(p, 1, 0.05, ["sleep", "1000"])
    await _settle()
    clock.advance(0.05 * H + c.policy.expiry_grace + 1)
    await c.tick()
    await _settle()
    j = c.store.job(int(v["job_id"][1:]))
    assert j["state"] == "exited" and j["exit_code"] == 137
    assert c.store.lease(j["lease_id"])["state"] == "expired"


async def test_mcp_gpu_submit():
    c, clock, inv, runner = make()
    p = _sbx(c, runner)
    v = await mcp.call_tool(c, p, "gpu_submit", {"gpus": 1, "hours": 0.05, "command": "nvidia-smi"})
    await _settle()
    assert runner.started[-1]["argv"] == ["sh", "-c", "nvidia-smi"]
    runner.finish(int(v["job_id"][1:]), 0)
    out = await mcp.call_tool(c, p, "gpu_logs", {"job_id": v["job_id"], "wait_s": 1})
    assert out["state"] == "exited" and out["exit_code"] == 0


async def test_usage_report_held_vs_job_vs_util():
    c, clock, inv, runner = make({"server": {"sample_every": "1s"}}, pool=(0,))
    t0 = clock.t
    p = _sbx(c, runner)
    hold = c.annotate(p, c.request(p, 1, 1, "think"))           # held 100 s, a 40 s job in it
    j = await c.submit_job(p, hold["lease_id"], ["bench"], detach=True)
    u = hold["gpu_uuids"][0]
    inv.state[u].util = 90
    for _ in range(40):
        clock.advance(1)
        await c.tick()
    runner.finish(int(j["job_id"][1:]), 0)
    inv.state[u].util = 0
    for _ in range(60):
        clock.advance(1)
        await c.tick()
    q = P("a2", container="sb1")
    v = await c.submit(q, 1, 0.05, ["bench2"])                  # queued behind a1's lease, then runs 30 s
    await _settle()
    clock.advance(10)
    c.release(p, hold["lease_id"])                               # a1 releases 10 s later
    await _settle()
    inv.state[u].util = 50
    for _ in range(30):
        clock.advance(1)
        await c.tick()
    runner.finish(int(v["job_id"][1:]), 0)
    inv.state[u].util = 0
    for _ in range(60):
        clock.advance(1)
        await c.tick()
    r = c.report(t0, clock.t)
    g = r["gpus"][0]
    span = clock.t - t0                                          # 200 s
    assert span == pytest.approx(200)
    assert g["held_pct"] == pytest.approx(100 * 140 / 200, abs=1)   # 110 s hold + 30 s submitted
    assert g["job_pct"] == pytest.approx(100 * 70 / 200, abs=1)     # 40 + 30 s of jobs
    assert g["idle_held_pct"] == pytest.approx(100 * 70 / 200, abs=1)
    assert g["sm_util_mean"] == pytest.approx((40 * 90 + 30 * 50) / 130, abs=0.5)  # samples while leased (130)
    assert g["outside_pct"] == 0
    a1, a2 = r["agents"]["alice/a1"], r["agents"]["alice/a2"]
    assert a1["held_gpu_s"] == pytest.approx(110) and a1["job_gpu_s"] == pytest.approx(40)
    assert a2["submitted_jobs"] == 1 and a2["used_pct_of_held"] == pytest.approx(100)
    assert a2["queue_wait_s"]["max"] == pytest.approx(10)        # waited for a1's release
    from gpulake.report import format_report
    assert "held but idle" in format_report(r)


async def test_process_that_exits_before_attribution_is_not_foreign():
    """NVML lists a short-lived process (e.g. nvcc -arch=native's GPU probe in our own job); it exits before
    its cgroup is read. That is not foreign use, and must not make the GPU sit out a settle period."""
    from gpulake.runner import GONE
    c, clock, inv, runner = make(pool=(0,))
    p = SB()
    v = c.annotate(p, c.request(p, 1, 1, "bench"))
    u = v["gpu_uuids"][0]
    runner.pid_lease[300] = GONE
    inv.set_procs(u, [(300, 2112)])
    await c.tick()
    assert "foreign" not in c.lease_view(c.store.lease(int(v["lease_id"][1:])))
    assert u not in c.foreign_at
    inv.set_procs(u, [])
    c.release(p, v["lease_id"])
    assert c.request(SB("a2"), 1, 1, "next")["state"] == "granted"   # no settle wait


async def test_memory_without_a_process_must_last_to_count_as_foreign():
    """NVML shows memory in use but no process for a moment while a CUDA process starts or exits (our own
    job's nvcc -arch=native, ncu, nsys). Only a lasting state (e.g. a process NVML can't map) is foreign."""
    c, clock, inv, runner = make(pool=(0,))
    p = SB()
    v = c.annotate(p, c.request(p, 1, 1, "bench"))
    lid, u = int(v["lease_id"][1:]), v["gpu_uuids"][0]
    inv.set_procs(u, [], extra_mem_mib=1343)          # blip
    await c.tick()
    clock.advance(3)
    await c.tick()
    inv.set_procs(u, [])
    clock.advance(1)
    await c.tick()
    assert c.store.lease(lid)["foreign_since"] is None and u not in c.foreign_at
    inv.set_procs(u, [], extra_mem_mib=20000)         # lasting
    for _ in range(12):
        clock.advance(1)
        await c.tick()
    assert c.store.lease(lid)["foreign_since"] is not None and u in c.foreign_at


def test_gpu_info_gives_compile_targets_without_a_gpu():
    """Agents compile in GPU-less sandboxes, where nvcc -arch=native silently picks a default arch:
    gpu_info tells them what to target instead of an nvidia-smi probe job."""
    c, clock, inv, runner = make(pool=(0, 1))
    v = c.gpu_info()
    assert v["gpus"] == [{"backend": "local", "name": "FakeGPU", "count": 2, "compute_capability": "9.0", "memory_gib": 80.0,
                          "max_sm_clock_mhz": 1980, "sm_count": None, "peak_mem_bw_gbps": None,
                          "nvcc_arch": "sm_90", "nvcc_arch_specific": "sm_90a",
                          "torch_cuda_arch_list": "9.0"}]
    assert v["cuda_driver"] == "12.8" and "-arch=sm_90" in v["hint"] and "-arch=native" in v["hint"]
    assert c.status(SB())["gpu_models"] == v["gpus"]


async def test_a_slow_container_start_does_not_eat_the_lease():
    """lovelace, 2026-11-26: with other users' image builds running, `docker run` took up to 9 minutes. The lease
    clock ran from the grant, so a 3-minute job's lease expired as its container came up (killed at once), and the
    start time was charged to the agent's GPU budget. While a lease's job is starting, the lease neither expires
    nor is reclaimed, and its clock starts when the job runs."""
    c, clock, inv, runner = make()
    p = _sbx(c, runner)
    runner.start_gate = asyncio.Event()
    runner.start_wait_s = 400.0
    v = await c.submit(p, 1, 0.05, ["python", "bench.py"])      # a 3-minute lease
    await _settle()
    jid = int(v["job_id"][1:])
    lid = c.store.job(jid)["lease_id"]
    t_grant = c.store.lease(lid)["granted"]
    clock.advance(400)                                          # `docker run` hangs past the lease's end + grace
    await c.tick()
    assert c.store.lease(lid)["state"] == "granted" and c.store.job(jid)["state"] == "starting"
    runner.start_gate.set()
    await _settle()
    l = c.store.lease(lid)
    assert c.store.job(jid)["state"] == "running"
    assert l["granted"] == pytest.approx(t_grant + 400) and l["expires"] - l["granted"] == pytest.approx(0.05 * H)
    clock.advance(120)
    await c.tick()
    assert c.store.lease(lid)["state"] == "granted"            # 2 of its 3 minutes used: still running
    runner.finish(jid, 0)
    l = c.store.lease(lid)
    assert l["ended"] - l["granted"] == pytest.approx(120)     # charged only while the job ran


async def test_a_managed_lease_is_ended_only_by_its_program():
    """a film's model server: an agent of the film (the same token) tidied it away with `gpurun release --all`"""
    c, *_ = make()
    p = P()
    v = c.request(p, 1, 0.5, "model server", managed="Give it back with X.")
    assert v["managed"] == "Give it back with X."
    with pytest.raises(ApiError) as e:
        c.release(p, v["lease_id"])
    assert e.value.status == 409 and "Give it back with X." in e.value.msg
    assert c.release(p, v["lease_id"], managed=True)["state"] == "released"
    v = c.request(p, 1, 0.5, "a job")
    assert "managed" not in v and c.release(p, v["lease_id"])["state"] == "released"
