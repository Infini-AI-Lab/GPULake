"""Billing: what costs money now (GET /admin/billing) and the forced sweep (POST /admin/billing/sweep,
PodBackend.sweep): a leaked machine, a machine kept warm after the last lease ended, a terminate that fails, a
provider that still lists a terminated machine, a create in flight during a sweep, left-over job containers. Fake
providers only: no cloud calls."""
import asyncio

from aiohttp.test_utils import TestClient, TestServer

from gpulake import api, gpuctl, remote
from gpulake.runner import RunnerError

from test_core import P   # noqa: E402
from test_film import boot, mixed   # noqa: E402


class OkTransport(remote.Transport):
    async def run(self, cmd, **kw):
        return 0, "", ""


class Cloud:
    """A rented-machine provider with an account: what create() made stays listed until terminate() works.
    refuse: machine ids whose terminate fails; sticky: ids still listed after a terminate that succeeded."""

    def __init__(self, cost=0.42):
        self.account: dict[str, str] = {}      # id -> name
        self.terminated, self.created, self.cost, self.n = [], [], cost, 0
        self.refuse: set[str] = set()
        self.sticky: set[str] = set()
        self.list_gate: asyncio.Event | None = None
        self.create_gate: asyncio.Event | None = None
        self.listings = 0

    async def create(self, name, gpus, image, pubkey, pull_auth=None, **kw):
        self.n += 1
        mid = f"m{self.n}"
        self.account[mid] = name               # it exists (and bills) from here on
        self.created.append(mid)
        if self.create_gate is not None:
            await self.create_gate.wait()      # created on the provider, not answered yet
        return mid, self.cost * gpus

    async def status(self, mid):
        if mid not in self.account:
            return {"state": "gone", "transport": None, "detail": ""}
        return {"state": "running", "transport": OkTransport(), "detail": ""}

    async def terminate(self, mid):
        if mid in self.refuse:
            raise RunnerError(f"HTTP 500 from the provider terminating {mid}")
        self.terminated.append(mid)
        if mid not in self.sticky:
            self.account.pop(mid, None)

    async def list(self, prefix):
        self.listings += 1
        if self.list_gate is not None:
            await self.list_gate.wait()
        return [mid for mid, name in self.account.items() if name.startswith(prefix)]


def backend(tmp_path, prov, **cfg):
    c = {"slots": 2, "keep_warm": "10m", "provider": "fake", "gpu_type": "RTX_4090"} | cfg
    return remote.PodBackend("vast", c, 1000, str(tmp_path), str(tmp_path), "gc", on_exit=lambda *a: None,
                             provider=prov)


def lease(lid, uuids, agent="a1"):
    return {"id": lid, "user": "u", "agent": agent, "gpu_uuids": uuids}


async def settle(b):
    for t in list(b._ready.values()):
        try:
            await t
        except RunnerError:
            pass
    await asyncio.sleep(0)


async def test_report_shows_leased_warm_and_orphaned_machines_with_their_price(tmp_path):
    p = Cloud()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["vast:0"]))
    b.lease_granted(lease(2, ["vast:1"], agent="a2"))
    await settle(b)
    b.lease_ended(lease(2, ["vast:1"], agent="a2"))
    p.account["leak1"] = "gc-vast-L7"                 # a create that timed out but happened
    p.account["theirs"] = "someone-else-box"          # not under our prefix: never ours to report or touch
    assert await b.refresh_listing() == ["m1", "m2", "leak1"]
    v = b.billing_view()
    rows = {m["id"]: m for m in v["machines"]}
    assert rows["m1"]["lease"] == "L1" and rows["m1"]["warm_until"] is None and rows["m1"]["usd_per_hour"] == 0.42
    assert rows["m2"]["lease"] is None and rows["m2"]["state"] == "warm" and rows["m2"]["owner"] == "u/a2"
    assert abs(rows["m2"]["warm_until"] - (rows["m2"]["idle_since"] + 600)) < 1e-6
    assert rows["m1"]["gpu_name"] == "RTX 4090"
    assert v["orphans"] == [{"id": "leak1"}] and v["billed"] and v["usd_per_hour"] == 0.84
    assert v["listed_at"] and not v["list_error"]


async def test_forced_sweep_terminates_the_leak_and_confirms_it_never_a_leased_machine(tmp_path):
    p = Cloud()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["vast:0"]))
    await settle(b)
    p.account["leak1"] = "gc-vast-L7"
    r = await b.sweep(idle_now=True)
    assert [t["id"] for t in r["terminated"]] == ["leak1"] and "orphan" in r["terminated"][0]["why"]
    assert [x["id"] for x in r["remaining"]] == ["m1"] and r["remaining"][0]["why"] == "in use by lease L1"
    assert p.terminated == ["leak1"] and "m1" in p.account and r["listed"]
    assert p.listings == 2                            # listed, terminated, listed again to confirm
    assert b.billing_view()["orphans"] == []


async def test_warm_machine_after_the_last_lease_is_terminated_now_only_when_asked(tmp_path):
    p = Cloud()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["vast:0"], agent="film-a"))
    b.lease_granted(lease(2, ["vast:1"], agent="film-b"))
    await settle(b)
    b.lease_ended(lease(1, ["vast:0"], agent="film-a"))
    b.lease_ended(lease(2, ["vast:1"], agent="film-b"))
    r = await b.sweep()                               # no idle_now: keep-warm stands
    assert not r["terminated"] and {x["id"] for x in r["remaining"]} == {"m1", "m2"}
    assert all("kept warm" in x["why"] for x in r["remaining"])
    r = await b.sweep(owners=["u/film-a"])            # only film-a's machine (another film's stays warm)
    assert [t["id"] for t in r["terminated"]] == ["m1"] and r["terminated"][0]["usd_per_hour"] == 0.42
    assert "m2" in b.machines and p.terminated == ["m1"]
    r = await b.sweep(idle_now=True)                  # nothing runs: every idle machine goes now
    assert [t["id"] for t in r["terminated"]] == ["m2"] and not r["remaining"] and not b.machines
    assert b.spent > 0                                # its money is counted


async def test_a_terminate_that_fails_stays_billing_and_is_retried_until_it_works(tmp_path):
    p = Cloud()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["vast:0"]))
    await settle(b)
    b.lease_ended(lease(1, ["vast:0"]))
    p.refuse.add("m1")
    r = await b.sweep(idle_now=True)
    assert not r["terminated"]
    left = r["remaining"][0]
    assert left["id"] == "m1" and "tried again" in left["why"] and left["usd_per_hour"] == 0.42
    v = b.billing_view()
    assert v["unterminated"][0]["id"] == "m1" and v["unterminated"][0]["gpu_name"] == "RTX 4090"
    assert v["usd_per_hour"] == 0.42 and v["orphans"] == []      # known: not reported as an orphan too
    # it survives a coordinator restart (state file) with what it was
    b2 = backend(tmp_path, p)
    assert b2.zombies == {"m1"} and b2.gone["m1"]["usd_per_hour"] == 0.42
    p.refuse.clear()
    r = await b2.sweep()
    assert [t["id"] for t in r["terminated"]] == ["m1"] and not r["remaining"]
    assert b2.billing_view()["unterminated"] == [] and "m1" not in p.account


async def test_a_machine_the_provider_still_lists_after_its_terminate_is_not_called_gone(tmp_path):
    p = Cloud()
    b = backend(tmp_path, p)
    p.account["leak1"] = "gc-vast-L3"
    p.sticky.add("leak1")
    r = await b.sweep()
    assert not r["terminated"] and r["remaining"][0]["id"] == "leak1" and "leak1" in b.zombies
    p.sticky.clear()
    await b.tick()                                    # zombies are retried every tick
    assert "leak1" not in b.zombies and "leak1" not in p.account


async def test_sweep_during_a_create_never_terminates_the_new_machine(tmp_path):
    """the create is in flight (the provider has the machine, gpulake has no id for it yet): orphans wait"""
    p = Cloud()
    b = backend(tmp_path, p)
    p.create_gate = asyncio.Event()
    p.account["leak1"] = "gc-vast-L3"
    b.lease_granted(lease(5, ["vast:0"]))
    await asyncio.sleep(0)
    assert p.created == ["m1"] and "pending-L5" in b.machines
    r = await b.sweep(idle_now=True)
    assert p.terminated == [] and not r["terminated"]
    whys = {x["id"]: x["why"] for x in r["remaining"]}
    assert "being created" in whys["m1"] and "being created" in whys["pending-L5"]
    p.create_gate.set()
    await settle(b)
    r = await b.sweep(idle_now=True)
    assert p.terminated == ["leak1"] and b.machines["m1"].lease == 5


async def test_a_lease_granted_while_a_sweep_lists_gets_a_new_machine_not_the_terminated_one(tmp_path):
    p = Cloud()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["vast:0"]))
    await settle(b)
    b.lease_ended(lease(1, ["vast:0"]))               # m1 warm
    p.list_gate = asyncio.Event()
    sw = asyncio.get_running_loop().create_task(b.sweep(idle_now=True))
    await asyncio.sleep(0.05)                         # m1 given up; the sweep waits for the listing
    assert "m1" not in b.machines
    b.lease_granted(lease(2, ["vast:0"]))             # same agent, same slot: m1 is not reused (it is going)
    await asyncio.sleep(0.05)
    p.list_gate.set()
    r = await sw
    await settle(b)
    assert [t["id"] for t in r["terminated"]] == ["m1"]
    assert b.machines["m2"].lease == 2 and "m2" not in p.terminated and "m2" in p.account


async def test_admin_billing_report_and_sweep_with_left_over_containers(tmp_path):
    prov = Cloud(cost=3.0)
    c, b, _, local = mixed(tmp_path, prov=prov)
    p = P("film-f1", user="studio", container="sb1")
    v = c.request(p, 1, 0.5, image="h3-video")
    assert v["backend"] == "cloud"
    await boot(b)
    # a local job container whose job ended long ago but still runs (a stop that failed), and a live one
    for jid, state in ((41, "done"), (42, "running")):
        c.store.x("INSERT INTO jobs (id, lease_id, user, agent, argv, cwd, state, created, ended, detach) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?)", jid, int(v["lease_id"][1:]), "studio", "film-f1", '["x"]', "/w",
                  state, c.clock() - 600, c.clock() - 300 if state == "done" else None, 1)
        local.running[jid] = f"gc-j{jid}"
    removed = []

    async def remove(name):
        removed.append(name)
        local.running.pop(int(name.rsplit("j", 1)[1]), None)
    local.remove = remove
    prov.account["leak9"] = "gc-cloud-L99"
    cl = TestClient(TestServer(api.admin_app(c)))
    await cl.start_server()
    try:
        r = await (await cl.get("/admin/billing?list=1")).json()
        cb = next(x for x in r["backends"] if x["backend"] == "cloud")
        assert cb["machines"][0]["lease"] == v["lease_id"] and cb["orphans"] == [{"id": "leak9"}]
        assert r["usd_per_hour"] == 3.0 and r["leases"][0]["agent"] == "studio/film-f1"
        cont = {x["job_id"]: x for x in r["containers"]}
        assert cont["J41"]["left_over"] and not cont["J42"]["left_over"] and cont["J41"]["agent"] == "studio/film-f1"
        r = await cl.post("/admin/billing/sweep", json={"owners": "nope"})
        assert r.status == 400
        r = await (await cl.post("/admin/billing/sweep", json={"idle_now": True})).json()
        assert [t["id"] for t in r["terminated"]] == ["leak9"] and r["removed_containers"] == ["gc-j41"]
        assert [x["id"] for x in r["remaining"]] == ["m1"] and "lease" in r["remaining"][0]["why"]
        assert removed == ["gc-j41"] and r["billing"]["usd_per_hour"] == 3.0
    finally:
        await cl.close()


def test_gpuctl_billing(monkeypatch, tmp_path, capsys):
    sent = []
    rep = {"usd_per_hour": 0.42, "backends": [{"backend": "vast", "provider": "vast", "billed": True,
                                               "usd_per_hour": 0.42, "listed_at": 1.7e9, "list_error": None,
                                               "machines": [{"id": "m1", "state": "warm", "lease": None,
                                                             "warm_until": 1.7e9 + 600, "usd_per_hour": 0.42,
                                                             "gpu_name": "RTX 4090", "owner": "studio/film-f1"}],
                                               "unterminated": [{"id": "m0", "usd_per_hour": 0.3}],
                                               "orphans": [{"id": "leak"}]}],
           "containers": [{"container": "gc-j4", "job_id": "J4", "state": "done", "agent": "a", "running": True,
                           "left_over": True}]}

    def call(sock, m, path, body=None, timeout=60):
        sent.append((m, path, body))
        return rep if m == "GET" else {"terminated": [{"backend": "vast", "id": "leak", "why": "orphan"}],
                                       "remaining": [], "removed_containers": [], "errors": [], "billing": rep}
    monkeypatch.setattr(gpuctl, "call", call)
    monkeypatch.setattr(gpuctl, "load_config", lambda p: {"server": {"admin_socket": "s", "db": str(tmp_path / "d")}})
    gpuctl.main(["billing", "--list"])
    out = capsys.readouterr().out
    assert sent[-1] == ("GET", "/admin/billing?list=1", None)
    assert "$0.42/h" in out and "UNTERMINATED" in out and "ORPHAN" in out and "LEFT OVER" in out
    gpuctl.main(["billing", "--sweep", "--idle-now"])
    assert sent[-1] == ("POST", "/admin/billing/sweep", {"idle_now": True, "owners": []})
    assert "terminated vast/leak (orphan)" in capsys.readouterr().out


async def test_the_download_charge_goes_to_the_lease_the_machine_was_rented_for(tmp_path):
    class Vast(Cloud):
        async def create(self, *a, **kw):
            return *(await super().create(*a, **kw)), 0.156
    b = backend(tmp_path, Vast())
    first = lease(1, ["vast:0"])
    assert b.lease_once(first) is None
    b.lease_granted(first)
    await settle(b)
    assert b.lease_once(first) == 0.156
    b.lease_ended(first)
    b.lease_granted(lease(2, ["vast:0"]))              # the warm machine, reused: nothing is downloaded again
    await settle(b)
    assert b.lease_once(lease(2, ["vast:0"])) is None and b.lease_once(first) == 0.156


async def test_a_lease_that_is_done_gives_its_machine_back_at_once_and_one_machine_goes_when_asked(tmp_path):
    p = Cloud()
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["vast:0"], agent="film-a"))
    b.lease_granted(lease(2, ["vast:1"], agent="film-a"))
    await settle(b)
    b.lease_ended(dict(lease(1, ["vast:0"], agent="film-a"), give_back=True))      # no keep-warm
    assert set(b.machines) == {"m2"}
    await asyncio.gather(*b._terminating)
    assert p.terminated == ["m1"]
    assert not (await b.sweep(machines=["m2"]))["terminated"]                      # a leased one is never touched
    b.lease_ended(lease(2, ["vast:1"], agent="film-a"))
    r = await b.sweep(machines=["m2"])
    assert [t["id"] for t in r["terminated"]] == ["m2"] and r["terminated"][0]["why"] == "turned off by the user"


async def test_what_a_machine_costs_while_it_waits_is_counted_for_its_owner(tmp_path):
    p = Cloud(cost=3.6)
    b = backend(tmp_path, p)
    b.lease_granted(lease(1, ["vast:0"], agent="film-a"))
    await settle(b)
    assert b.billing_view()["idle_usd"] == {}
    b.lease_ended(lease(1, ["vast:0"], agent="film-a"))
    b.machines["m1"].idle_since -= 100
    assert abs(b.billing_view()["idle_usd"]["u/film-a"] - 0.1) < 0.002             # while it waits
    b.lease_granted(lease(2, ["vast:0"], agent="film-a"))                          # used again: counted, once
    assert abs(b.idle_usd["u/film-a"] - 0.1) < 0.002
    b.lease_ended(lease(2, ["vast:0"], agent="film-a"))
    b.machines["m1"].idle_since -= 100
    await b.sweep(idle_now=True)
    assert abs(b.idle_usd["u/film-a"] - 0.2) < 0.004
    b._save()
    assert abs(backend(tmp_path, p).idle_usd["u/film-a"] - 0.2) < 0.004            # and after a restart
