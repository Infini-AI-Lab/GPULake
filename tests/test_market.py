"""Several GPU types behind one rented backend: what is on offer, a lease's own choice among them, and types that are
sold out (nothing is broken: the other types are still rented, and the lease waits or is told so). Fake providers."""
import asyncio
import time

import pytest
from test_core import P
from test_film import ImageProvider, boot, mixed

from gpulake import market, remote, spend
from gpulake.config import parse_images
from gpulake.runner import MachineUnavailable, RunnerError

T3 = ["RTX 5090", "RTX 4090", "L40S"]


class Market(ImageProvider):
    """a marketplace with a price per type (None: sold out)"""
    offers_exact = True

    def __init__(self, **price):
        super().__init__()
        self.usd = {k.replace("_", " "): v for k, v in price.items()}
        self.looks, self.rented, self.fail = 0, {}, None

    async def offers(self, gpus, opts=None):
        self.looks += 1
        if self.fail:
            raise RunnerError(self.fail)
        return [{"gpu_type": t, "available": p is not None, "usd_per_hour": p, "count": 3 if p else 0}
                for t, p in self.usd.items()]

    async def create(self, name, gpus, image, pubkey, pull_auth=None, opts=None):
        types = (opts or {}).get("gpu_type") or list(self.usd)
        have = [t for t in types if self.usd[t] is not None]
        if not have:
            raise remote.NoCapacity(f"no offer of {types}", types)
        t = have[0] if (opts or {}).get("gpu_type") else min(have, key=self.usd.get)
        mid, _ = await super().create(name, gpus, image, pubkey, pull_auth, opts)
        self.rented[mid] = t
        return mid, self.usd[t]


def market_pool(tmp_path, prov, **kw):
    return mixed(tmp_path, prov, over={"pool": {"initial": ["cloud:0"]}}, gpu_type=list(prov.usd), **kw)


def test_names_of_the_same_card_match_and_an_exact_name_wins():
    assert market.norm("NVIDIA GeForce RTX 5090") == market.norm("RTX-5090") == market.norm("RTX_5090") == "rtx5090"
    assert market.choose(["L40S", "L40"], "L40") == ["L40"] and market.choose(["L40S"], "l40") == ["L40S"]
    assert market.choose(T3, "4090, RTX 5090") == ["RTX 4090", "RTX 5090"]          # the lease's order, not the config's
    assert market.choose(T3, "8.9") == ["RTX 4090", "L40S"] and market.choose(T3, "sm_120") == ["RTX 5090"]
    assert market.choose(T3, "H100") == [] and market.choose(T3, None) == T3
    assert market.ram_need({24: 96}, 24) == 96 and market.ram_need({24: 96}, 32) == 0 and market.ram_need(64, 32) == 64


async def test_a_lease_gets_any_of_the_configured_types_and_the_machine_says_which(tmp_path):
    """it used to match only the first type of the list, and the choice never reached the provider"""
    c, b, prov, _ = market_pool(tmp_path, Market(RTX_5090=0.7, RTX_4090=0.4, L40S=0.9))
    v = c.request(P("a"), 1, 0.5, "x", gpu_type="L40S,RTX 5090", image="flux")
    if v["state"] == "queued":
        await boot_market(b, c)
    await boot(b)
    m = next(iter(b.machines.values()))
    assert prov.created[-1]["opts"]["gpu_type"] == ["L40S", "RTX 5090"] and m.gpu_type == "L40S"
    c._price(c.store.lease(int(v["lease_id"][1:])))
    v = c.lease_view(c.store.lease(int(v["lease_id"][1:])))
    assert v["state"] == "granted" and v["usd_per_hour"] == 0.9
    # nobody chose: the best price
    c.release(P("a"), v["lease_id"])
    v = c.request(P("b"), 1, 0.5, "x", image="flux")
    await boot(b)
    assert "gpu_type" not in prov.created[-1]["opts"] and next(iter(b.machines.values())).gpu_type == "RTX 4090"


async def boot_market(b, c):
    for t in list(b._looking.values()):
        await t
    for _ in range(5):
        await asyncio.sleep(0)


async def test_a_warm_machine_of_another_type_is_not_what_was_asked_for(tmp_path):
    c, b, prov, _ = market_pool(tmp_path, Market(RTX_5090=0.7, RTX_4090=0.4))
    a = P("a")
    await c.look(a, 1, None, None, "flux")
    v = c.request(a, 1, 0.5, "x", gpu_type="RTX 4090", image="flux")
    await boot(b)
    c.release(a, v["lease_id"])
    v = c.request(a, 1, 0.5, "x", gpu_type="RTX 4090", image="flux")
    await boot(b)
    assert prov.n == 1                                       # the same card: the warm machine is reused
    c.release(a, v["lease_id"])
    c.request(a, 1, 0.5, "x", gpu_type="RTX 5090", image="flux")
    await boot(b)
    assert prov.n == 2 and next(iter(b.machines.values())).gpu_type == "RTX 5090" and "m1" in prov.terminated


async def test_a_sold_out_type_waits_in_the_queue_and_holds_nobody_up(tmp_path):
    prov = Market(RTX_5090=None, RTX_4090=0.4)
    c, b, prov, _ = market_pool(tmp_path, prov)
    await c.look(P("a"), 1, None, None, "flux")
    v = c.request(P("a"), 1, 0.5, "x", gpu_type="RTX 5090", image="flux")
    assert v["state"] == "queued" and prov.n == 0 and b.failures == 0
    why = " ".join(c._why_waiting(c.store.lease(int(v["lease_id"][1:]))))
    assert "no RTX 5090 to rent right now" in why and "on offer instead: RTX 4090 $0.40/h" in why
    w = c.request(P("b"), 1, 0.5, "x", gpu_type="RTX 4090", image="flux")
    await boot(b)
    assert c.lease_view(c.store.lease(int(w["lease_id"][1:])))["state"] == "granted"
    # a 5090 comes on offer: seen within market_every, without anyone asking again
    c.release(P("b"), w["lease_id"])
    prov.usd["RTX 5090"] = 0.7
    for k, (t, rows, e) in list(b.market.items()):
        b.market[k] = (t - 61, rows, e)
    c.schedule()
    await asyncio.sleep(0)
    await boot_market(b, c)
    await boot(b)
    assert c.lease_view(c.store.lease(int(v["lease_id"][1:])))["state"] == "granted"


async def test_no_capacity_is_not_a_failure_of_the_backend(tmp_path):
    """no offer used to shut the whole source for 5, 10, 20, 40, 60 min"""
    prov = Market(RTX_5090=None, RTX_4090=0.4)
    prov.offers_exact = False                                # a provider that only knows when asked (RunPod, Modal)
    c, b, prov, _ = market_pool(tmp_path, prov)
    v = c.request(P("a"), 1, 0.5, "x", gpu_type="RTX 5090", image="flux")
    l = c.store.lease(int(v["lease_id"][1:]))
    with pytest.raises(MachineUnavailable, match="^no capacity: no offer of"):
        await next(iter(b._ready.values()))
    assert b.failures == 0 and b.allocatable() and "RTX 5090" in b.health()["no_capacity"]
    assert not b.rentable(l, "cloud:0") and b.rentable(dict(l, want_gpu_type="RTX 4090"), "cloud:0")
    until = [b.out["RTX 5090"][0] - time.time()]
    for _ in range(4):
        b.record_out(["RTX 5090"], "again")
        until.append(b.out["RTX 5090"][0] - time.time())
    assert 55 < until[0] <= 60 and 295 < until[-1] <= 300    # a short wait, at most 5 min
    c.release(P("a"), v["lease_id"])
    w = c.request(P("a"), 1, 0.5, "x", image="flux")         # any type: the one sold out is left out
    await boot(b)
    assert c.lease_view(c.store.lease(int(w["lease_id"][1:])))["state"] == "granted"
    assert prov.created[-1]["opts"]["gpu_type"] == ["RTX 4090"]


async def test_offers_lists_every_type_with_its_price_now_and_estimates_use_them(tmp_path):
    prov = Market(RTX_5090=0.7, RTX_4090=0.4, L40S=None)
    c, b, prov, _ = market_pool(tmp_path, prov, max_price_per_hour=2.0)
    assert b.rate_estimate(1) == (2.0, "estimate")           # nothing read yet: the most it may cost
    v = await c.offers(P("a"), image="flux")
    assert [(r["gpu_type"], r["available"], r["usd_per_hour"]) for r in v["offers"]] == \
        [("RTX 4090", True, 0.4), ("RTX 5090", True, 0.7), ("L40S", False, None)]
    assert all(r["backend"] == "cloud" and r["rented"] for r in v["offers"])
    assert b.rate_estimate(1, None, "flux") == (0.5, "estimate") and b.rate_estimate(1, "RTX 5090", "flux")[0] == 0.875
    await c.offers(P("a"), image="flux")
    assert prov.looks == 1                                   # one reading serves everybody for a minute
    prov.fail = "HTTP 500"
    b.market.clear()
    v = await c.offers(P("a"), image="flux")                 # unreadable: said so, and nothing is held back by it
    assert {r["available"] for r in v["offers"]} == {None} and "could not be read" in v["offers"][0]["note"]
    assert b.rentable({"id": 9, "user": "u", "agent": "a", "gpus": 1, "image": "flux"}, "cloud:0")
    assert b.failures == 0


async def test_a_type_nobody_offers_is_refused_with_the_ones_there_are(tmp_path):
    c, b, prov, _ = market_pool(tmp_path, Market(RTX_5090=0.7, RTX_4090=0.4))
    v = c.request(P("a"), 1, 0.5, "x", gpu_type="H200", image="flux")
    assert v["state"] == "denied" and "GPU types here: RTX 5090, RTX 4090" in v["reason"]


def vast(gpu_type, offers, **cfg):
    v = remote.Vast.__new__(remote.Vast)
    v.cfg = {"_name": "vast", "_key": "/k", "gpu_type": gpu_type} | cfg
    v.asked = []

    async def req(method, url, body=None, ok=None):
        if url.endswith("/bundles/"):
            v.q = body
            return 200, {"offers": [o for o in offers if o["gpu_name"] in body["gpu_name"]["in"]]}
        if "/asks/" in url:
            v.asked.append(int(url.split("/")[-2]))
            v.body = body
            return 200, {"success": True, "new_contract": 5}
        return 200, {}
    v.req = req
    return v


def off(i, name, usd, vram=24564, ram=128000, **kw):
    return {"id": i, "gpu_name": name, "dph_total": usd, "gpu_ram": vram, "cpu_ram": ram, "compute_cap": 890,
            "inet_down": 3000, "reliability2": 0.99, "geolocation": "Texas, US"} | kw


async def test_vast_rents_the_leases_choice_first_and_the_best_price_without_one():
    o = [off(1, "RTX 4090", 0.40), off(2, "RTX 5090", 0.70, 32607), off(3, "RTX 4090", 0.30, ram=62000)]
    v = vast(["RTX 5090", "RTX 4090"], o)
    need = {"min_vram_gb": 24, "min_ram_gb": {24.0: 96.0}}
    await v.create("n", 1, "img:1", "k", opts=dict(need))
    assert v.asked == [1] and v.rented == {"5": "RTX 4090"}  # not 3: a 24 GB card needs 96 GB of host memory
    await v.create("n", 1, "img:1", "k", opts=dict(need, gpu_type=["RTX 5090", "RTX 4090"]))
    assert v.asked == [1, 2] and v.q["gpu_ram"] == {"gte": 24000}
    rows = {r["gpu_type"]: r for r in await vast(["RTX 5090", "RTX 4090", "L40S"], o).offers(1, need)}
    assert rows["RTX 4090"]["count"] == 1 and rows["RTX 4090"]["usd_per_hour"] == 0.40
    assert rows["RTX 5090"]["vram_gb"] == 32 and rows["RTX 5090"]["compute_capability"] == "8.9"
    assert rows["L40S"]["available"] is False and rows["L40S"]["count"] == 0


async def test_runpod_offers_say_price_stock_and_what_does_not_fit():
    rp = remote.RunPod.__new__(remote.RunPod)
    rp.cfg = {"_name": "runpod", "cloud_type": ["COMMUNITY", "SECURE"], "max_price_per_hour": 1.0,
              "gpu_type": ["NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 4090", "NVIDIA L40S", "NVIDIA A2", "nope"]}

    async def gql(q):
        assert "gpuCount: 1" in q
        t = [("NVIDIA GeForce RTX 5090", 32, 1.39, .69, "Low"), ("NVIDIA GeForce RTX 4090", 24, .89, .34, None),
             ("NVIDIA L40S", 48, 1.9, 1.2, "High"), ("NVIDIA A2", 16, .2, .1, "High")]
        return {"gpuTypes": [{"id": i, "memoryInGb": m, "securePrice": s, "communityPrice": c,
                              "lowestPrice": {"stockStatus": k}} for i, m, s, c, k in t]}
    rp._gql = gql
    r = {x["gpu_type"].split()[-1]: x for x in await rp.offers(1, {"min_vram_gb": 24})}
    assert r["5090"]["available"] and r["5090"]["usd_per_hour"] == 0.69 and r["5090"]["note"] == "stock: Low"
    assert not r["4090"]["available"] and "above the price limit" in r["L40S"]["note"]
    assert "too small" in r["A2"]["note"] and "no GPU type" in r["nope"]["note"]


async def test_vast_machines_do_not_start_tmux_at_login():
    """Vast's .bashrc opened tmux instead of running our command: a paid machine looked unreachable for 15 min"""
    for cfg in ({}, {"start_sshd": True}):
        v = vast(["RTX 4090"], [off(1, "RTX 4090", 0.40)], **cfg)
        await v.create("n", 1, "img:1", "ssh-ed25519 K")
        assert v.body["onstart"].startswith('touch "$HOME/.no_auto_tmux" /root/.no_auto_tmux')
        assert ("sshd" in v.body["onstart"]) == bool(cfg)


# ---- a machine's one-time charge (Vast.ai: the download) belongs to the lease it was rented for, once
def test_a_download_charge_counts_once_when_the_lease_is_granted():
    l = {"usd_per_hour": 1.0, "usd_once": 0.15, "granted": 1000.0, "ended": 4600.0, "hours": 2, "state": "released"}
    assert spend.cost(l, 0, 10000, 10000) == pytest.approx(1.15)
    assert spend.cost(l, 2800, 10000, 10000) == pytest.approx(0.5)      # a window that began later: not again
    assert spend.cost(dict(l, usd_once=None), 0, 10000, 10000) == pytest.approx(1.0)


# ---- computers that do not work are left early and not rented again (the film of 2026-12-28)
def test_ram_need_of_large_cards():
    need = {32: 96, 200: 64}
    assert [market.ram_need(need, v) for v in (24, 32, 48, 80)] == [96, 96, 64, 64]


async def test_vast_does_not_rent_an_avoided_computer():
    o = [off(1, "RTX 4090", 0.30, machine_id=11), off(2, "RTX 4090", 0.40, machine_id=22)]
    v = vast(["RTX 4090"], o)
    await v.create("n", 1, "img:1", "k", opts={"avoid_hosts": ["11"], "min_cuda": 13.0})
    assert v.asked == [2] and v.hosts == {"5": "22"} and v.q["cuda_max_good"] == {"gte": 13.0}


def pod(tmp_path, monkeypatch, image=None):
    b = remote.PodBackend.__new__(remote.PodBackend)
    b.cfg, b.owned, b.name = {"provider": "vast"}, False, "vast"
    b.images = {"h3": image or {}}
    b.avoid, b.avoid_for, b.market, b.gpu_static, b.machines = {}, 3600, {}, {}, {}
    b.boot_timeout, b.login_timeout, b.login_retry_key, b.boot_poll = 60, .05, .02, .01
    b.pubkey, b._transport = "K", {}
    b._save = lambda: None
    return b


class Says(remote.Transport):
    def __init__(self, rc, out="", err=""):
        self.r = rc, out, err

    async def run(self, cmd, **kw):
        return self.r


async def test_a_refused_login_is_given_up_in_minutes_after_the_key_was_sent_again(tmp_path, monkeypatch):
    b = pod(tmp_path, monkeypatch)
    sent = []

    class P:
        async def status(self, mid):
            return {"state": "running", "detail": "", "transport": Says(255, "", "root@h: Permission denied (publickey).")}

        async def add_key(self, mid, key):
            sent.append(key)

    b.provider = P()
    m = remote.Machine(id="7", slots=[], owner="u/a", image="i", lease=1)
    with pytest.raises(RunnerError, match="refused our login"):
        await b._wait_running(m)
    assert sent


async def test_too_little_memory_or_an_old_driver_is_found_before_the_download(tmp_path, monkeypatch):
    b = pod(tmp_path, monkeypatch, {"min_ram_gb": {32: 96, 200: 64}, "min_cuda": 13.0})
    m = remote.Machine(id="7", slots=[], owner="u/a", image="i", lease=1, image_name="h3", gpu_type="RTX 5090")
    gb = 10**9
    with pytest.raises(RunnerError, match="may use 48 GB of memory, this image needs 96"):
        await b._ram_check(m, Says(0, f"ram {256 * gb}\nram {48 * gb}\n"))       # the container's own limit counts
    await b._ram_check(m, Says(0, f"ram {128 * gb}\nram max\n"))
    with pytest.raises(RunnerError, match=r"too old \(CUDA 12.2, this image needs 13.0"):
        await b._cuda_check(m, Says(0, "cuInit 0 0 1 0 12020\n"))
    await b._cuda_check(m, Says(0, "cuInit 0 0 1 0 13000\n"))


def test_a_machine_its_user_calls_bad_is_not_kept_and_its_computer_avoided(tmp_path, monkeypatch):
    b = pod(tmp_path, monkeypatch)
    b.machines["7"] = m = remote.Machine(id="7", slots=[], owner="u/a", image="i", lease=3, state="ready", host="11")
    assert b.machine_bad({"id": 3}, "too slow") and m.state == "failed"
    assert b._opts("h3")["avoid_hosts"] == ["11"]
    assert not b.machine_bad({"id": 4}, "x")


def test_one_bad_computer_does_not_make_the_next_one_wait(tmp_path, monkeypatch):
    b = pod(tmp_path, monkeypatch)
    b.failures, b._last_kind, b.fail_cooldown, b.max_fail_cooldown, b.lost_cooldown = 0, "start", 300, 3600, 60
    b.record_failure("old driver", host=True)
    b.record_failure("refused", host=True)
    assert b.cooldown() == 0
    b.record_failure("refused", host=True)          # three in a row: something else is wrong
    assert b.cooldown() > 0


def test_an_agent_reads_why_its_machines_failed_and_no_other_agents(tmp_path, monkeypatch):
    from gpulake.backends import Backends
    b = pod(tmp_path, monkeypatch)
    b.troubles = []
    b.avoid["11"] = (time.time() + 99, "x")
    b.trouble(remote.Machine(id="7", slots=[], owner="u/a", image="i", lease=1, host="11", gpu_type="RTX 4090"), 1, "refused our login")
    b.trouble(remote.Machine(id="8", slots=[], owner="u/b", image="i", lease=2), 2, "secret of b")
    bs = Backends.__new__(Backends)
    bs.remotes = [b]
    (e,) = bs.machine_errors("u/a")
    assert e["error"] == "refused our login" and e["avoided"] and e["lease_id"] == "L1" and "owner" not in e


# ------------------------------------------------------------------ a small job's own cards, and a computer it cannot use
SMALL = {"image": "example/tools:1", "min_vram_gb": 6, "more_gpu_types": ["RTX 3060", "RTX 4090"]}


async def test_an_image_may_also_be_run_on_cards_the_other_images_are_not(tmp_path):
    prov = Market(RTX_5090=None, RTX_4090=0.4, RTX_3060=0.07)
    c, b, prov, _ = mixed(tmp_path, prov, over={"pool": {"initial": ["cloud:0"]}}, gpu_type=["RTX 5090", "RTX 4090"],
                          images=parse_images({"flux": "example/flux:1", "tools": SMALL}, "t"))
    assert b.types_of("flux") == ["RTX 5090", "RTX 4090"] and b.types_of("tools") == ["RTX 3060", "RTX 5090", "RTX 4090"]
    assert b._opts("tools")["any_gpu_type"] == b.types_of("tools") and "any_gpu_type" not in b._opts("flux")
    v = c.request(P("a"), 1, 0.5, "x", gpu_type="RTX 3060", image="flux")
    assert v["state"] == "denied"                                            # a model server never gets the small card
    await c.look(P("a"), 1, None, None, "tools")
    v = c.request(P("a"), 1, 0.5, "x", gpu_type="RTX 3060", image="tools")   # but the small job may ask for it
    await boot(b)
    assert next(iter(b.machines.values())).gpu_type == "RTX 3060"
    c.release(P("a"), v["lease_id"])


async def test_vast_takes_the_best_price_among_the_images_own_cards_too():
    o = [off(1, "RTX 4090", 0.40), off(2, "RTX 3060", 0.07, 12288)]
    v = vast(["RTX 5090", "RTX 4090"], o)
    await v.create("n", 1, "img:1", "k", opts={"min_vram_gb": 6})
    await v.create("n", 1, "img:1", "k", opts={"min_vram_gb": 6, "any_gpu_type": ["RTX 3060", "RTX 5090", "RTX 4090"]})
    assert v.asked == [1, 2]


@pytest.mark.parametrize("bad", ["RTX 3060", [""], [3060]])
def test_more_gpu_types_is_a_list_of_names(bad):
    with pytest.raises(SystemExit, match="more_gpu_types"):
        parse_images({"tools": dict(SMALL, more_gpu_types=bad)}, "t")


async def test_an_image_may_give_up_a_machine_that_does_not_come_up_sooner(tmp_path, monkeypatch):
    b = pod(tmp_path, monkeypatch)
    b.images = parse_images({"tools": dict(SMALL, boot_timeout="6m"), "flux": "example/flux:1"}, "t")
    b.boot_timeout = 900

    def machine(image):
        return remote.Machine(id="7", slots=[], owner="u/a", image="i", lease=1, image_name=image)

    assert [b.boot_limit(machine(i)) for i in ("tools", "flux", "")] == [360, 900, 900]
    b.boot_timeout = 120                                                     # never longer than the backend's
    assert b.boot_limit(machine("tools")) == 120
    b.boot_timeout, b.images["tools"]["boot_timeout"] = 900, .05

    class Loading:
        async def status(self, mid):
            return {"state": "starting", "detail": "loading"}

    b.provider = Loading()
    with pytest.raises(RunnerError, match="not reachable.*loading"):
        await b._wait_running(machine("tools"))


@pytest.mark.parametrize("bad", ["soon", 0, [6]])
def test_an_images_boot_timeout_is_a_time(bad):
    with pytest.raises(SystemExit, match="boot_timeout"):
        parse_images({"tools": dict(SMALL, boot_timeout=bad)}, "t")


@pytest.mark.parametrize("room,asked", [(35, 35), (500, 80), (None, 80)])
async def test_vast_small_disk_is_enough_for_an_image_that_can_stream(room, asked):
    """min_disk_gb: hosts with less room than disk_gb are searched too, and are asked for what they have"""
    seen = {}
    v = remote.Vast.__new__(remote.Vast)
    v.cfg = {"_name": "vast", "_key": "/k", "gpu_type": "RTX 4090"}

    async def req(method, url, body=None, ok=None):
        if url.endswith("/bundles/"):
            seen["q"] = body
            return 200, {"offers": [{"id": 8, "dph_total": 0.42, "inet_down": 3000, "reliability2": 0.99,
                                     **({"disk_space": room} if room else {})}]}
        if "/asks/" in url:
            seen["body"] = body
            return 200, {"success": True, "new_contract": 555}
        return 200, {}
    v.req = req
    await v.create("gl-L2", 1, "img:1", "ssh-ed25519 K", opts={"disk_gb": 80, "min_disk_gb": 20})
    assert seen["q"]["disk_space"] == {"gte": 20} and seen["body"]["disk"] == asked
