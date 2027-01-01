"""Backends of equal `priority` compete by price; without priorities pool order decides, as before. Fake providers."""
import asyncio

from test_core import Clock, P
from test_film import FLUX, boot
from test_market import Market

from gpulake import remote
from gpulake.backends import Backends
from gpulake.config import DEFAULTS, deep_merge
from gpulake.coordinator import Coordinator
from gpulake.inventory import FakeInventory
from gpulake.runner import FakeRunner
from gpulake.store import Store


class Slow(Market):
    """its price list comes when the test says so"""

    def __init__(self, **price):
        super().__init__(**price)
        self.gate = asyncio.Event()

    async def offers(self, gpus, opts=None):
        await self.gate.wait()
        return await super().offers(gpus, opts)


def pool(tmp_path, a, b, pa=100, pb=100, local=None, **kw):
    """backends "aa" and "bb" (in this pool order) with one slot each"""
    bs = []
    for i, (name, prov, pr) in enumerate((("aa", a, pa), ("bb", b, pb))):
        c = {"slots": 1, "keep_warm": "10m", "provider": "fake", "images": {"flux": FLUX}, "gpu_type": list(prov.usd)} | kw
        if pr is not None:
            c["priority"] = pr
        bs.append(remote.PodBackend(name, c, 1000 * (i + 1), str(tmp_path), str(tmp_path), "gc",
                                    on_exit=lambda *a: None, provider=prov))
    cfg = deep_merge(DEFAULTS, {"pool": {"initial": ([0] if local else []) + ["aa:0", "bb:0"], "settle": "0s"},
                                "policy": {"claim_deadline": 0}, "local": dict(local or {}, images={"flux": FLUX}),
                                "backends": {x.name: x.cfg for x in bs},
                                "server": {"db": str(tmp_path / "c.db"), "log_dir": str(tmp_path)}})
    be = Backends(FakeInventory(1 if local else 0), FakeRunner(), bs)
    c = Coordinator(cfg, Store(cfg["server"]["db"]), be, be, Clock())
    for x in bs:
        x.on_exit = c.on_job_exit
    return c, bs


async def ask(c, who="a", wait=True, **kw):
    lid = int(c.request(P(who), 1, 0.5, "x", image="flux", **kw)["lease_id"][1:])
    for _ in range(20 if wait else 5):
        await asyncio.sleep(0)
    return c.lease_view(c.store.lease(lid))


async def test_the_cheapest_backend_is_taken_and_the_lease_says_what_was_compared(tmp_path):
    c, bs = pool(tmp_path, Market(RTX_5090=0.79), Market(RTX_5090=0.70, RTX_4090=0.9))
    v = await ask(c)
    assert v["state"] == "granted" and v["backend"] == "bb"
    assert [(x["backend"], x["gpu_type"], x["usd_per_hour"]) for x in v["compared"]] == \
        [("bb", "RTX 5090", 0.70), ("aa", "RTX 5090", 0.79)]
    assert (await ask(c, "b"))["backend"] == "aa"          # the cheap one is full: the next
    for b in bs:
        await boot(b)


async def test_priority_goes_before_price_and_without_priorities_pool_order_decides(tmp_path):
    for i, (pa, pb) in enumerate(((10, 100), (None, None))):
        d = tmp_path / str(i)
        d.mkdir()
        c, bs = pool(d, Market(RTX_5090=0.79), Market(RTX_5090=0.70), pa, pb)
        for b in bs:                                       # (as the API does before a request: both are read)
            await b.look("flux")
        assert (await ask(c))["backend"] == "aa"
        for b in bs:
            await boot(b)


async def test_the_first_to_answer_does_not_win_for_that_alone(tmp_path):
    slow = Slow(RTX_5090=0.5)
    c, bs = pool(tmp_path, Market(RTX_5090=0.79), slow)
    v = await ask(c)
    lid = int(v["lease_id"][1:])
    assert v["state"] == "queued" and "comparing the prices" in str(c._why_waiting(c.store.lease(lid)))
    slow.gate.set()
    for _ in range(20):
        await asyncio.sleep(0)
    assert c.lease_view(c.store.lease(lid))["backend"] == "bb"
    for b in bs:
        await boot(b)


async def test_a_later_priority_is_not_waited_for(tmp_path):
    c, bs = pool(tmp_path, Market(RTX_5090=0.79), Slow(RTX_5090=0.1), 10, 20)
    await bs[0].look("flux")
    assert (await ask(c))["backend"] == "aa"
    await boot(bs[0])


async def test_unreadable_and_sold_out_lists_do_not_stop_a_request(tmp_path):
    broken = Market(RTX_5090=0.2)
    broken.fail = "the service is down"
    c, bs = pool(tmp_path, broken, Market(RTX_5090=0.70))
    assert (await ask(c))["backend"] == "bb"               # a known price before an unknown one
    await boot(bs[1])
    d = tmp_path / "2"
    d.mkdir()
    c, bs = pool(d, Market(RTX_5090=None), Market(RTX_5090=2.0))
    assert (await ask(c))["backend"] == "bb"
    await boot(bs[1])


async def test_the_lease_s_own_order_of_cards_goes_before_price(tmp_path):
    c, bs = pool(tmp_path, Market(RTX_4090=0.4), Market(RTX_5090=0.9))
    assert (await ask(c, gpu_type="RTX 5090,RTX 4090"))["backend"] == "bb"
    await boot(bs[1])


async def test_a_warm_machine_and_own_gpus_go_first(tmp_path):
    c, bs = pool(tmp_path, Market(RTX_5090=0.79), Market(RTX_5090=0.70))
    v = await ask(c)
    await boot(bs[1])
    c.release(P("a"), v["lease_id"])
    await asyncio.sleep(0)
    bs[0].provider.usd["RTX 5090"] = 0.1                   # cheaper now, but the other is up
    bs[0].market.clear()
    v = await ask(c)
    assert v["backend"] == "bb" and "compared" not in v
    d = tmp_path / "2"
    d.mkdir()
    c, bs = pool(d, Market(RTX_5090=0.1), Market(RTX_5090=0.2), local={"priority": 100, "usd_per_gpu_hour": 0.5})
    assert (await ask(c))["backend"] == "local"


async def test_a_download_charge_counts(tmp_path):
    a = Market(RTX_5090=0.60)
    offers = a.offers

    async def dear(gpus, opts=None):
        return [dict(r, once_usd=0.5) for r in await offers(gpus, opts)]
    a.offers = dear
    c, bs = pool(tmp_path, a, Market(RTX_5090=0.70))
    assert (await ask(c))["backend"] == "bb"               # 0.60 + 0.5 / 2 h
    await boot(bs[1])
