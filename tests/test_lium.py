"""Lium: which nodes are rented, what a refusal means, and that a pod is really off. A fake API; nothing is rented."""
import asyncio
import json
import shlex
import time

import pytest

from gpulake import remote
from gpulake.runner import RunnerError


def node(id, price=.4, name="NVIDIA GeForce RTX 4090", **kw):
    s = {"gpu": {"details": [{"capacity": kw.pop("mb", 24564)}]}, "ram": {"total": kw.pop("ram", 128) * 2**20},
         "hard_disk": {"free": kw.pop("disk", 500) * 2**20}}
    return {"id": id, "machine_name": name, "price_per_gpu": price, "gpu_count": 1, "available_gpu_count": 1, "specs": s,
            "location": {"country_code": "US"}, "effective_download_speed_mbps": 900, "tier": "secure",
            "node_reliability_pct": 99.5, "max_cuda_version": 13.0} | kw


class Api:
    """answers by (method, path); a list is used up one by one"""

    def __init__(self, **cfg):
        self.p = p = remote.Lium.__new__(remote.Lium)
        p.cfg = {"_name": "lium", "_key": "/k", "gpu_type": ["RTX 5090", "RTX 4090"]} | cfg
        p.key, p._templates, p._extended = "sekret", {}, {}
        self.nodes, self.answers, self.calls = [], {}, []
        p.req = self.req

    async def req(self, method, url, body=None, ok=(200, 201, 202, 204), headers=None):
        path = url.split("/api", 1)[1].split("?")[0]
        self.calls.append((method, path, body, headers))
        a = self.answers.get((method, path))
        if isinstance(a, list):
            a = a.pop(0)
        if a is None:
            a = {"/executors": (200, self.nodes), "/templates": (200, [] if method == "GET" else {"id": "T1"})}.get(
                path, (200, {"success": True, "pod_id": "P1"}))
        if isinstance(a, Exception):
            raise a
        return self.p._result(a[0], a[1] if isinstance(a[1], str) else json.dumps(a[1]), method, url, ok)

    def rents(self):
        return [c for c in self.calls if c[1].endswith("/rent")]


async def rented(nodes, opts=None, **cfg):
    a = Api(**cfg)
    a.nodes = nodes
    try:
        await a.p.create("gc-1", 1, "me/img:v1", "ssh-ed25519 K", opts=opts)
    except remote.NoCapacity:
        return None
    return a.rents()[-1][1].split("/")[2]


@pytest.mark.parametrize("bad", [
    {"tier": "spot"}, {"tier": "new-kind"}, {"node_reliability_pct": 90}, {"effective_download_speed_mbps": 90},
    {"available_gpu_count": 0}, {"gpu_count": 8, "available_gpu_count": 8}, {"location": {"country_code": "CN"}},
    {"frequent_rent_failures": True}, {"scheduled_notice": {"starting_at": "x"}}, {"disk_health_ok": False},
    {"gpu_power_limit_w": 200, "gpu_power_limit_default_w": 450}, {"price_per_gpu": 2.5}, {"ram": 60}, {"disk": 40},
    {"max_cuda_version": 12.4}, {"name": "NVIDIA GeForce RTX 4090 D 48GB"}, {"mb": 16000}, {"id": "avoided"}])
async def test_a_node_that_does_not_qualify_is_not_rented(bad):
    need = {"min_ram_gb": {24.0: 96.0}, "min_vram_gb": 24, "min_cuda": 12.8, "disk_gb": 72, "avoid_hosts": ["avoided"]}
    assert await rented([node(**({"id": "x"} | bad))], need, max_price_per_hour=2) is None
    assert await rented([node("x")], need, max_price_per_hour=2) == "x"


async def test_part_of_a_node_a_new_node_and_an_allowed_spot_node():
    part = node("part", gpu_count=4, available_gpu_count=2, min_gpu_count_for_ssh_only_rental=1, ram=512, disk=400)
    assert await rented([part], {"disk_gb": 90}) == "part" and await rented([part], {"disk_gb": 120}) is None   # its share
    assert await rented([node("new", node_reliability_pct=None)]) == "new"
    assert await rented([node("s", tier="spot")], allow_spot=True) == "s"


async def test_the_best_price_or_the_leases_order_and_a_node_that_is_gone():
    a = Api()
    a.nodes = [node("a", .40), node("b", .70, "NVIDIA GeForce RTX 5090", mb=32607), node("c", .30)]
    a.p.guard_s = 1500
    a.answers["POST", "/executors/c/rent"] = (409, {"error": {"code": "node_unavailable", "message": "rented"}})
    assert await a.p.create("gc-1", 1, "me/img:v1", "K") == ("P1", .40) and a.p.hosts == {"P1": "a"}
    assert [c[1] for c in a.rents()] == ["/executors/c/rent", "/executors/a/rent"]
    body = a.rents()[-1][2]
    assert body["expected_price_per_gpu_hour"] == .40 and body["termination_hours"] == 1 and body["enable_backups"] is False
    assert "sekret" not in json.dumps([c[2] for c in a.calls])            # the account's key never goes to a machine
    await a.p.create("gc-2", 1, "me/img:v1", "K", opts={"gpu_type": ["RTX 5090", "RTX 4090"]})
    assert a.rents()[-1][1] == "/executors/b/rent" and len({c[3]["Idempotency-Key"] for c in a.rents()}) == 3
    rows = {r["gpu_type"]: r for r in await a.p.offers(1)}
    assert rows["RTX 4090"]["count"] == 2 and rows["RTX 4090"]["usd_per_hour"] == .30 and rows["RTX 5090"]["vram_gb"] == 32


async def test_an_answer_that_never_came_is_asked_for_again_with_the_same_key():
    a = Api()
    a.nodes = [node("a")]
    a.answers["POST", "/executors/a/rent"] = [asyncio.TimeoutError(), (200, {"pod_id": "P9"})]
    assert (await a.p.create("gc-1", 1, "img", "K"))[0] == "P9"
    r = a.rents()
    assert len(r) == 2 and r[0][3] == r[1][3] and r[0][2] == r[1][2]


async def test_no_credit_is_said_and_not_taken_for_a_bad_key_or_a_sold_out_market():
    a = Api()
    a.nodes = [node("a"), node("b")]
    a.answers["POST", "/executors/a/rent"] = (403, {"error": {"code": "insufficient_balance", "message": "top up"}})
    with pytest.raises(RunnerError, match="insufficient_balance") as e:
        await a.p.create("gc-1", 1, "img", "K")
    assert remote.NO_CREDIT.search(str(e.value)) and not isinstance(e.value, remote.NoCapacity) and len(a.rents()) == 1
    a.answers["GET", "/pods"] = (401, "{}")
    with pytest.raises(RunnerError, match="refused the API key"):
        await a.p.list("gc-")


async def test_one_template_per_image_which_starts_sshd_and_not_the_images_server():
    a = Api()
    a.nodes = [node("a")]
    for _ in range(2):
        await a.p.create("gc-1", 1, "reg.io:5000/me/img:v1", "ssh-ed25519 KEY me", opts={"env": {"A": 1}})
    made = [c[2] for c in a.calls if c[:2] == ("POST", "/templates")]
    assert len(made) == 1
    t = made[0]
    assert (t["docker_image"], t["docker_image_tag"], t["environment"]) == ("reg.io:5000/me/img", "v1", {"A": "1"})
    assert t["is_private"] and t["entrypoint"] == "/usr/bin/env" and "/root" not in t["volumes"]
    argv = shlex.split(t["startup_commands"])
    assert argv[:2] == ["bash", "-c"] and len(argv) == 3 and "sshd" in argv[2] and '"ssh-ed25519 KEY me"' in argv[2]
    b = Api()                                                             # (after a restart: found by its name)
    b.nodes, b.answers["GET", "/templates"] = [node("a")], (200, [dict(t, id="T7")])
    await b.p.create("gc-1", 1, "reg.io:5000/me/img:v1", "ssh-ed25519 KEY me", opts={"env": {"A": 1}})
    assert b.rents()[0][2]["template_id"] == "T7"


async def test_status_exists_and_list_say_what_lium_says():
    a = Api()
    a.answers["GET", "/pods/P"] = [(200, {"status": "PENDING", "phase": "pulling image"}),
                                   (200, {"status": "RUNNING", "ssh_connect_cmd": "ssh root@1.2.3.4 -p 41201"}),
                                   (200, {"status": "CREATION_FAILED"}), (404, "")]
    s = [await a.p.status("P") for _ in range(4)]
    assert [x["state"] for x in s] == ["booting", "running", "gone", "gone"] and s[0]["detail"] == "pulling image"
    assert repr(s[1]["transport"]) == "ssh root@1.2.3.4:41201"
    a.answers["GET", "/pods/P"] = [(200, {"status": "STOPPED"}), (200, {"status": "DELETING"}), (404, ""), (200, {})]
    assert [await a.p.exists("P") for _ in range(3)] == [True, False, False]
    with pytest.raises(RunnerError):
        await a.p.exists("P")
    pods = [{"id": 1, "pod_name": "gc-1", "status": "RUNNING"}, {"id": 2, "pod_name": "gc-2", "status": "DELETING"},
            {"id": 3, "pod_name": "theirs", "status": "RUNNING"}]
    a.answers["GET", "/pods"] = [(200, pods), (402, {"error": {"code": "BALANCE_REQUIRED"}}), (200, {}), (402, "{}")]
    assert await a.p.list("gc-") == ["1"] and await a.p.list("gc-") == []
    for _ in range(2):
        with pytest.raises(RunnerError):                                  # unreadable is not "you have none"
            await a.p.list("gc-")


async def test_lium_removes_a_pod_nobody_keeps_alive():
    a = Api()
    a.p.guard_s = 1200
    await a.p.extend("P")
    await a.p.extend("P")                                                 # (every 5 minutes, not every minute)
    (m, path, body, _), = a.calls
    at = time.mktime(time.strptime(body["removal_scheduled_at"], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
    assert path == "/pods/P/schedule-removal" and 1190 <= at - time.time() <= 1205
    a.p._extended.clear()
    a.answers["POST", "/pods/P/schedule-removal"] = [RunnerError("HTTP 500"), (200, {})]
    with pytest.raises(RunnerError):
        await a.p.extend("P")
    await a.p.extend("P")                                                 # a failed one is tried again a minute later
    assert len(a.calls) == 3
