"""A rented machine that should be off is off: a terminate counts only once the provider no longer has the machine, a
listing nobody could read is not "no machines", quitting gives everything back, and a machine whose coordinator went
silent ends itself. Fake providers; the machine's own shell runs with fake tools."""
import asyncio
import os
import subprocess
import time
from types import SimpleNamespace

import pytest
from test_billing import Cloud, backend, lease, settle

from gpulake import daemon, remote
from gpulake.runner import RunnerError


class Asked(Cloud):
    """a provider that can be asked about one machine"""
    asks = 0

    async def exists(self, mid):
        self.asks += 1
        return mid in self.account


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(remote.PodBackend, "CONFIRM", (0, 0))


async def rented(tmp_path, p, **cfg):
    b = backend(tmp_path, p, **cfg)
    b.lease_granted(lease(1, ["vast:0"]))
    await settle(b)
    return b


async def test_an_accepted_terminate_counts_only_when_the_machine_is_gone(tmp_path):
    p = Asked()
    b = await rented(tmp_path, p, keep_warm=0)
    p.sticky.add("m1")                                   # "OK", and it runs on
    b.lease_ended(lease(1, ["vast:0"]))
    v = b.billing_view()                                 # under way: it still bills, and is shown
    assert [u["id"] for u in v["unterminated"]] == ["m1"] and v["usd_per_hour"] == 0.42 and not b.machines
    for t in b._terminating:
        t.cancel()                                       # the coordinator dies right here
    b2 = backend(tmp_path, p)
    assert b2.zombies == {"m1"}                          # the next one knows
    assert not await b2._terminate_retry("m1", tries=1) and "m1" in b2.zombies
    p.sticky.clear()
    await b2.tick()
    assert not b2.zombies and not b2.gone and not p.account and b2.billing_view()["usd_per_hour"] == 0


async def test_a_machine_that_is_gone_is_not_shown_as_an_unknown_one(tmp_path):
    p = Asked()
    b = await rented(tmp_path, p, keep_warm=0)
    await b.refresh_listing()                            # listed while it still ran
    b.lease_ended(lease(1, ["vast:0"]))
    for t in list(b._terminating):
        await t
    v = b.billing_view()
    assert not p.account and not v["unterminated"] and not v["orphans"]


async def test_404_inside_a_machine_id_is_not_already_gone(tmp_path):
    b = backend(tmp_path, SimpleNamespace())

    async def refuse(mid):
        raise RunnerError(f"DELETE https://x/instances/{mid}/: HTTP 500: busy")
    b.provider.terminate = refuse
    assert not await b._terminate_retry("6840412", tries=1) and "6840412" in b.zombies

    async def gone(mid):
        raise RunnerError(f"DELETE https://x/{mid}: HTTP 404: no")
    b.provider.terminate = gone
    assert await b._terminate_retry("6840412", tries=1) and not b.zombies


def vast(answers):
    v = remote.Vast.__new__(remote.Vast)
    v.cfg, v.calls = {"_name": "vast"}, []

    async def req(method, url, body=None, **kw):
        v.calls.append((method, url.split("/instances/")[-1]))
        a = answers[method]
        if isinstance(a, Exception):
            raise a
        return a
    v.req = req
    return v


async def test_vast_answers_are_read_for_what_they_say():
    with pytest.raises(RunnerError, match="did not destroy"):         # HTTP 200, "success": false
        await vast({"DELETE": (200, {"success": False, "msg": "try later"})}).terminate("5")
    await vast({"DELETE": (200, {"success": True})}).terminate("5")
    assert not await vast({"GET": (404, None)}).exists("5")
    assert not await vast({"GET": (200, {"instances": None})}).exists("5")
    assert await vast({"GET": (200, {"instances": {"actual_status": "exited"}})}).exists("5")   # stopped: disk bills
    for bad in ((404, None), (200, {}), (200, "<html>")):
        with pytest.raises(RunnerError):                              # unreadable is not "you have none"
            await vast({"GET": bad}).list("gc-")


async def test_a_vast_machine_whose_setup_call_fails_is_given_back():
    v = vast({"PUT": (200, {"success": True, "new_contract": 77}), "POST": RunnerError("HTTP 500"),
              "DELETE": (200, {"success": True})})
    with pytest.raises(RunnerError, match="HTTP 500"):
        await v._rent([{"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.4}], set(), "n", "img", "KEY", None, {})
    assert ("DELETE", "77/") in v.calls


async def test_stopping_keeps_only_a_machine_whose_lease_is_open(tmp_path):
    p = Asked()
    b = await rented(tmp_path, p)
    b.jobs[7] = remote.RJob(7, "m1", 1, "/app", "sb", "")
    b.lease_ended(lease(1, ["vast:0"]))                   # its job is still ending when the app quits
    await b.shutdown()
    assert p.terminated == ["m1"] and not p.account


async def test_give_back_all_takes_leased_busy_and_unknown_machines(tmp_path):
    p = Asked()
    b = await rented(tmp_path, p)
    b.jobs[7] = remote.RJob(7, "m1", 1, "/app", "sb", "")
    p.account["lost"] = "gc-vast-L9"
    p.account["theirs"] = "someone-else"
    assert await b.give_back_all() == [] and list(p.account) == ["theirs"]


async def test_the_coordinator_gives_all_back_when_its_app_died(monkeypatch):
    left, ended = [{"remaining": [{"id": "m1"}]}, {"remaining": []}], []

    async def give(why):
        return left.pop(0)
    real = asyncio.sleep
    monkeypatch.setattr(daemon.asyncio, "sleep", lambda s: real(0))
    c = SimpleNamespace(cfg={"server": {"parent_grace": "3m"}}, give_back_all=give)
    await daemon._exit_with_parent(c, SimpleNamespace(cancel=lambda: ended.append(1)), parent=-1)
    assert not left and ended == [1]                      # it stayed until the last one was gone


def run_guard(tmp_path, end, silent_s, tools):
    d = tmp_path / "bin"
    d.mkdir()
    fakes = {"nohup": 'exec "$@"', "sleep": f'[ -e {d}/slept ] && exit 1; touch {d}/slept',
             "stat": f"echo {int(time.time()) - silent_s}", **tools}
    for n, body in fakes.items():
        (d / n).write_text(f"#!/bin/sh\n{body}\n")
        (d / n).chmod(0o755)
    env = {"PATH": f"{d}:/usr/bin:/bin", "HOME": str(tmp_path), "CONTAINER_API_KEY": "sekret", "CONTAINER_ID": "123",
           "RUNPOD_API_KEY": "sekret", "RUNPOD_POD_ID": "pod9"}
    sh = remote.guard(1200, end).replace(remote.ALIVE, str(tmp_path / "alive"))
    r = subprocess.run(["sh", "-c", sh + "; wait"], env=env, capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stderr
    out = tmp_path / "called"
    for _ in range(100 if silent_s > 1200 else 20):       # (it runs in the background)
        if out.exists() and "header" in out.read_text():
            break
        time.sleep(0.05)
    return out.read_text() if out.exists() else ""


@pytest.mark.parametrize("end,url", [(remote.VAST_END, "https://console.vast.ai/api/v0/instances/123/"),
                                     (remote.RUNPOD_END, "https://api.runpod.io/v2/pods/pod9")])
def test_a_machine_ends_itself_when_its_coordinator_is_silent(tmp_path, end, url):
    curl = {"curl": f'echo "$@" >> {tmp_path}/called; cat >> {tmp_path}/called', "runpodctl": "true"}
    got = run_guard(tmp_path, end, 1300, curl)
    assert "-X DELETE" in got and url in got.splitlines()[0] and "sekret" not in got.splitlines()[0]
    assert 'header = "Authorization: Bearer sekret"' in got


def test_a_machine_that_is_watched_stays(tmp_path):
    assert run_guard(tmp_path, remote.VAST_END, 100, {"curl": f"touch {tmp_path}/called"}) == ""


async def test_the_guard_is_in_what_is_rented_and_longer_than_a_start(tmp_path, monkeypatch):
    monkeypatch.setenv("VAST_API_KEY", "k")
    v = vast({"PUT": (200, {"success": True, "new_contract": 77}), "POST": (200, {})})
    v.guard_s, bodies, req = 1200, [], v.req

    async def seen(method, url, body=None, **kw):
        bodies.append(body)
        return await req(method, url, body, **kw)
    v.req = seen
    await v._rent([{"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.4}], set(), "n", "img", "KEY", None, {})
    assert remote.guard(1200, remote.VAST_END) in bodies[0]["onstart"]
    b = backend(tmp_path, remote.Vast({"api_key": "k", "_name": "vast", "gpu_type": "RTX 4090"}), boot_timeout="30m")
    assert b.provider.guard_s == 35 * 60
    assert backend(tmp_path, remote.Vast({"api_key": "k", "_name": "vast"}), self_destroy_after=0).provider.guard_s == 0


async def test_machines_are_told_every_minute_that_somebody_is_here(tmp_path):
    p = Asked()
    p.guard_s = 1
    b = await rented(tmp_path, p)
    said = []

    class T:
        async def run(self, cmd, **kw):
            said.append(cmd)
            return 0, "", ""

    async def transport(m):
        return T()
    b.transport = transport
    await b.tick()
    await b._alive_task
    assert said.count(f"touch {remote.ALIVE}") == 1 and os.path.basename(remote.ALIVE) == ".gpulake-alive"
