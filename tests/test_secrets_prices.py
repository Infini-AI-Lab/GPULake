"""Named images' secret files (e.g. a Hugging Face token for gated weights) and max_price_per_hour on every rented
provider. Fake providers and transports only: no cloud calls, no GPUs."""
import asyncio
import json
import logging
import os

import pytest

from gpulake import remote, runner as rmod
from gpulake.config import parse_images
from gpulake.runner import RunnerError

TOKEN = "hf_FAKEtokenFAKEtokenFAKE1234"


def token_file(tmp_path, value=TOKEN):
    d = tmp_path / "keys"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    p = d / "hf_flux.token"
    p.write_text(value)
    os.chmod(p, 0o600)
    return str(p)


class RecTransport(remote.Transport):
    """records every command and its stdin; rc_for(cmd) -> rc"""

    def __init__(self, log, rc_for=None, who="job"):
        self.log, self.rc_for, self.who = log, rc_for or (lambda cmd: 0), who

    async def run(self, cmd, stdin=None, stdin_file=None, stdout_file=None, timeout=120):
        data = stdin.encode() if isinstance(stdin, str) else stdin
        self.log.append((self.who, cmd, data))
        if cmd == "id -u":
            return 0, "1000\n", ""
        return self.rc_for(cmd), "", ""


class Prov:
    """a rented-machine provider with snapshots (a saved environment) and, optionally, a root transport"""

    def __init__(self, cost=0.4, rc_for=None, root=False):
        self.cost, self.cmds, self.created, self.terminated, self.snapshots = cost, [], [], [], []
        self.rc_for, self.n = rc_for, 0
        self.opts = []
        if root:
            self.root_transport = lambda mid: RecTransport(self.cmds, who="root")

    async def create(self, name, gpus, image, pubkey, pull_auth=None, opts=None, **kw):
        self.n += 1
        self.created.append(image)
        self.opts.append(opts)
        return f"m{self.n}", self.cost * gpus

    async def status(self, mid):
        if mid in self.terminated:
            return {"state": "gone", "transport": None, "detail": ""}
        return {"state": "running", "transport": RecTransport(self.cmds, self.rc_for), "detail": ""}

    async def snapshot(self, mid, tag, ttl=None):
        self.snapshots.append(mid)
        return f"snap:{tag}"

    async def drop_snapshot(self, ref):
        pass

    async def terminate(self, mid):
        self.terminated.append(mid)

    async def list(self, prefix):
        return []


def backend(tmp_path, prov, images=None, **cfg):
    os.makedirs(tmp_path, exist_ok=True)
    c = {"slots": 1, "keep_warm": "0s", "provider": "fake", "gpu_type": "RTX_4090", "images": images or {}} | cfg
    return remote.PodBackend("cloud", c, 1000, str(tmp_path / "logs"), str(tmp_path), "gc",
                             on_exit=lambda *a: None, provider=prov)


def flux_images(tmp_path):
    return {"flux": {"image": "me/flux:1", "env": {"HF_TOKEN_PATH": "/run/secrets/hf", "FLUX2_MODEL": "9B"},
                     "secret_files": {"/run/secrets/hf": token_file(tmp_path)}}}


def lease(lid, image="flux", agent="a1"):
    return {"id": lid, "user": "u", "agent": agent, "gpu_uuids": ["cloud:0"], "image": image}


async def settle(b):
    for t in list(b._ready.values()):
        if t is None:
            continue
        try:
            await t
        except RunnerError:
            pass
    await asyncio.gather(*b._terminating, return_exceptions=True)
    await asyncio.sleep(0)


def everything_written(tmp_path) -> str:
    out = []
    for root, _, files in os.walk(tmp_path):
        for f in files:
            p = os.path.join(root, f)
            if "keys" in p.split(os.sep):
                continue                        # the coordinator's own secret file (0600), the only place it is
            with open(p, "rb") as fh:
                out.append(fh.read().decode(errors="replace"))
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ config
def test_secret_files_parsed_and_checked(tmp_path):
    tf = token_file(tmp_path)
    imgs = parse_images({"flux": {"image": "me/flux:1", "secret_files": {"/run/secrets/hf": tf}}}, "backend x")
    assert imgs["flux"]["secret_files"] == {"/run/secrets/hf": tf}
    assert parse_images({"a": "me/a:1"}, "x")["a"]["secret_files"] == {}
    for bad in ({"relative/hf": tf}, {"/run/secrets/": tf}, {"/run/../etc/x": tf}, {"/run/a b": tf},
                {"/run/secrets/hf": str(tmp_path / "missing")}, {"/run/secrets/hf": "keys/hf"}, ["/run/secrets/hf"]):
        with pytest.raises(SystemExit):
            parse_images({"flux": {"image": "me/flux:1", "secret_files": bad}}, "backend x")


# ------------------------------------------------------------------------------------------------ secret files
async def test_secret_file_reaches_the_machine_on_stdin_only(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    p = Prov()
    b = backend(tmp_path, p, flux_images(tmp_path))
    b.lease_granted(lease(1))
    await settle(b)
    m = next(iter(b.machines.values()))
    assert m.state == "ready" and p.created == ["me/flux:1"]
    puts = [(w, c, d) for w, c, d in p.cmds if d == TOKEN.encode()]
    assert len(puts) == 1 and "cat > /run/secrets/hf" in puts[0][1] and "chmod 600 /run/secrets/hf" in puts[0][1]
    assert "umask 077" in puts[0][1]
    # never on a command line, in the machine's env (create opts), the backend's state file, the logs
    assert not any(TOKEN in c for _, c, _ in p.cmds)
    assert TOKEN not in json.dumps(p.opts) and p.opts[0]["env"]["HF_TOKEN_PATH"] == "/run/secrets/hf"
    assert TOKEN not in everything_written(tmp_path)
    assert TOKEN not in caplog.text and "/run/secrets/hf" in caplog.text
    # an image without secret files puts none
    p2 = Prov()
    b2 = backend(tmp_path / "b2", p2, {"plain": {"image": "me/plain:1"}})
    b2.lease_granted(lease(1, image="plain"))
    await settle(b2)
    assert not any(d for _, _, d in p2.cmds)


async def test_secret_file_written_as_root_when_the_image_user_cannot(tmp_path):
    p = Prov(rc_for=lambda cmd: 1 if "cat > /run/secrets/hf" in cmd else 0, root=True)
    b = backend(tmp_path, p, flux_images(tmp_path))
    b.lease_granted(lease(1))
    await settle(b)
    assert next(iter(b.machines.values())).state == "ready"
    root = [(c, d) for w, c, d in p.cmds if w == "root"]
    assert len(root) == 1 and root[0][1] == TOKEN.encode() and root[0][0].endswith("&& chown 1000 /run/secrets/hf")


async def test_machine_fails_when_the_secret_cannot_be_put_or_read(tmp_path):
    p = Prov(rc_for=lambda cmd: 1 if "cat > /run/secrets/hf" in cmd else 0)
    b = backend(tmp_path, p, flux_images(tmp_path))
    b.lease_granted(lease(1))
    await settle(b)
    assert b.last_error.startswith("putting the secret file /run/secrets/hf") and TOKEN not in b.last_error
    assert p.terminated == ["m1"]
    imgs = flux_images(tmp_path / "x")
    p2 = Prov()
    b2 = backend(tmp_path / "x", p2, imgs)
    os.unlink(imgs["flux"]["secret_files"]["/run/secrets/hf"])          # gone after start-up
    b2.lease_granted(lease(1))
    await settle(b2)
    assert "cannot be read here" in b2.last_error and p2.terminated == ["m1"]


async def test_secret_files_removed_before_the_environment_is_saved(tmp_path):
    p = Prov()
    b = backend(tmp_path, p, flux_images(tmp_path))
    b.lease_granted(lease(1))
    await settle(b)
    m = next(iter(b.machines.values()))
    m.used = True
    await b.transport(m)                                  # (cached: what the save uses)
    b.lease_ended(lease(1))
    await asyncio.gather(*b._terminating)
    i_rm = next(i for i, (_, c, _) in enumerate(p.cmds) if c.startswith("rm -rf /gpulake/j*"))
    assert p.cmds[i_rm][1].endswith(" /run/secrets/hf") and p.snapshots == ["m1"] and p.terminated == ["m1"]
    # the removal fails: no snapshot (the token would be in it), the machine is still given back
    p2 = Prov(rc_for=lambda cmd: 1 if cmd.startswith("rm -rf") else 0)
    b2 = backend(tmp_path / "b2", p2, flux_images(tmp_path / "b2"))
    b2.lease_granted(lease(1))
    await settle(b2)
    m2 = next(iter(b2.machines.values()))
    m2.used = True
    await b2.transport(m2)
    b2.lease_ended(lease(1))
    await asyncio.gather(*b2._terminating)
    assert p2.snapshots == [] and p2.terminated == ["m1"]


async def test_local_job_mounts_secret_files_read_only(tmp_path, monkeypatch):
    seen = []

    async def fake_sh(*args, timeout=60):
        seen.append(args)
        return 0, "c0ffee\n", ""
    monkeypatch.setattr(rmod, "sh", fake_sh)
    r = rmod.DockerRunner({}, str(tmp_path), on_exit=lambda *a: None, instance="gctest-secret")

    async def nothing(*a, **k):
        return None
    monkeypatch.setattr(r, "_pull", nothing)
    monkeypatch.setattr(r, "_watch", lambda *a, **k: None)
    sb = rmod.Sandbox(id="sb1" * 4, name="sb", image="sandbox:1", workdir="/w", user="", env=[])
    tf = token_file(tmp_path)
    spec = parse_images({"flux": {"image": "me/flux:1", "env": {"HF_TOKEN_PATH": "/run/secrets/hf"},
                                  "secret_files": {"/run/secrets/hf": tf}}}, "local")["flux"]
    await r.start(7, 1, ["GPU-a"], sb, ["python3", "-m", "server"], "/w", {}, "", image=spec)
    run = next(a for a in seen if a[:2] == ("docker", "run"))
    i = run.index(f"{tf}:/run/secrets/hf:ro")
    assert run[i - 1] == "-v" and TOKEN not in " ".join(run)


# ------------------------------------------------------------------------------------------------ price caps
class FakeRunPodApi(remote.RunPod):
    def __init__(self, tmp_path, prices, cost=0.4, **cfg):
        kf = tmp_path / "rp.key"
        kf.write_text("rpa_FAKE")
        super().__init__({"_name": "runpod", "api_key_file": str(kf), "_key": "", **cfg})
        self.prices, self.cost, self.pods = prices, cost, []

    async def req(self, method, url, body=None, ok=(200, 201, 202, 204)):
        if url == self.GQL:
            if self.prices is None:
                raise RunnerError("POST graphql: HTTP 500")
            return 200, {"data": {"gpuTypes": self.prices}}
        if method == "POST" and url.endswith("/pods"):
            self.pods.append((body["gpu"]["id"], body["cloud"]))
            return 200, {"id": f"p{len(self.pods)}", "costPerHr": self.cost}
        raise AssertionError(url)


async def test_runpod_skips_gpu_types_and_clouds_above_the_cap(tmp_path):
    prices = [{"id": "NVIDIA A", "securePrice": 0.89, "communityPrice": 0.69},
              {"id": "NVIDIA B", "securePrice": 0.59, "communityPrice": 0.34}]
    rp = FakeRunPodApi(tmp_path, prices, gpu_type=["NVIDIA A", "NVIDIA B"], cloud_type=["COMMUNITY", "SECURE"],
                       max_price_per_hour=0.5)
    mid, cost = await rp.create("gc-runpod-L1", 1, "me/flux:1", "ssh-ed25519 AAA")
    assert rp.pods == [("NVIDIA B", "COMMUNITY")] and mid == "p1"
    # nothing within the cap: refused before any pod is created, saying why
    rp2 = FakeRunPodApi(tmp_path, prices, gpu_type="NVIDIA A", cloud_type=["COMMUNITY", "SECURE"],
                        max_price_per_hour=0.5)
    with pytest.raises(RunnerError, match=r"within max_price_per_hour \$0.50.*NVIDIA A \(COMMUNITY\) \$0.69/h"):
        await rp2.create("gc-runpod-L1", 1, "me/flux:1", "k")
    assert rp2.pods == []
    # 2 GPUs: the price per pod counts
    rp3 = FakeRunPodApi(tmp_path, prices, gpu_type="NVIDIA B", cloud_type="COMMUNITY", max_price_per_hour=0.5)
    with pytest.raises(RunnerError, match="max_price_per_hour"):
        await rp3.create("gc-runpod-L1", 2, "me/flux:1", "k")
    # no cap: no price query, first type tried
    rp4 = FakeRunPodApi(tmp_path, None, gpu_type="NVIDIA A")
    await rp4.create("gc-runpod-L1", 1, "me/flux:1", "k")
    assert rp4.pods == [("NVIDIA A", "SECURE")]
    # prices unreadable: the pod is created and its own price checked by the backend (next test)
    rp5 = FakeRunPodApi(tmp_path, None, gpu_type="NVIDIA A", max_price_per_hour=0.5)
    await rp5.create("gc-runpod-L1", 1, "me/flux:1", "k")
    assert rp5.pods == [("NVIDIA A", "SECURE")]


async def test_a_machine_dearer_than_the_cap_is_given_back_at_once(tmp_path):
    p = Prov(cost=0.9)
    b = backend(tmp_path, p, max_price_per_hour=0.5)
    b.lease_granted(lease(1, image=""))
    await settle(b)
    assert p.terminated == ["m1"] and "costs $0.90/h, above max_price_per_hour $0.50" in b.last_error
    assert b.machines == {} or all(m.state == "failed" for m in b.machines.values())
    assert not b.allocatable()                                 # (cooling down after the failure)
    p2 = Prov(cost=0.5)                                        # at the cap: kept
    b2 = backend(tmp_path / "b2", p2, max_price_per_hour=0.5)
    b2.lease_granted(lease(1, image=""))
    await settle(b2)
    assert p2.terminated == [] and next(iter(b2.machines.values())).state == "ready"
    # before a machine's price is known, a lease is estimated at the cap
    assert b2.rate_estimate(1) == (0.5, "estimate")


def test_modal_and_daytona_known_prices_block_the_backend(tmp_path):
    tf = tmp_path / "modal.tok"
    tf.write_text("ak-FAKE as-FAKE")
    m = remote.Modal({"_name": "modal", "token_file": str(tf), "gpu_type": ["L40S", "T4"], "max_price_per_hour": 1})
    assert m.quotes(1) == [("L40S", 1.95), ("T4", 0.59)]
    b = backend(tmp_path, m, provider="modal", gpu_type=["L40S", "T4"], max_price_per_hour=1)
    assert b.price_block() is None and b.allocatable() and b.health()["ok"]
    m_all = remote.Modal({"_name": "modal", "token_file": str(tf), "gpu_type": "L40S", "max_price_per_hour": 1})
    b = backend(tmp_path / "m2", m_all, provider="modal", gpu_type="L40S", max_price_per_hour=1)
    why = b.price_block()
    assert "L40S $1.95/h" in why and not b.allocatable()
    h = b.health()
    assert h["ok"] is False and h["reason"] == why
    with pytest.raises(RunnerError, match=r"Modal: no GPU type within max_price_per_hour \$1.00: L40S \$1.95/h"):
        asyncio.run(m_all.create("gc-modal-L1", 1, "me/flux:1", ""))      # refused before any SDK call
    kf = tmp_path / "dt.key"
    kf.write_text("dtn_FAKE")
    d = remote.Daytona({"_name": "daytona", "api_key_file": str(kf), "gpu_type": "RTX-5090", "usd_per_hour": 1.1,
                        "max_price_per_hour": 1})
    bd = backend(tmp_path / "d", d, provider="daytona", gpu_type="RTX-5090", usd_per_hour=1.1, max_price_per_hour=1)
    assert "RTX-5090 $1.10/h" in bd.price_block() and not bd.allocatable()
    with pytest.raises(RunnerError, match="max_price_per_hour"):
        asyncio.run(d.create("gc-daytona-L1", 1, "me/flux:1", ""))
    d_ok = remote.Daytona({"_name": "daytona", "api_key_file": str(kf), "gpu_type": "RTX-5090", "usd_per_hour": 0.9,
                           "max_price_per_hour": 1})
    assert backend(tmp_path / "d2", d_ok, provider="daytona", gpu_type="RTX-5090", usd_per_hour=0.9,
                   max_price_per_hour=1).price_block() is None
    # no cap: nothing blocked; the estimate is the cap where nothing else is known
    assert backend(tmp_path / "m3", m_all, provider="modal", gpu_type="L40S").price_block() is None
    assert backend(tmp_path / "r", Prov(), provider="runpod", max_price_per_hour=0.7).rate_estimate(1) == \
        (0.7, "estimate")
