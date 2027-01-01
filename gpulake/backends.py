"""GPU backends behind one interface.

The coordinator talks to one inventory (gpus()) and one runner (start / stop / signal / logs ...). Backends
implements both and routes each call to the backend that owns the GPU or the job:

  local            this host's GPUs (NVML) and Docker job containers next to the sandbox (gpulake.runner)
  <name>           a remote backend from `backends:` in the config (gpulake.remote): machines rented from
                   RunPod or Vast.ai, sandboxes on Modal or Daytona, GPU servers you own reached over SSH (ssh),
                   or local containers standing in (docker)

A pool GPU belongs to exactly one backend: local GPUs by their NVML UUID, remote ones by slot name
("runpod:0"). Job names say where a job runs: "<instance>-j12" locally, "runpod/j12" remotely. Sandboxes are
always local containers, so sandbox lookups and snapshots go to the local runner. One lease never combines
GPUs of two backends (group()).
"""
from __future__ import annotations

import asyncio
import os
import time

from .remote import PodBackend
from .runner import RunnerError


class Backends:
    def __init__(self, local_inventory, local_runner, remotes: list[PodBackend] = ()):
        self.inv = local_inventory
        self.local = local_runner
        self.remotes = list(remotes)

    # ------------------------------------------------------------- routing
    def _by_gpu(self, uuid: str):
        for r in self.remotes:
            if r.owns(uuid):
                return r
        return None

    def _by_name(self, name: str):
        for r in self.remotes:
            if name.startswith(r.name + "/j"):
                return r
        return self.local

    def _by_job(self, job_id: int):
        for r in self.remotes:
            if job_id in r.jobs:
                return r
        return self.local

    def group(self, uuid: str) -> str:
        """GPUs that one lease may combine: those of one backend (one machine)."""
        r = self._by_gpu(uuid)
        return r.name if r else "local"

    def preference(self, l: dict, uuid: str) -> int:
        r = self._by_gpu(uuid)
        return r.preference(l, uuid) if r else 1

    def sandbox_image_of(self, backend: str) -> bool:
        """Do this remote backend's machines run the caller's sandbox image by default (`image: sandbox`)?"""
        r = next((r for r in self.remotes if r.name == backend), None)
        return bool(r is not None and r.sandbox_image)

    def image_of(self, backend: str) -> str:
        r = next((r for r in self.remotes if r.name == backend), None)
        return "" if r is None else ("your sandbox's own image" if r.sandbox_image else r.image)

    # ------------------------------------------------------------- named images and dollars (remote backends)
    def images_of(self, backend: str) -> dict[str, dict]:
        """Named images a remote backend offers (name -> spec); {} for local (the coordinator has local's)."""
        r = next((r for r in self.remotes if r.name == backend), None)
        return dict(r.images) if r is not None else {}

    def types_of(self, backend: str, image: str) -> list[str]:
        """the GPU types a remote backend rents for a named image"""
        r = next((r for r in self.remotes if r.name == backend), None)
        return r.types_of(image) if r is not None else []

    def rate_estimate(self, backend: str, gpus: int, gpu_type=None, image=None) -> tuple[float | None, str]:
        r = next((r for r in self.remotes if r.name == backend), None)
        return r.rate_estimate(gpus, gpu_type, image or "") if r is not None else (None, "unknown backend")

    def lease_rate(self, l: dict) -> tuple[float | None, str] | None:
        """A granted lease's $/hour from its remote backend (None: a local lease; the coordinator prices those)."""
        r = self._by_gpu(l["gpu_uuids"][0]) if l.get("gpu_uuids") else None
        return r.lease_rate(l) if r is not None else None

    def lease_once(self, l: dict) -> float | None:
        """The one-time charge of the machine rented for this lease, once it exists (RemoteBackend.lease_once)."""
        r = self._by_gpu(l["gpu_uuids"][0]) if l.get("gpu_uuids") else None
        return r.lease_once(l) if r is not None else None

    def host_of(self, backend: str) -> str | None:
        """The SSH target of an owned server's backend (provider ssh); None for rented ones."""
        r = next((r for r in self.remotes if r.name == backend), None)
        return r.provider.conn.target if r is not None and r.owned else None

    def allocatable(self, uuid: str) -> bool:
        r = self._by_gpu(uuid)
        return r.allocatable() if r else True

    def rentable(self, l: dict, uuid: str) -> bool:
        """Is there a machine to rent for this lease (its GPU types) behind this slot now? True for owned GPUs."""
        r = self._by_gpu(uuid)
        return r.rentable(l, uuid) if r else True

    def reading_prices(self, l: dict, backend: str) -> bool:
        r = next((r for r in self.remotes if r.name == backend), None)
        return bool(r is not None and r.reading_prices(l))

    def price_now(self, l: dict, backend: str) -> dict | None:
        """what a lease would cost on a backend now (RemoteBackend.price_now); None: a local GPU"""
        r = next((r for r in self.remotes if r.name == backend), None)
        return r.price_now(l) if r is not None else None

    def sold_out(self, l: dict, uuid: str) -> str:
        r = self._by_gpu(uuid)
        return r.sold_out(l) if r else ""

    async def look(self, backend: str, image: str = "", gpus: int = 1, max_age=None) -> list[dict] | None:
        """What a rented backend offers now, by GPU type (gpulake.market); None: owned, or it cannot be read"""
        r = next((r for r in self.remotes if r.name == backend), None)
        return await r.look(image, gpus, max_age) if r is not None else None

    def set_on_market(self, cb):
        for r in self.remotes:
            r.on_market = cb

    # ------------------------------------------------------------- inventory
    @property
    def cuda_driver(self):
        return getattr(self.inv, "cuda_driver", "")

    def gpus(self):
        out = list(self.inv.gpus())
        for r in self.remotes:
            out += r.gpus()
        return out

    # ------------------------------------------------------------- sandboxes (always local)
    @property
    def attach_grace(self):
        return self.local.attach_grace

    async def inspect(self, ref):
        return await self.local.inspect(ref)

    async def exists_in(self, sb, cwd, paths):
        return await self.local.exists_in(sb, cwd, paths) if hasattr(self.local, "exists_in") else []

    async def container_by_ip(self, ip):
        return await self.local.container_by_ip(ip)

    async def attribute(self, pids):
        """pid -> lease id. An owned server's pids are namespaced by its backend (PodBackend.ns_pid)."""
        mine = {r: [p for p in pids if r.owns_pid(p)] for r in self.remotes}
        local = [p for p in pids if not any(r.owns_pid(p) for r in self.remotes)]
        out = await self.local.attribute(local) if local else {}
        for r, ps in mine.items():
            if ps:
                out.update(r.attribute(ps))
        return out

    async def presnapshot(self, job_id, sb, cwd=None):
        """Submit-time snapshot. Where the job will run is not known yet: take the local snapshot, and, with remote
        backends, also the working directory as a tar file (what a remote job copies to its machine)."""
        await self.local.presnapshot(job_id, sb)
        if self.remotes and cwd:
            await self.remotes[0].tar_cwd(sb, cwd, self.remotes[0].snap_path(job_id))
            # machines on the sandbox's own image also get its filesystem changes, as they were now
            r = next((r for r in self.remotes if r.sandbox_image), None)
            if r is not None:
                await r.capture_rootfs(job_id, sb, cwd)

    async def drop_snapshot(self, job_id):
        await self.local.drop_snapshot(job_id)
        for r in self.remotes[:1]:
            try:
                os.unlink(r.snap_path(job_id))
            except OSError:
                pass
        for r in self.remotes:
            r.drop_rootfs(job_id)

    async def prune_snapshots(self, keep=()):
        await self.local.prune_snapshots(keep)

    def prune_logs(self, *a, **kw):
        self.local.prune_logs(*a, **kw)

    # ------------------------------------------------------------- jobs
    @property
    def snapshot_s(self):
        d = dict(getattr(self.local, "snapshot_s", {}))
        for r in self.remotes:
            d.update(r.snapshot_s)
        return d

    def log_path(self, job_id):
        return self.local.log_path(job_id)

    def following(self, job_id):
        return self.local.following(job_id) or any(r.following(job_id) for r in self.remotes)

    def boot_wait(self, job_id) -> float:
        """Seconds of the job's start that were the infrastructure's: a rented machine's boot, or a local job's
        snapshot + `docker run` (minutes on a busy Docker host). The coordinator moves the lease's clock by it."""
        local = self.local.boot_wait(job_id) if hasattr(self.local, "boot_wait") else 0.0
        return local + sum(r.boot_wait.pop(job_id, 0.0) for r in self.remotes)

    async def shutdown(self):
        await asyncio.gather(*(r.shutdown() for r in self.remotes), return_exceptions=True)

    def set_on_lost(self, cb):
        for r in self.remotes:
            r.set_on_lost(cb)

    def health_of(self, backend: str) -> dict | None:
        r = next((r for r in self.remotes if r.name == backend), None)
        return r.health() if r else None

    def tools_of(self, backend: str):
        r = next((r for r in self.remotes if r.name == backend), None)
        return r.tools_of() if r else None

    def exit_note(self, job_id, argv, code) -> str | None:
        for r in self.remotes:
            if job_id in r.ran:
                return r.exit_note(job_id, argv, code)
        return None

    def booting_since(self, job_id):
        for r in self.remotes:
            t = r.booting_since(job_id)
            if t is not None:
                return t
        return None

    def abort_start(self, job_id, reason, move=False) -> bool:
        return any(r.abort_start(job_id, reason, move) for r in self.remotes)

    def machine_bad(self, l: dict, why: str) -> bool:
        return any(r.machine_bad(l, why) for r in self.remotes)

    def machine_errors(self, owner: str) -> list[dict]:
        """the machines that failed for this agent ("user/agent"), oldest first; never another agent's"""
        return sorted(({k: v for k, v in x.items() if k != "owner"} for r in self.remotes
                       for x in getattr(r, "troubles", ()) if x.get("owner") == owner), key=lambda x: x["t"])[-20:]

    def ready_for(self, l, uuid) -> bool:
        """Could a job start on this GPU without waiting for a machine to boot?"""
        r = self._by_gpu(uuid)
        return True if r is None else r.ready_for(l, uuid)

    def start_note(self, job_id) -> str | None:
        """What a starting remote job is waiting for (machine boot, copy), for the job view."""
        for r in self.remotes:
            n = r.start_note(job_id)
            if n:
                return n
        return None

    def job_note(self, job_id) -> str | None:
        for r in self.remotes:
            if job_id in r.notes:
                return r.notes.pop(job_id)
        return None

    async def start(self, job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user, snapshot=False, pretaken=False,
                    sync=(), image=None, workspace=True, files=None, outputs=(), env_wins=True):
        """image: a named image's spec for a local job (`local.images`); a remote machine already runs its lease's.
        workspace=False (files, outputs): a job without a workspace, on a remote machine only (gpulake.files)."""
        r = self._by_gpu(gpu_uuids[0]) if gpu_uuids else None
        if r is None:   # a local job sees the sandbox's files: nothing to copy
            if not workspace:
                raise RunnerError("a job without a workspace runs on a remote machine, not on this host's GPUs")
            kw = {"image": image, "env_wins": env_wins} if image else {}
            return await self.local.start(job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user,
                                          snapshot=snapshot, pretaken=pretaken, **kw)
        kw = {} if workspace else {"workspace": False, "files": files, "outputs": list(outputs or [])}
        return await r.start(job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user, snapshot=snapshot,
                             pretaken=pretaken, sync=sync, **kw)

    async def signal(self, name, sig):
        await self._by_name(name).signal(name, sig)

    async def stop(self, name):
        await self._by_name(name).stop(name)

    async def remove(self, name):
        await self._by_name(name).remove(name)

    async def reattach(self, job_id, name):
        await self._by_name(name).reattach(job_id, name)

    # ------------------------------------------------------------- endpoints (job ports as URLs)
    def declares_ports(self, uuid: str) -> bool:
        """Must a lease on this GPU declare its ports when requested (its machine opens them only at creation)?"""
        r = self._by_gpu(uuid)
        return bool(r and getattr(r.provider, "declare_ports", False))

    async def expose(self, job_id, port, hub, sb):
        r = self._by_job(job_id)
        if r is self.local:
            if not hasattr(self.local, "expose"):
                raise RuntimeError("local jobs cannot expose ports here")
            return await self.local.expose(job_id, port, hub, sb)
        return await r.expose(job_id, port, hub, sb)

    async def unexpose(self, job_id, rec, hub):
        """rec (what expose() returned) names its backend: the job itself may be gone by now."""
        r = next((r for r in self.remotes if r.name == rec.get("backend")), None)
        if r is not None:
            await r.unexpose(job_id, rec, hub)
        elif hasattr(self.local, "unexpose"):
            await self.local.unexpose(job_id, rec, hub)

    async def list_job_containers(self):
        d = await self.local.list_job_containers()
        for r in self.remotes:
            d.update(await r.list_job_containers())
        return d

    # ------------------------------------------------------------- leases
    def lease_granted(self, l: dict):
        r = self._by_gpu(l["gpu_uuids"][0]) if l.get("gpu_uuids") else None
        if r:
            r.lease_granted(l)

    def lease_ended(self, l: dict):
        for r in self.remotes:
            r.lease_ended(l)

    async def tick(self):
        for r in self.remotes:
            await r.tick()

    def describe(self) -> list[dict]:
        """Remote backends for `gpuctl status`: machines, their state and the spend so far."""
        out = []
        for r in self.remotes:
            out.append({"backend": r.name, "provider": r.cfg.get("provider", r.name), "slots": r.slots,
                        **({"host": r.provider.conn.target} if r.owned else {}),
                        "spent_usd": round(r.spend(), 2), "spend_limit_usd": r.spend_limit or None,
                        "health": r.health(),
                        **({"images": {k: v["image"] for k, v in r.images.items()}} if r.images else {}),
                        **({"usd_per_gpu_hour": r.usd_per_gpu_hour} if r.usd_per_gpu_hour is not None else {}),
                        "machines": [{"id": m.id, "gpus": m.slots, "state": m.state, "lease": m.lease,
                                      "image": m.image, **({"image_name": m.image_name} if m.image_name else {}),
                                      "owner": m.owner, "usd_per_hour": m.cost_per_hr, "error": m.error or None,
                                      **({"from_env": m.env} if m.env else {})}
                                     for m in r.machines.values()],
                        "saved_envs": [{"owner": o, "ref": e.get("ref"), "kind": e.get("kind"),
                                        "age_min": round((time.time() - e.get("created", 0)) / 60)}
                                       for o, e in r.envs.items()]})
        return out


def build(cfg: dict, local_inventory, local_runner, on_exit) -> Backends:
    """Backends from the config's `backends:` map (name -> settings; see gpulake.remote)."""
    import os
    remotes = []
    state_dir = os.path.dirname(cfg["server"]["db"])
    for k, (name, bc) in enumerate((cfg.get("backends") or {}).items()):
        if name == "local" or ":" in name or "/" in name:
            raise SystemExit(f"backend name {name!r}: must not be 'local' or contain ':' or '/'")
        remotes.append(PodBackend(name, bc, 1000 * (k + 1), cfg["server"]["log_dir"], state_dir,
                                  cfg["server"]["instance"], on_exit,
                                  stop_timeout=int(cfg["runner"].get("stop_timeout", 30)), local=local_runner))
        remotes[-1].outputs_max_mb = float(cfg["runner"].get("outputs_max_mb", 4096))
    return Backends(local_inventory, local_runner, remotes)
