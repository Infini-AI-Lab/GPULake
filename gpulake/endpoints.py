"""Job endpoints: a job's TCP ports (e.g. an inference server on 8000) as URLs callers can reach.

A job asks for them with `expose: [8000]`; once it runs, the coordinator opens one endpoint per port and the job's
view carries `"endpoints": {"8000": "http://HOST:PORT"}`. Endpoints close when the job ends, is stopped, or its lease
ends, and are opened again for jobs re-attached after a coordinator restart.

How a port is reached depends on where the job runs (each backend's `expose`):
  local GPU        the job shares the sandbox's network namespace; the coordinator relays a port of its own (on the
                   public address) to the sandbox's IP: reachable from any container that can reach the coordinator
  docker provider  the machine container's IP on its Docker network (a test stand-in: reachable from this host)
  ssh (owned)      an SSH local forward added to the server's shared (ControlMaster) connection, from a free port
                   on the coordinator's public address to the machine container's IP:port on the server
  vast / runpod    an `ssh -N -L` process to 127.0.0.1:port on the machine (it dies with the coordinator)
  modal            the sandbox's tunnel URL; the lease must declare the ports (`ports`), since Modal opens tunnels
                   only when the sandbox is created
  daytona          a signed preview URL of the sandbox (no extra headers needed), expired when the endpoint closes

Coordinator-side ports are bound only on `server.endpoints.bind` (default: the host of `server.public_url`), which
must be one of the addresses the API listens on (or the public URL's host).
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import socket
import time
from urllib.parse import urlparse

from .runner import RunnerError

log = logging.getLogger("gpulake.endpoints")

MAX_PORTS = 8   # default per job / lease
HUB_KINDS = ("relay", "ssh-proc")   # endpoint kinds the hub itself runs (closed by key, wherever the job ran)


def parse_ports(v, what: str = "expose", limit: int = MAX_PORTS) -> list[int]:
    """[8000, "8001"] or "8000,8001" -> sorted unique ints in 1..65535 (ValueError with the reason)."""
    if v is None or v == "" or v == []:
        return []
    items = v.split(",") if isinstance(v, str) else v
    if isinstance(items, (int, float)) and not isinstance(items, bool):
        items = [items]
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{what} must be a list of TCP ports, e.g. [8000]")
    out = []
    for x in items:
        s = str(x).strip()
        if isinstance(x, bool) or not s.isdigit() or not 1 <= int(s) <= 65535:
            raise ValueError(f"{what}: {x!r} is not a TCP port (1-65535)")
        out.append(int(s))
    out = sorted(set(out))
    if len(out) > limit:
        raise ValueError(f"{what}: at most {limit} ports")
    return out


def _host_of(addr: str) -> str:
    """'10.100.0.1:7070' / '[::1]:7070' -> host."""
    h = addr.rsplit(":", 1)[0] if ":" in addr else addr
    return h.strip("[]")


def bracket(h: str) -> str:
    return f"[{h}]" if ":" in h and not h.startswith("[") else h


def _die_with_parent():   # (preexec_fn) a forward process must not outlive the coordinator that owns its port
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG
    except Exception:
        pass


class EndpointHub:
    """Ports the coordinator itself listens on for job endpoints: TCP relays (local GPUs) and `ssh -L` processes
    (rented machines). Keys are "j<job>:<port>"; prefer() remembers a port to use again (after a restart)."""

    def __init__(self, server_cfg: dict, log_dir: str = ""):
        ec = dict(server_cfg.get("endpoints") or {})
        pub = urlparse(server_cfg.get("public_url") or "http://127.0.0.1")
        listen_hosts = {_host_of(a) for a in server_cfg.get("listen") or []}
        allowed = listen_hosts | {pub.hostname or ""}
        self.bind = str(ec.get("bind") or pub.hostname or "127.0.0.1")
        if self.bind not in allowed:
            raise SystemExit(f"server.endpoints.bind {self.bind!r} must be an address the API listens on "
                             f"(server.listen) or the host of server.public_url: {sorted(x for x in allowed if x)}")
        self.host = str(ec.get("host") or (pub.hostname if self.bind in ("0.0.0.0", "::") else self.bind))
        self.range = None
        if ec.get("port_range"):
            lo, hi = (int(x) for x in str(ec["port_range"]).split("-", 1))
            if not 1024 <= lo <= hi <= 65535:
                raise SystemExit(f"server.endpoints.port_range {ec['port_range']!r}: give e.g. 20000-20999")
            self.range = (lo, hi)
        self.max_ports = int(ec.get("max_ports", MAX_PORTS))
        self.open_timeout = float(ec.get("open_timeout", 120))
        self.log_dir = log_dir
        self._prefer: dict[str, int] = {}
        self._servers: dict[str, tuple] = {}      # key -> (asyncio server, set of writers of live connections)
        self._procs: dict[str, dict] = {}         # key -> {"proc", "lport", "argv_for", "task"}
        self._held: dict[str, int] = {}           # key -> port in use

    def url(self, lport: int) -> str:
        return f"http://{bracket(self.host)}:{lport}"

    def prefer(self, key: str, lport) -> None:
        if lport:
            self._prefer[key] = int(lport)

    def forget(self, key: str) -> None:
        self._prefer.pop(key, None)

    def _bindable(self, port: int) -> bool:
        fam = socket.AF_INET6 if ":" in self.bind else socket.AF_INET
        s = socket.socket(fam, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # as the listeners: a port in TIME_WAIT is free
        try:
            s.bind((self.bind, port))
            return True
        except OSError:
            return False
        finally:
            s.close()

    def free_port(self, key: str) -> int:
        """A port free on the bind address now (the preferred one for this key first). Callers retry on a race."""
        taken = set(self._held.values())
        p = self._prefer.pop(key, None)
        if p and p not in taken and (self.range is None or self.range[0] <= p <= self.range[1]) and self._bindable(p):
            return p
        if self.range:
            cand = list(range(self.range[0], self.range[1] + 1))
            random.shuffle(cand)
            for p in cand:
                if p not in taken and self._bindable(p):
                    return p
            raise RunnerError(f"no free port in server.endpoints.port_range {self.range[0]}-{self.range[1]}")
        fam = socket.AF_INET6 if ":" in self.bind else socket.AF_INET
        for _ in range(20):
            s = socket.socket(fam, socket.SOCK_STREAM)
            try:
                s.bind((self.bind, 0))
                p = s.getsockname()[1]
            finally:
                s.close()
            if p not in taken:
                return p
        raise RunnerError("no free port")

    # ------------------------------------------------------------------ TCP relay (local GPUs)
    async def relay(self, key: str, host: str, port: int) -> int:
        """Listen on bind:<free port> and pipe each connection to host:port. Returns the port."""
        await self.close(key)
        err = None
        for _ in range(5):
            lport = self.free_port(key)
            conns: set = set()
            try:
                srv = await asyncio.start_server(lambda r, w: self._pipe(r, w, host, port, conns),
                                                 self.bind, lport, reuse_address=True)
            except OSError as e:
                err = e
                continue
            self._servers[key] = (srv, conns)
            self._held[key] = lport
            log.info("endpoint %s: %s:%d -> %s:%d", key, self.bind, lport, host, port)
            return lport
        raise RunnerError(f"could not listen on {self.bind} for an endpoint: {err}")

    @staticmethod
    async def _pipe(r, w, host, port, conns):
        conns.add(w)
        uw = None
        try:
            try:
                ur, uw = await asyncio.wait_for(asyncio.open_connection(host, port), 10)
            except (OSError, asyncio.TimeoutError):
                return   # nothing listens there (yet): the caller sees the connection close
            conns.add(uw)

            async def cp(a, b):
                try:
                    while True:
                        data = await a.read(1 << 16)
                        if not data:
                            break
                        b.write(data)
                        await b.drain()
                    if b.can_write_eof():
                        b.write_eof()
                except (OSError, asyncio.CancelledError):
                    pass
            await asyncio.gather(cp(r, uw), cp(ur, w))
        finally:
            for x in (w, uw):
                if x is not None:
                    conns.discard(x)
                    x.close()

    # ------------------------------------------------------------------ ssh -N -L processes (rented machines)
    async def ssh_forward(self, key: str, argv_for, ready_timeout: float = 30) -> int:
        """Run `argv_for(lport)` (an `ssh -N -L bind:lport:...` command) until the port listens; kept running (and
        restarted on the same port if it drops) until close(key). Returns the port."""
        await self.close(key)
        err = ""
        for _ in range(3):
            lport = self.free_port(key)
            p, err = await self._spawn_forward(key, argv_for(lport), lport, ready_timeout)
            if p is not None:
                ent = {"proc": p, "lport": lport, "argv_for": argv_for}
                self._procs[key] = ent
                self._held[key] = lport
                ent["task"] = asyncio.get_running_loop().create_task(self._supervise(key, ent))
                log.info("endpoint %s: ssh forward on %s:%d", key, self.bind, lport)
                return lport
        raise RunnerError(f"the SSH port forward could not be set up: {err.strip()[-300:] or 'no listener'}")

    def _errlog(self, key: str) -> str:
        return os.path.join(self.log_dir or ".", f"endpoint-{key.replace(':', '-')}.log")

    async def _spawn_forward(self, key, argv, lport, ready_timeout):
        path = self._errlog(key)
        with open(path, "wb") as ef:
            p = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL,
                                                     stdout=asyncio.subprocess.DEVNULL, stderr=ef,
                                                     preexec_fn=_die_with_parent)
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            if p.returncode is not None:
                break
            try:
                _, w = await asyncio.wait_for(asyncio.open_connection(self.bind, lport), 2)
                w.close()
                return p, ""
            except (OSError, asyncio.TimeoutError):
                pass
            try:
                await asyncio.wait_for(p.wait(), 0.3)
            except asyncio.TimeoutError:
                pass
        if p.returncode is None:
            p.kill()
            await p.wait()
        try:
            err = open(path, errors="replace").read()
        except OSError:
            err = ""
        return None, err or f"ssh exited ({p.returncode})"

    async def _supervise(self, key, ent):
        """An ssh forward that drops (network blip, machine restart) comes back on the same port."""
        for attempt in range(20):
            await ent["proc"].wait()
            if self._procs.get(key) is not ent:
                return
            log.warning("endpoint %s: ssh forward exited (%s); restarting", key, ent["proc"].returncode)
            await asyncio.sleep(min(2 * (attempt + 1), 30))
            if self._procs.get(key) is not ent:
                return
            p, _ = await self._spawn_forward(key, ent["argv_for"](ent["lport"]), ent["lport"], 30)
            if p is None:
                continue
            ent["proc"] = p
        log.error("endpoint %s: ssh forward keeps failing; given up", key)

    # ------------------------------------------------------------------ closing
    def keys(self) -> list[str]:
        return sorted(set(self._servers) | set(self._procs))

    async def close(self, key: str) -> None:
        self._held.pop(key, None)
        s = self._servers.pop(key, None)
        if s is not None:
            srv, conns = s
            srv.close()
            for w in list(conns):   # live connections too: nothing reaches the port once the endpoint is closed
                w.close()
            try:
                await asyncio.wait_for(srv.wait_closed(), 5)
            except (asyncio.TimeoutError, Exception):
                pass
        ent = self._procs.pop(key, None)
        if ent is not None:
            ent["task"].cancel()
            p = ent["proc"]
            if p.returncode is None:
                p.terminate()
                try:
                    await asyncio.wait_for(p.wait(), 5)
                except asyncio.TimeoutError:
                    p.kill()
                    await p.wait()
            try:
                os.unlink(self._errlog(key))
            except OSError:
                pass

    async def close_job(self, job_id: int) -> None:
        for k in self.keys():
            if k.startswith(f"j{job_id}:"):
                await self.close(k)

    async def shutdown(self) -> None:
        for k in self.keys():
            await self.close(k)
