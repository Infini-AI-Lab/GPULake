"""gpuctl: host-side admin CLI (talks to the daemon's unix socket)."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import sys
import time

from .config import load_config

CLIENT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client", "gpurun")


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout=60):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def call(sock, method, path, body=None, timeout=60):
    c = UnixHTTP(sock, timeout)
    try:
        c.request(method, path, body=json.dumps(body) if body is not None else None,
                  headers={"Content-Type": "application/json"})
    except (FileNotFoundError, ConnectionRefusedError):
        sys.exit(f"gpuctl: daemon not running (no admin socket at {sock})")
    r = c.getresponse()
    data = json.loads(r.read() or b"null")
    if r.status >= 400:
        sys.exit(f"gpuctl: {data.get('error', data)}")
    return data


def print_status(s):
    print(f"pool: {s['summary']['pool_gpus']} GPUs, {s['summary']['free_gpus']} free, "
          f"{s['summary']['queued_requests']} queued")
    print(f"{'idx':>3}  {'pool':9} {'lease':6} {'alloc':5} {'mem MiB':>8} {'util':>4}  uuid")
    for g in s["gpus"]:
        note = f"  (blocked: {g['lingering_job']} still stopping)" if g.get("lingering_job") else ""
        f = g.get("foreign_on_lease")
        if f:
            note += f"  (SHARED: {f['mem_mib']} MiB used outside {g['lease']} since {f['since']})"
        print(f"{g['index']:>3}  {g['pool']:9} {g['lease'] or '-':6} {'yes' if g['allocatable'] else '-':5} "
              f"{g['mem_used_mib']:>8} {g['util']:>3}%  {g['uuid']}{note}")
    if s["leases"]:
        print("\nleases:")
        for l in s["leases"]:
            extra = (f"gpus={l.get('gpu_indices')} left={l.get('minutes_left')}m" if l["state"] == "granted"
                     else f"pos={l.get('queue_position')} eta={l.get('eta')}")
            if l.get("foreign"):
                extra += f" SHARED(gpu {','.join(str(f['gpu']) for f in l['foreign'])})"
            if l.get("contended_s"):
                extra += f" contended={l['contended_s']:.0f}s"
            if l.get("image"):
                extra += f" image={l['image']}"
            if l.get("usd_per_hour"):
                extra += f" ${l['usd_per_hour']:.2f}/h cost=${l.get('cost_usd', 0):.2f}"
            print(f"  {l['lease_id']:6} {l['state']:8} {l['agent']:30} {l['gpus']}x{l['hours']}h  {extra}  "
                  f"{(l.get('purpose') or '')[:40]}")
    if s.get("usd_caps"):
        print("\n$ caps:")
        for c in s["usd_caps"]:
            who = f"{c['user']}/{c['agent']}" if c.get("agent") else f"user {c['user']}"
            print(f"  {who:30} {c['budget']:28} spent ${c['spent_usd']:.2f}  committed ${c['committed_usd']:.2f}  "
                  f"remaining ${c['remaining_usd']:.2f}")
    if s["jobs"]:
        print("\njobs:")
        for j in s["jobs"]:
            print(f"  {j['job_id']:6} {j['lease_id']:6} {j['state']:8} {' '.join(j['argv'])[:80]}")


def print_billing(r):
    """`gpuctl billing`: what costs money now, per backend"""
    print(f"billing now: ${r.get('usd_per_hour', 0):.2f}/h")
    for b in r.get("backends", []):
        if not b.get("billed"):
            continue
        listed = (time.strftime("%H:%M:%S", time.localtime(b["listed_at"])) if b.get("listed_at") else "never")
        print(f"\n{b['backend']} ({b['provider']}): ${b['usd_per_hour']:.2f}/h, provider listed {listed}"
              + (f" (listing failed: {b['list_error']})" if b.get("list_error") else ""))
        for m in b["machines"]:
            what = m["lease"] or ("idle, warm until " + time.strftime("%H:%M", time.localtime(m["warm_until"]))
                                  if m.get("warm_until") else "idle")
            print(f"  {m['id']:24} {m['state']:8} {what:28} ${m['usd_per_hour']:.2f}/h {m.get('gpu_name') or ''} "
                  f"{m['owner']}")
        for m in b["unterminated"]:
            print(f"  {m['id']:24} UNTERMINATED (terminate not confirmed; retried) ${m.get('usd_per_hour') or 0:.2f}/h")
        for m in b["orphans"]:
            print(f"  {m['id']:24} ORPHAN (the provider has it; gpulake does not know it)")
    left = [c for c in r.get("containers", []) if c["running"]]
    if left:
        print("\njob containers on this host:")
        for c in left:
            print(f"  {c['container']:32} {c['job_id']:6} {c['state']:8} {c.get('agent') or ''}"
                  + ("  LEFT OVER" if c["left_over"] else ""))
    if r.get("terminated") is not None:
        print("\nsweep: terminated " + (", ".join(f"{t['backend']}/{t['id']} ({t['why']})" for t in r["terminated"])
                                       or "nothing"))
        for t in r.get("remaining", []):
            print(f"  remaining {t['backend']}/{t['id']}: {t['why']}")
        for c in r.get("removed_containers", []):
            print(f"  removed container {c}")
        for e in r.get("errors", []):
            print(f"  error: {e}")


def _usd_args(p):
    p.add_argument("--usd", type=float, help="dollar cap for this agent: what its leases may cost (from now on, or "
                                             "per --usd-window); GPUs of rate 0 (usd_per_gpu_hour) are not counted")
    p.add_argument("--usd-window", help="make --usd a rolling budget, e.g. 30d")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpuctl", description="gpulake admin (the coordinator daemon: gpu-coordinatord)")
    ap.add_argument("-c", "--config", default=os.environ.get("GPULAKE_CONFIG"))
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    pp = sub.add_parser("pool", help="add/remove GPUs (index or UUID)")
    pp.add_argument("action", choices=["add", "remove"])
    pp.add_argument("gpus", nargs="+")
    pp.add_argument("--now", action="store_true", help="remove: revoke the lease holding it instead of draining")
    lp = sub.add_parser("revoke", help="revoke a lease")
    lp.add_argument("lease")
    lp.add_argument("--reason", default="")
    tp = sub.add_parser("token", help="manage agent tokens")
    tsub = tp.add_subparsers(dest="tcmd", required=True)
    tc = tsub.add_parser("create")
    tc.add_argument("--user", required=True)
    tc.add_argument("--agent", required=True)
    tc.add_argument("--container", help="bind to this container name (else pinned on first use)")
    tc.add_argument("--host", action="store_true",
                    help="token for an agent running on this machine (not in a sandbox): only accepted from "
                         "127.0.0.1, cannot run jobs")
    tc.add_argument("--ttl", help="e.g. 7d")
    tc.add_argument("-q", "--quiet", action="store_true", help="print only the token")
    _usd_args(tc)
    ac = sub.add_parser("agent", help="agent tokens by agent name (`agent create NAME --usd 25`: one run, capped)")
    asub = ac.add_subparsers(dest="acmd", required=True)
    aa = asub.add_parser("create", help="same as `token create --agent NAME`")
    aa.add_argument("agent")
    aa.add_argument("--user", default=os.environ.get("USER") or "default")
    aa.add_argument("--container", help="bind to this container name (else pinned on first use)")
    aa.add_argument("--host", action="store_true", help="token for an agent on this machine (see token create)")
    aa.add_argument("--ttl", help="e.g. 7d")
    aa.add_argument("-q", "--quiet", action="store_true", help="print only the token")
    _usd_args(aa)
    cp = sub.add_parser("cap", help="USD caps: what an agent's (or a user's) leases may cost")
    csub = cp.add_subparsers(dest="ccmd", required=True)
    cs = csub.add_parser("set")
    cs.add_argument("--user", required=True)
    cs.add_argument("--agent", help="omit: a cap on all of the user's agents together")
    cs.add_argument("--usd", type=float, required=True)
    cs.add_argument("--window", help="rolling window, e.g. 30d (default: what is spent from now on)")
    cc = csub.add_parser("clear")
    cc.add_argument("--user", required=True)
    cc.add_argument("--agent")
    csub.add_parser("list")
    tr = tsub.add_parser("revoke")
    tr.add_argument("--agent")
    tr.add_argument("--user")
    tsub.add_parser("list")
    bp = sub.add_parser("billing", help="what costs money now: cloud machines (leased, warm, unterminated, orphans), "
                                        "job containers; --sweep terminates orphans (and --idle-now idle machines)")
    bp.add_argument("--list", action="store_true", help="ask each cloud provider for its machines now")
    bp.add_argument("--sweep", action="store_true", help="forced sweep now: list each provider, terminate orphans, "
                                                         "retry unconfirmed terminates, remove left-over job containers")
    bp.add_argument("--idle-now", action="store_true", help="--sweep: also terminate idle warm machines now (never "
                                                            "one with a lease)")
    bp.add_argument("--owner", action="append", help="--sweep: terminate the idle machines of this user/agent")
    sub.add_parser("reload", help="reload the policy section of the config")
    rp = sub.add_parser("report", help="GPU time held / running jobs / SM utilization, queue waits, per agent")
    rp.add_argument("--since", default="1h", help="window ending now, e.g. 30m, 2h (default 1h)")
    rp.add_argument("--from", dest="t_from", help="window start (ISO time or unix seconds)")
    rp.add_argument("--to", dest="t_to", help="window end (default now)")
    rp.add_argument("--user")
    tl = sub.add_parser("timeline", help="HTML timeline: which agent held which GPU when, jobs, waits, utilization")
    tl.add_argument("-o", "--out", default="timeline.html")
    tl.add_argument("--harbor-jobs", help="Harbor jobs dir: label trials with their job name")
    tl.add_argument("--user")
    mo = sub.add_parser("monitor", help="live web page: who holds each GPU, the queue, agents, timeline")
    mo.add_argument("--harbor-jobs", help="Harbor jobs dir: label trials and show their rewards")
    mo.add_argument("--host", default="127.0.0.1")
    mo.add_argument("-p", "--port", type=int, default=8790)
    dp = sub.add_parser("docker-args", help="print `docker run` flags for an agent sandbox")
    dp.add_argument("--user", required=True)
    dp.add_argument("--agent", required=True)
    dp.add_argument("--container")
    dp.add_argument("--ttl")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    sock = cfg["server"]["admin_socket"]
    env_dir = os.path.join(os.path.dirname(cfg["server"]["db"]), "env")

    if a.cmd == "timeline":   # reads the database directly (read-only), so it also works with the daemon stopped
        from .timeline import main as timeline_main
        timeline_main([cfg["server"]["db"], "-o", a.out] + (["--harbor-jobs", a.harbor_jobs] if a.harbor_jobs else [])
                      + (["--user", a.user] if a.user else []))
        return
    if a.cmd == "monitor":   # also read-only on the database
        from .monitor import main as monitor_main
        monitor_main([cfg["server"]["db"], "--host", a.host, "--port", str(a.port)]
                     + (["--harbor-jobs", a.harbor_jobs] if a.harbor_jobs else []) + (["--config", a.config] if a.config else []))
        return
    if a.cmd == "report":
        from urllib.parse import urlencode
        from .report import format_report
        q = {"since": a.since}
        if a.t_from:
            q["from"] = a.t_from
        if a.t_to:
            q["to"] = a.t_to
        if a.user:
            q["user"] = a.user
        r = call(sock, "GET", "/admin/report?" + urlencode(q))
        print(json.dumps(r, indent=1)) if a.json else print(format_report(r))
        return
    if a.cmd == "billing":
        if a.sweep or a.idle_now or a.owner:
            r = call(sock, "POST", "/admin/billing/sweep", {"idle_now": a.idle_now, "owners": a.owner or []},
                     timeout=600)
            r = dict(r.pop("billing"), **r)
        else:
            r = call(sock, "GET", "/admin/billing" + ("?list=1" if a.list else ""), timeout=180)
        print(json.dumps(r, indent=1)) if a.json else print_billing(r)
        return
    if a.cmd == "status":
        s = call(sock, "GET", "/admin/status")
        print(json.dumps(s, indent=1)) if a.json else print_status(s)
    elif a.cmd == "pool":
        for g in a.gpus:
            print(json.dumps(call(sock, "POST", "/admin/pool", {"action": a.action, "gpu": g, "now": a.now})))
    elif a.cmd == "revoke":
        print(json.dumps(call(sock, "POST", f"/admin/leases/{a.lease}/revoke", {"reason": a.reason}), indent=1))
    elif (a.cmd == "token" and a.tcmd == "create") or a.cmd == "agent":
        body = {"user": a.user, "agent": a.agent, "container": a.container, "ttl": a.ttl, "host": a.host}
        if a.usd is not None:
            body.update(usd=a.usd, usd_window=a.usd_window)
        r = call(sock, "POST", "/admin/tokens", body)
        print(r["token"] if a.quiet else json.dumps(r, indent=1))
    elif a.cmd == "cap":
        if a.ccmd == "list":
            print(json.dumps(call(sock, "GET", "/admin/caps"), indent=1))
        else:
            print(json.dumps(call(sock, "POST", "/admin/caps", {
                "user": a.user, "agent": a.agent, "usd": a.usd if a.ccmd == "set" else None,
                "window": a.window if a.ccmd == "set" else None}), indent=1))
    elif a.cmd == "token":
        if a.tcmd == "revoke":
            if not (a.agent or a.user):
                sys.exit("gpuctl: give --agent and/or --user")
            print(json.dumps(call(sock, "POST", "/admin/tokens/revoke", {"agent": a.agent, "user": a.user})))
            if os.path.isdir(env_dir):
                for f in os.listdir(env_dir):
                    u, _, ag = f[:-4].partition("--")
                    if f.endswith(".env") and (a.user in (None, u)) and (a.agent in (None, ag)):
                        os.unlink(os.path.join(env_dir, f))
        else:
            for t in call(sock, "GET", "/admin/tokens"):
                where = "host" if t["host"] else f"container={t['container']}"
                cap = f" usd_cap=${t['usd_cap']:.2f}" if t.get("usd_cap") is not None else ""
                print(f"{t['user']}/{t['agent']:24} {where} revoked={t['revoked']}{cap}")
    elif a.cmd == "reload":
        print(json.dumps(call(sock, "POST", "/admin/reload")))
    elif a.cmd == "docker-args":
        r = call(sock, "POST", "/admin/tokens", {"user": a.user, "agent": a.agent,
                                                 "container": a.container, "ttl": a.ttl})
        # The token goes in a 0600 env file, not on the docker command line (visible in `ps`).
        os.makedirs(env_dir, mode=0o700, exist_ok=True)
        path = os.path.join(env_dir, f"{a.user}--{a.agent}.env")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"GPULAKE_URL={r['url']}\nGPULAKE_TOKEN={r['token']}\n")
        args = [f"--env-file {path}", f"-v {CLIENT}:/usr/local/bin/gpurun:ro"]
        if a.container:
            args.insert(0, f"--name {a.container}")
        print(" ".join(args))


if __name__ == "__main__":
    main()
