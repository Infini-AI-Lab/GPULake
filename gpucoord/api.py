"""HTTP API: agent REST + MCP (TCP, bearer tokens) and admin API (unix socket)."""
from __future__ import annotations

import asyncio
import json
import logging

from aiohttp import web

from . import mcp
from .config import load_config, parse_duration
from .coordinator import ApiError, Coordinator, parse_id

log = logging.getLogger("gpucoord.api")
COORD = web.AppKey("coord", Coordinator)


def _json(obj, status=200):
    return web.json_response(obj, status=status, dumps=lambda o: json.dumps(o, indent=1))


@web.middleware
async def errors(request, handler):
    try:
        return await handler(request)
    except ApiError as e:
        return _json({"error": e.msg}, e.status)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
        return _json({"error": f"bad request: {e!r}"}, 400)


async def _body(request) -> dict:
    if not request.can_read_body:
        return {}
    b = await request.json()
    if not isinstance(b, dict):
        raise ApiError(400, "JSON object expected")
    return b


async def principal(request):
    auth = request.headers.get("Authorization", "")
    tok = auth[7:].strip() if auth.lower().startswith("bearer ") else None
    return await request.app[COORD].authenticate(tok, request.remote)


# ------------------------------------------------------------------ agent API
async def post_lease(request):
    c, p, b = request.app[COORD], await principal(request), await _body(request)
    v = c.request(p, int(b["gpus"]), float(b["hours"]), str(b.get("purpose", "")))
    if v["state"] == "queued" and b.get("wait_s"):
        notes = v.get("notes")
        v = await c.wait(p, v["lease_id"], float(b["wait_s"]))
        if notes:
            v["notes"] = notes
    return _json(c.annotate(p, v))


async def get_lease(request):
    c, p = request.app[COORD], await principal(request)
    return _json(c.annotate(p, await c.wait(p, request.match_info["lid"], float(request.query.get("wait_s", 0)))))


async def extend_lease(request):
    c, p, b = request.app[COORD], await principal(request), await _body(request)
    return _json(c.annotate(p, c.extend(p, request.match_info["lid"], float(b["hours"]))))


async def release_lease(request):
    c, p = request.app[COORD], await principal(request)
    return _json(c.annotate(p, c.release(p, request.match_info["lid"])))


async def get_status(request):
    c, p = request.app[COORD], await principal(request)
    return _json(c.annotate(p, c.status(p)))


async def get_gpus(request):
    c, p = request.app[COORD], await principal(request)
    return _json(c.annotate(p, c.gpu_info()))


async def post_job(request):
    c, p, b = request.app[COORD], await principal(request), await _body(request)
    env = b.get("env")
    if env is not None and not isinstance(env, dict):
        raise ApiError(400, "env must be an object")
    nb = b.get("notify_before")
    v = await c.submit_job(p, request.match_info["lid"], b["argv"], cwd=b.get("cwd"), env=env,
                           user=b.get("user"), detach=bool(b.get("detach")),
                           notify_signal=b.get("notify_signal"),
                           notify_before=parse_duration(nb) if nb is not None else None,
                           snapshot=b.get("snapshot"))
    return _json(c.annotate(p, v))


async def submit_job(request):
    c, p, b = request.app[COORD], await principal(request), await _body(request)
    env = b.get("env")
    if env is not None and not isinstance(env, dict):
        raise ApiError(400, "env must be an object")
    for k in ("gpus", "hours", "argv"):
        if k not in b:
            raise ApiError(400, f"missing {k!r}")
    v = await c.submit(p, int(b["gpus"]), float(b["hours"]), b["argv"], purpose=str(b.get("purpose", "")),
                       cwd=b.get("cwd"), env=env, user=b.get("user"), snapshot=b.get("snapshot"))
    return _json(c.annotate(p, v))


async def list_jobs(request):
    c, p = request.app[COORD], await principal(request)
    st = c.status(p)
    return _json(c.annotate(p, {"jobs": st["jobs"]}))


async def get_job(request):
    c, p = request.app[COORD], await principal(request)
    return _json(c.annotate(p, await c.wait_job(p, request.match_info["jid"], float(request.query.get("wait_s", 0)))))


async def stop_job(request):
    c, p = request.app[COORD], await principal(request)
    return _json(c.annotate(p, await c.stop_job(p, request.match_info["jid"])))


def _read_from(path: str, pos: int, n: int = 1 << 20) -> bytes:
    try:
        with open(path, "rb") as f:
            f.seek(pos)
            return f.read(n)
    except FileNotFoundError:
        return b""


async def job_logs(request):
    c, p = request.app[COORD], await principal(request)
    j = c.own_job(p, request.match_info["jid"])
    jid = j["id"]
    path = c.runner.log_path(jid)
    if "tail" in request.query:
        return web.Response(text=c.log_tail(jid, int(request.query["tail"])) + "\n")
    pos = int(request.query.get("offset", 0))
    follow = request.query.get("follow") in ("1", "true", "yes")
    if not follow:
        return web.Response(body=_read_from(path, pos, 64 << 20), content_type="text/plain")
    resp = web.StreamResponse(headers={"Content-Type": "text/plain; charset=utf-8", "X-Job-Id": f"J{jid}"})
    await resp.prepare(request)
    attached = not j["detach"]
    if attached:
        c.attach(jid)
    try:
        while True:
            data = _read_from(path, pos)
            if data:
                await resp.write(data)
                pos += len(data)
                continue
            st = c.store.job(jid)["state"]
            if st not in ("queued", "starting", "running") and not c.runner.following(jid):
                data = _read_from(path, pos, 64 << 20)
                if data:
                    await resp.write(data)
                break
            if request.transport is None or request.transport.is_closing():
                break
            await asyncio.sleep(0.25)
        await resp.write_eof()
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    finally:
        if attached:
            c.detach(jid)
    return resp


async def mcp_post(request):
    c = request.app[COORD]
    try:
        p = await principal(request)
    except ApiError as e:
        return web.json_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": e.msg}},
                                 status=e.status, headers={"WWW-Authenticate": "Bearer"})
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}},
                                 status=400)
    if isinstance(body, list):
        outs = [o for o in [await mcp.handle_rpc(c, p, m) for m in body] if o is not None]
        return web.json_response(outs) if outs else web.Response(status=202)
    out = await mcp.handle_rpc(c, p, body)
    return web.json_response(out) if out is not None else web.Response(status=202)


async def mcp_other(request):
    return web.Response(status=405, headers={"Allow": "POST"})


async def healthz(request):
    return _json({"ok": True, **request.app[COORD].pool_summary()})


def agent_app(c: Coordinator) -> web.Application:
    app = web.Application(middlewares=[errors], client_max_size=16 << 20)
    app[COORD] = c
    app.add_routes([
        web.get("/healthz", healthz),
        web.post("/v1/leases", post_lease),
        web.get("/v1/leases/{lid}", get_lease),
        web.post("/v1/leases/{lid}/extend", extend_lease),
        web.post("/v1/leases/{lid}/release", release_lease),
        web.post("/v1/leases/{lid}/jobs", post_job),
        web.get("/v1/status", get_status),
        web.get("/v1/gpus", get_gpus),
        web.post("/v1/jobs", submit_job),
        web.get("/v1/jobs", list_jobs),
        web.get("/v1/jobs/{jid}", get_job),
        web.get("/v1/jobs/{jid}/logs", job_logs),
        web.post("/v1/jobs/{jid}/stop", stop_job),
        web.post("/mcp", mcp_post),
        web.get("/mcp", mcp_other),
        web.delete("/mcp", mcp_other),
    ])
    return app


# ------------------------------------------------------------------ admin API (unix socket)
async def a_status(request):
    return _json(request.app[COORD].admin_status())


async def a_pool(request):
    c, b = request.app[COORD], await _body(request)
    if b.get("action") == "add":
        return _json(c.pool_add(b["gpu"]))
    if b.get("action") == "remove":
        return _json(c.pool_remove(b["gpu"], now_mode=bool(b.get("now"))))
    raise ApiError(400, "action must be add or remove")


async def a_revoke_lease(request):
    c, b = request.app[COORD], await _body(request)
    l = c.store.lease(parse_id(request.match_info["lid"], "L"))
    if not l:
        raise ApiError(404, "no such lease")
    if l["state"] in ("queued", "granted"):
        c.end_lease(l, "revoked", b.get("reason") or "revoked by admin")
        c.schedule()
    return _json(c.lease_view(c.store.lease(l["id"]), owner=False))


async def a_token_create(request):
    c, b = request.app[COORD], await _body(request)
    ttl = parse_duration(b["ttl"]) if b.get("ttl") else None
    host = bool(b.get("host"))
    if b.get("container") and not host:
        other = await c.identity_conflict(b["user"], b["agent"], b["container"])
        if other:
            raise ApiError(409, f"agent {b['user']}/{b['agent']} is already used by running sandbox {other!r}; "
                                "give each sandbox its own agent name")
    tok = c.create_token(b["user"], b["agent"], b.get("container"), ttl, host=host)
    url = "http://127.0.0.1:" + c.public_url.rsplit(":", 1)[1] if host else c.public_url
    return _json({"token": tok, "user": b["user"], "agent": b["agent"], "container": b.get("container"),
                  "host": host, "url": url})


async def a_token_revoke(request):
    c, b = request.app[COORD], await _body(request)
    return _json({"revoked": c.revoke_tokens(agent=b.get("agent"), user=b.get("user"))})


async def a_tokens(request):
    c = request.app[COORD]
    rows = c.store.q("SELECT user,agent,container,host,created,expires,revoked FROM tokens ORDER BY created")
    return _json(rows)


async def a_leases(request):
    """Leases (any state) of a user, optionally one agent or agents with a prefix: usage reports."""
    c, q = request.app[COORD], request.query
    rows = c.store.leases("user=?", q["user"])
    if "agent" in q:
        rows = [l for l in rows if l["agent"] == q["agent"]]
    elif "agent_prefix" in q:  # plain prefix match (agent names contain LIKE wildcards such as '_')
        rows = [l for l in rows if l["agent"].startswith(q["agent_prefix"])]
    leases = [dict(c.lease_view(l, owner=False), agent=l["agent"]) for l in rows]
    jobs = [c.job_view(j) for l in leases for j in c.store.jobs("lease_id=?", int(l["lease_id"][1:]))]
    return _json({"leases": leases, "jobs": jobs,
                  "charged_gpu_hours": round(sum(l.get("charged_gpu_hours", 0) for l in leases), 4)})


async def a_report(request):
    """?since=1h (default) or ?from=&to= (unix seconds or ISO), optional ?user="""
    c, q = request.app[COORD], request.query
    from datetime import datetime

    def ts(v):
        try:
            return float(v)
        except ValueError:
            return datetime.fromisoformat(v).timestamp()
    t1 = ts(q["to"]) if "to" in q else c.clock()
    t0 = ts(q["from"]) if "from" in q else t1 - parse_duration(q.get("since", "1h"))
    return _json(c.report(t0, t1, q.get("user")))


async def a_reload(request):
    c = request.app[COORD]
    cfg = load_config(c.cfg.get("_path"))
    c.reload_policy(cfg["policy"])
    c.schedule()
    return _json({"reloaded": True})


def admin_app(c: Coordinator) -> web.Application:
    app = web.Application(middlewares=[errors])
    app[COORD] = c
    app.add_routes([
        web.get("/admin/status", a_status),
        web.get("/admin/report", a_report),
        web.post("/admin/pool", a_pool),
        web.post("/admin/leases/{lid}/revoke", a_revoke_lease),
        web.post("/admin/tokens", a_token_create),
        web.post("/admin/tokens/revoke", a_token_revoke),
        web.get("/admin/tokens", a_tokens),
        web.post("/admin/reload", a_reload),
        web.get("/admin/leases", a_leases),
    ])
    return app
