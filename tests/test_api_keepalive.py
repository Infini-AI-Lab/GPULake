"""Waiting API calls send headers early and keep the connection alive (proxies drop silent requests)."""
import asyncio
import json

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gpucoord import api
from gpucoord.coordinator import ApiError


async def _client(monkeypatch, delay, fail=False, none=False):
    monkeypatch.setattr(api, "EARLY_S", 0.1)
    monkeypatch.setattr(api, "KEEPALIVE_S", 0.05)

    async def work():
        await asyncio.sleep(delay)
        if fail:
            raise ApiError(409, "L1 is expired, not granted")
        return None if none else {"state": "granted", "waited": delay}

    async def handler(request):
        if none:
            return await api._slow(request, work(),
                                   lambda v: web.json_response(v) if v is not None else web.Response(status=202))
        return await api._slow(request, work())

    app = web.Application(middlewares=[api.errors])
    app.router.add_get("/w", handler)
    c = TestClient(TestServer(app))
    await c.start_server()
    return c


async def test_fast_answer_is_a_plain_response(monkeypatch):
    c = await _client(monkeypatch, 0.0)
    try:
        r = await c.get("/w")
        assert r.status == 200 and (await r.text()).startswith("{")
    finally:
        await c.close()
    c = await _client(monkeypatch, 0.0, fail=True)
    try:
        r = await c.get("/w")
        assert r.status == 409 and (await r.json())["error"].startswith("L1 is expired")
    finally:
        await c.close()


async def test_slow_answer_keeps_alive_then_json(monkeypatch):
    c = await _client(monkeypatch, 0.4)
    try:
        r = await c.get("/w")
        assert r.status == 200
        text = await r.text()
        assert text.startswith(" ") and text.count(" ", 0, text.index("{")) >= 3
        assert json.loads(text) == {"state": "granted", "waited": 0.4}
    finally:
        await c.close()


async def test_late_error_and_empty_reply(monkeypatch):
    c = await _client(monkeypatch, 0.3, fail=True)
    try:
        r = await c.get("/w")
        assert r.status == 200
        assert json.loads(await r.text()) == {"error": "L1 is expired, not granted", "late_status": 409}
    finally:
        await c.close()
    c = await _client(monkeypatch, 0.3, none=True)
    try:
        r = await c.get("/w")
        assert r.status == 200 and not (await r.text()).strip()   # gpurun's MCP bridge: nothing to forward
    finally:
        await c.close()
