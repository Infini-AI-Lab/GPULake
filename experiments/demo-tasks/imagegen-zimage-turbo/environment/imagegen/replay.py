"""The workload: closed-loop lanes that replay image requests against a server, and the score.

`offered_concurrency` lanes each send one request at a time, back to back, for the window. The requests come
from one stream fixed by the measurement's seed (a prompt from the pool, a size from the mix, an image seed), so
the request mix does not depend on the server's speed. Before the window, one untimed warm-up request per size;
after it, one probe per size. A request still in flight when the window closes is cancelled and not counted.
Every image a request returns is kept on disk, so any of them can be checked afterwards.

With a development pool (full-test), each window request is, with probability DEV_POOL_SHARE and until every pool
request has been sent once, the next pool request in a seed-shuffled order instead; the probes are the pool's
probe requests. Those are the images full-test checks, against the pool's precomputed references.
"""
from __future__ import annotations

import asyncio
import base64
import os
import random
import time

import httpx

from . import contract, metrics


def request_stream(seed: int, prompts: list[str], pool: list[dict] | None = None):
    rng = random.Random(seed)
    mix = random.Random(seed ^ 0xC0FFEE)            # pool decisions: their own stream
    sizes, weights = zip(*contract.SIZES)
    queue = [e for e in pool or [] if not e.get("probe")]
    mix.shuffle(queue)
    i = 0
    while True:
        if queue and mix.random() < contract.DEV_POOL_SHARE:
            e = queue.pop()
            yield {"idx": i, "prompt_idx": e["prompt_idx"], "prompt": prompts[e["prompt_idx"]],
                   "size": contract.parse_size(e["size"]), "seed": e["seed"], "pool": e["i"]}
        else:
            p = rng.randrange(len(prompts))
            yield {"idx": i, "prompt_idx": p, "prompt": prompts[p], "size": rng.choices(sizes, weights)[0],
                   "seed": rng.randrange(1 << 31)}
        i += 1


async def send(client: httpx.AsyncClient, url: str, r: dict, png_dir: str | None, tag: str) -> dict:
    w, h = r["size"]
    body = {"model": contract.MODEL_ID, "prompt": r["prompt"], "size": f"{w}x{h}", "seed": r["seed"], "n": 1,
            "response_format": "b64_json", "output_format": "png", "num_inference_steps": contract.STEPS,
            "guidance_scale": contract.GUIDANCE}
    rec = {k: r[k] for k in ("idx", "prompt_idx", "seed", "pool") if k in r}
    rec.update(size=f"{w}x{h}", tag=tag)
    t0 = time.monotonic()
    rec["t_send"] = t0
    try:
        resp = await client.post(url + "/v1/images/generations", json=body, timeout=contract.REQUEST_TIMEOUT_S)
        rec["latency"] = time.monotonic() - t0
        if resp.status_code != 200:
            rec.update(ok=False, error=f"HTTP {resp.status_code}: {resp.text[:200]}")
            return rec
        png = base64.b64decode(resp.json()["data"][0]["b64_json"])
        img = metrics.decode_png(png)
        if img.shape != (h, w, 3):
            rec.update(ok=False, error=f"image is {img.shape[1]}x{img.shape[0]}, asked {w}x{h}")
            return rec
        rec.update(ok=True, bytes=len(png))
        if png_dir:
            with open(os.path.join(png_dir, f"{tag}-{r['idx']}.png"), "wb") as f:
                f.write(png)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # timeouts, bad JSON, bad PNG
        rec.setdefault("latency", time.monotonic() - t0)
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
    return rec


async def replay(url: str, concurrency: int, duration: float, seed: int, prompts: list[str], png_dir: str,
                 log=print, pool: list[dict] | None = None) -> dict:
    os.makedirs(png_dir, exist_ok=True)
    stream = request_stream(seed, prompts, pool)
    probes = {contract.parse_size(e["size"]): e for e in pool or [] if e.get("probe")}
    side = random.Random(seed ^ 0x5EED)              # warm-up and probe requests: their own stream
    sizes = [s for s, _ in contract.SIZES]
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    out = {"concurrency": concurrency, "duration_s": duration, "seed": seed, "warmup": [], "window": [], "probes": [],
           "cancelled": 0}

    def side_request(k, s):
        p = side.randrange(len(prompts))
        return {"idx": k, "prompt_idx": p, "prompt": prompts[p], "size": s, "seed": side.randrange(1 << 31)}

    async with httpx.AsyncClient(limits=limits, timeout=contract.REQUEST_TIMEOUT_S) as client:
        t0 = time.monotonic()
        for k, s in enumerate(sizes):
            out["warmup"].append(await send(client, url, side_request(k, s), None, "warmup"))
        out["warmup_s"] = round(time.monotonic() - t0, 1)
        log(f"warm-up: {len(sizes)} requests in {out['warmup_s']} s; "
            f"{sum(not x['ok'] for x in out['warmup'])} failed")
        start = time.monotonic()
        deadline = start + duration

        async def lane(k):
            while time.monotonic() < deadline:
                r = next(stream)
                task = asyncio.ensure_future(send(client, url, r, png_dir, "w"))
                try:
                    rec = await asyncio.wait_for(task, timeout=max(deadline - time.monotonic(), 0.001))
                except asyncio.TimeoutError:
                    out["cancelled"] += 1
                    return
                rec.update(lane=k, t_send=round(rec["t_send"] - start, 3), done=round(time.monotonic() - start, 3))
                out["window"].append(rec)

        await asyncio.gather(*(lane(k) for k in range(concurrency)))
        out["window_s"] = round(time.monotonic() - start, 1)
        log(f"window: {len(out['window'])} requests completed in {duration:.0f} s at concurrency {concurrency} "
            f"({out['cancelled']} in flight at the close, not counted)")
        for k, s in enumerate(sizes):
            e = probes.get(s)
            r = side_request(k, s) if e is None else {"idx": k, "prompt_idx": e["prompt_idx"], "size": s,
                                                      "prompt": prompts[e["prompt_idx"]], "seed": e["seed"],
                                                      "pool": e["i"]}
            rec = await send(client, url, r, png_dir, "probe")
            rec["prompt"] = None
            out["probes"].append(rec)
        log(f"probes after the window: {sum(bool(x.get('ok')) for x in out['probes'])}/{len(sizes)} ok")
    return out


def score(out: dict) -> dict:
    """The objective and its diagnostics, from the window's records."""
    dur = out["duration_s"]
    cost = dur / 3600.0 * contract.GPU_PRICE_PER_HOUR
    done = [r for r in out["window"] if r.get("ok")]
    per = {}
    value = gross = mp_total = roof = 0.0
    for r in done:
        w, h = contract.parse_size(r["size"])
        mp = w * h / 1e6
        bar = contract.BARS_S[(w, h)]
        q = bar is not None and r["latency"] <= bar
        mp_total += mp
        gross += mp * contract.PRICE_PER_MP
        value += mp * contract.PRICE_PER_MP if q else 0.0
        roof += contract.roofline_s(w, h)
        p = per.setdefault(r["size"], {"n": 0, "qualified": 0, "lat": []})
        p["n"] += 1
        p["qualified"] += int(q)
        p["lat"].append(r["latency"])
    for k, p in per.items():
        lat = sorted(p.pop("lat"))
        p["p50_s"] = round(lat[len(lat) // 2], 3)
        p["p90_s"] = round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 3)
        p["bar_s"] = contract.BARS_S[contract.parse_size(k)]
        p["roofline_s"] = round(contract.roofline_s(*contract.parse_size(k)), 2)
    n = len(done)
    q = sum(p["qualified"] for p in per.values())
    return {"dollars_per_dollar": round(value / cost, 4), "gross_dollars_per_dollar": round(gross / cost, 4),
            "requests": n, "qualified": q, "request_multiplier": round(q / n, 4) if n else 0.0,
            "images_per_s": round(n / dur, 4), "megapixels_per_s": round(mp_total / dur, 4),
            "errors": sum(not r.get("ok") for r in out["window"]),
            # the roofline: the share of the window the completed images' own arithmetic would fill at the L40's
            # peak, and what a server at the roofline would score
            "compute_utilization": round(roof / dur, 4),
            "ceiling_dollars_per_dollar": round(contract.ceiling_dollars_per_dollar(), 2),
            "per_size": dict(sorted(per.items()))}
