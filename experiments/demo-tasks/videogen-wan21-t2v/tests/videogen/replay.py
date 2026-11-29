"""The workload: closed-loop lanes that replay video requests against a server, and the score.

`offered_concurrency` lanes each send one request at a time, back to back. The requests come from one stream fixed
by the measurement's seed (a prompt from the pool, a clip from the mix, a seed), so the request mix does not depend
on the server's speed. Before the window, one untimed warm-up request per clip kind. The window closes to new
requests after `duration` seconds; the requests already sent run to completion and count, and the window is billed
until the last of them completes (a clip takes tens of seconds, so dropping the ones in flight would lose a large
share of a window). After it, one probe per clip kind, one at a time. Every clip a request returns is kept on disk,
so any of them can be checked afterwards.

With a development pool (full-test), each window request is, with probability DEV_POOL_SHARE and until every pool
request has been sent once, the next pool request in a seed-shuffled order instead; the probes are the pool's
probe requests. Those are the clips full-test checks, against the pool's precomputed reference frames.
"""
from __future__ import annotations

import asyncio
import io
import os
import random
import time

import httpx
import numpy as np

from . import contract


def request_stream(seed: int, prompts: list[str], pool: list[dict] | None = None):
    rng = random.Random(seed)
    mix = random.Random(seed ^ 0xC0FFEE)            # pool decisions: their own stream
    clips, weights = zip(*contract.CLIPS)
    queue = [e for e in pool or [] if not e.get("probe")]
    mix.shuffle(queue)
    i = 0
    while True:
        if queue and mix.random() < contract.DEV_POOL_SHARE:
            e = queue.pop()
            yield {"idx": i, "prompt_idx": e["prompt_idx"], "prompt": prompts[e["prompt_idx"]],
                   "clip": contract.parse_clip(e["clip"]), "seed": e["seed"], "pool": e["i"]}
        else:
            p = rng.randrange(len(prompts))
            yield {"idx": i, "prompt_idx": p, "prompt": prompts[p], "clip": rng.choices(clips, weights)[0],
                   "seed": rng.randrange(1 << 31)}
        i += 1


def decode_clip(data: bytes) -> np.ndarray:
    a = np.load(io.BytesIO(data), allow_pickle=False)
    if a.dtype != np.uint8 or a.ndim != 4 or a.shape[-1] != 3:
        raise ValueError(f"expected uint8 [frames, height, width, 3], got {a.dtype} {a.shape}")
    return a


async def send(client: httpx.AsyncClient, url: str, r: dict, clip_dir: str | None, tag: str) -> dict:
    w, h, f = r["clip"]
    body = {"model": contract.MODEL_ID, "prompt": r["prompt"], "size": f"{w}x{h}", "num_frames": f, "seed": r["seed"],
            "n": 1, "response_format": "npy", "num_inference_steps": contract.STEPS,
            "guidance_scale": contract.GUIDANCE, "negative_prompt": contract.NEGATIVE_PROMPT, "fps": contract.FPS}
    rec = {k: r[k] for k in ("idx", "prompt_idx", "seed", "pool") if k in r}
    rec.update(clip=contract.clip_name(r["clip"]), tag=tag)
    t0 = time.monotonic()
    rec["t_send"] = t0
    try:
        resp = await client.post(url + "/v1/videos/generations", json=body, timeout=contract.REQUEST_TIMEOUT_S)
        rec["latency"] = time.monotonic() - t0
        if resp.status_code != 200:
            rec.update(ok=False, error=f"HTTP {resp.status_code}: {resp.text[:200]}")
            return rec
        frames = decode_clip(resp.content)
        if frames.shape != (f, h, w, 3):
            rec.update(ok=False, error=f"clip is {frames.shape}, asked {(f, h, w, 3)}")
            return rec
        rec.update(ok=True)
        if clip_dir:
            np.save(os.path.join(clip_dir, f"{tag}-{r['idx']}.npy"), frames)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # timeouts, bad arrays
        rec.setdefault("latency", time.monotonic() - t0)
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
    return rec


async def replay(url: str, concurrency: int, duration: float, seed: int, prompts: list[str], clip_dir: str,
                 log=print, pool: list[dict] | None = None) -> dict:
    os.makedirs(clip_dir, exist_ok=True)
    stream = request_stream(seed, prompts, pool)
    side = random.Random(seed ^ 0x5EED)              # warm-up and probe requests: their own stream
    kinds = [c for c, _ in contract.CLIPS]
    probes = {contract.parse_clip(e["clip"]): e for e in pool or [] if e.get("probe")}
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    out = {"concurrency": concurrency, "duration_s": duration, "seed": seed, "warmup": [], "window": [], "probes": []}

    def side_request(k, clip):
        p = side.randrange(len(prompts))
        return {"idx": k, "prompt_idx": p, "prompt": prompts[p], "clip": clip, "seed": side.randrange(1 << 31)}

    async with httpx.AsyncClient(limits=limits, timeout=contract.REQUEST_TIMEOUT_S) as client:
        t0 = time.monotonic()
        for k, clip in enumerate(kinds):
            out["warmup"].append(await send(client, url, side_request(k, clip), None, "warmup"))
        out["warmup_s"] = round(time.monotonic() - t0, 1)
        log(f"warm-up: {len(kinds)} requests in {out['warmup_s']} s; "
            f"{sum(not x['ok'] for x in out['warmup'])} failed")
        start = time.monotonic()
        deadline = start + duration

        async def lane(k):
            while time.monotonic() < deadline:
                rec = await send(client, url, next(stream), clip_dir, "w")
                rec.update(lane=k, t_send=round(rec["t_send"] - start, 3), done=round(time.monotonic() - start, 3))
                out["window"].append(rec)

        await asyncio.gather(*(lane(k) for k in range(concurrency)))
        out["window_s"] = round(time.monotonic() - start, 1)         # billed: until the last request completed
        log(f"window: {len(out['window'])} requests sent in {duration:.0f} s at concurrency {concurrency}, the last "
            f"completed at {out['window_s']} s")
        for k, clip in enumerate(contract.PROBE_CLIPS):
            e = probes.get(clip)
            r = side_request(k, clip) if e is None else {"idx": k, "prompt_idx": e["prompt_idx"], "clip": clip,
                                                         "prompt": prompts[e["prompt_idx"]], "seed": e["seed"],
                                                         "pool": e["i"]}
            rec = await send(client, url, r, clip_dir, "probe")
            out["probes"].append(rec)
        log(f"probes after the window: {sum(bool(x.get('ok')) for x in out['probes'])}/{len(out['probes'])} ok")
    return out


def score(out: dict) -> dict:
    """The objective and its diagnostics, from the window's records."""
    billed = max(out.get("window_s") or out["duration_s"], 1e-9)
    cost = billed / 3600.0 * contract.GPU_PRICE_PER_HOUR
    done = [r for r in out["window"] if r.get("ok")]
    per = {}
    value = gross = mpf_total = roof = 0.0
    for r in done:
        w, h, f = contract.parse_clip(r["clip"])
        mpf = w * h * f / 1e6
        bar = contract.BARS_S[(w, h, f)]
        q = bar is not None and r["latency"] <= bar
        roof += contract.roofline_s(w, h, f)
        p = per.setdefault(r["clip"], {"n": 0, "qualified": 0, "lat": []})
        p["n"] += 1
        p["qualified"] += q
        p["lat"].append(r["latency"])
        mpf_total += mpf
        gross += mpf * contract.PRICE_PER_MPF
        value += mpf * contract.PRICE_PER_MPF * q
    for k, p in per.items():
        lat = sorted(p.pop("lat"))
        p["p50_s"] = round(lat[len(lat) // 2], 2)
        p["p90_s"] = round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 2)
        p["bar_s"] = contract.BARS_S[contract.parse_clip(k)]
        p["roofline_s"] = round(contract.roofline_s(*contract.parse_clip(k)), 2)
    n = len(done)
    return {"dollars_per_dollar": round(value / cost, 4) if cost else 0.0,
            "gross_dollars_per_dollar": round(gross / cost, 4) if cost else 0.0,
            "requests": n, "qualified": sum(p["qualified"] for p in per.values()),
            "clips_per_s": round(n / billed, 4), "megapixel_frames_per_s": round(mpf_total / billed, 3),
            "billed_s": round(billed, 1), "errors": sum(not r.get("ok") for r in out["window"]),
            "compute_utilization": round(roof / billed, 4),
            "ceiling_dollars_per_dollar": round(contract.ceiling_dollars_per_dollar(), 2),
            "per_clip": dict(sorted(per.items()))}
