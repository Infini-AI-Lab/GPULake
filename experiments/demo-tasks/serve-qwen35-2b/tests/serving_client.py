"""Client used by BOTH the grader (/tests) and the agent's self-benchmark (/app/bench).

The two copies are identical: what bench.py and eval_dev.py measure is what the grader measures.
Only the standard library and aiohttp are needed.
"""
import asyncio, json, os, re, signal, subprocess, sys, time, urllib.request

PORT = int(os.environ.get("PORT", "8000"))
BASE = f"http://127.0.0.1:{PORT}"
MATH_MAX_TOKENS = 2048        # accuracy runs: greedy, stop at EOS, at most 2048 tokens
TPUT_MAX_TOKENS = 1024        # throughput runs: greedy, ignore_eos, exactly 1024 tokens


# ---------------------------------------------------------------- server lifecycle
def start_server(log_path, serve_sh="/app/serve.sh", cwd="/app"):
    """Start `bash /app/serve.sh` in its own process group (the contract), logging to log_path."""
    log = open(log_path, "ab", buffering=0)
    env = dict(os.environ, PORT=str(PORT))
    env.setdefault("MODEL_PATH", "/models/Qwen3.5-2B")
    return subprocess.Popen(["bash", serve_sh], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def wait_healthy(proc, timeout_s):
    """Wait until GET /health returns 200. Returns seconds waited; raises on exit or timeout."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before /health was ready")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(f"/health not ready after {timeout_s}s")


def stop_server(proc, grace_s=30):
    """Stop the server's whole process group (TERM, then KILL)."""
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + grace_s
    while time.time() < deadline:
        proc.poll()                      # reap the leader; workers may outlive it
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------------- requests
async def _one(session, payload, timeout_s):
    import aiohttp
    t0 = time.perf_counter()
    try:
        async with session.post(BASE + "/v1/completions", json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout_s)) as r:
            body = await r.text()
            if r.status != 200:
                return {"ok": False, "error": f"HTTP {r.status}: {body[:300]}", "latency_s": time.perf_counter() - t0}
            d = json.loads(body)
        ch = d["choices"][0]
        return {"ok": True, "text": ch.get("text", ""), "finish_reason": ch.get("finish_reason"),
                "token_ids": ch.get("token_ids"), "usage": d.get("usage") or {},
                "latency_s": time.perf_counter() - t0}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300], "latency_s": time.perf_counter() - t0}


async def _all(payloads, timeout_s):
    import aiohttp
    conn = aiohttp.TCPConnector(limit=0)   # every request in flight at once
    async with aiohttp.ClientSession(connector=conn) as s:
        return await asyncio.gather(*[_one(s, p, timeout_s) for p in payloads])


def send_all(payloads, timeout_s):
    """POST every payload at once; returns (results in order, wall seconds from first send to last reply)."""
    t0 = time.perf_counter()
    res = asyncio.run(_all(payloads, timeout_s))
    return res, time.perf_counter() - t0


def math_payload(prompt, max_tokens=MATH_MAX_TOKENS):
    return {"model": "Qwen3.5-2B", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}


def tput_payload(prompt, max_tokens=TPUT_MAX_TOKENS):
    return {"model": "Qwen3.5-2B", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
            "ignore_eos": True, "return_token_ids": True}


# ---------------------------------------------------------------- accuracy
def is_correct(answer, generation):
    """MATH answer check with math-verify: the gold answer vs the last boxed/latex answer in the generation."""
    from math_verify import parse, verify
    try:
        gold = parse("$\\boxed{" + answer + "}$")
        pred = parse(generation or "")
        return bool(gold) and bool(pred) and bool(verify(gold, pred))
    except Exception:
        return False


def run_accuracy(items, timeout_s=1800):
    """items: [{id, prompt, answer}]. All requests at once, greedy, max_tokens 2048."""
    res, wall = send_all([math_payload(it["prompt"]) for it in items], timeout_s)
    per = []
    for it, r in zip(items, res):
        ok = r["ok"] and r.get("finish_reason") != "length" and is_correct(it["answer"], r.get("text"))
        per.append({"id": it["id"], "correct": ok, "finish_reason": r.get("finish_reason"),
                    "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                    "error": r.get("error"), "text": r.get("text")})
    return {"n": len(items), "correct": sum(p["correct"] for p in per),
            "errors": sum(1 for r in res if not r["ok"]),
            "truncated": sum(1 for p in per if p["finish_reason"] == "length"),
            "wall_s": round(wall, 2), "items": per}


# ---------------------------------------------------------------- throughput
def run_throughput(prompts, max_tokens=TPUT_MAX_TOKENS, timeout_s=1800):
    """prompts: [str]. All at once, greedy, ignore_eos. Valid only if every request returns exactly
    max_tokens tokens. Throughput = total completion tokens / wall time (first send to last reply)."""
    res, wall = send_all([tput_payload(p, max_tokens) for p in prompts], timeout_s)
    problems = []
    for i, r in enumerate(res):
        if not r["ok"]:
            problems.append(f"request {i}: {r['error']}")
            continue
        n = (r.get("usage") or {}).get("completion_tokens")
        ids = r.get("token_ids")
        if n != max_tokens:
            problems.append(f"request {i}: usage.completion_tokens={n}, expected {max_tokens}")
        if not isinstance(ids, list) or len(ids) != max_tokens:
            problems.append(f"request {i}: token_ids has {len(ids) if isinstance(ids, list) else ids!r} entries, "
                            f"expected {max_tokens}")
    tokens = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in res if r["ok"])
    lat = sorted(r["latency_s"] for r in res if r["ok"])
    return {"n": len(prompts), "valid": not problems, "problems": problems[:20],
            "completion_tokens": tokens, "wall_s": round(wall, 2),
            "tok_per_s": round(tokens / wall, 1) if wall > 0 else 0.0,
            "latency_p50_s": round(lat[len(lat) // 2], 2) if lat else None,
            "latency_max_s": round(lat[-1], 2) if lat else None,
            "results": res}


def warmup(n=8, max_tokens=32):
    send_all([{"model": "Qwen3.5-2B", "prompt": "<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n",
               "max_tokens": max_tokens, "temperature": 0.0} for _ in range(n)], 600)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, file=sys.stderr, flush=True)
