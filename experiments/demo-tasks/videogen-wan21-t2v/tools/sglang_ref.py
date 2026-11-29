"""The 'for scale' reference arm (not shipped): SGLang Diffusion (lmsysorg/sglang:v0.5.19, `sglang serve`, its
defaults) serving the pinned Wan2.1-T2V-1.3B, driven by this task's own replay (the same request stream, warm-up,
window and probes). Run inside the SGLang image with the checkpoint at MODEL_DIR:

    python3 sglang_ref.py MODEL_DIR OUT_DIR CONCURRENCY[,CONCURRENCY...] DURATION_S

SGLang serves video through its asynchronous API: POST /v1/videos (the request: size, num_frames, fps, seed, 50
steps, guidance 5.0, the negative prompt, 512 text tokens, flow shift 3.0), then GET /v1/videos/{id} until it is
completed, then GET /v1/videos/{id}/content (the MP4). A request's latency runs from the POST to the end of the
download, polling every 0.1 s. Its frames are not compared (the MP4 is lossy); only its latencies and throughput
are used.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment"))
from videogen import contract, replay  # noqa: E402

model, out_dir, conc, dur = sys.argv[1], sys.argv[2], [int(c) for c in sys.argv[3].split(",")], float(sys.argv[4])
os.makedirs(out_dir, exist_ok=True)
prompts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment",
                                      "prompts-dev.json")))["prompts"]
port = 30010
log = open(os.path.join(out_dir, "sglang-server.log"), "wb")
work = os.path.join(out_dir, "sglang-work")          # sglang saves every video under ./outputs
os.makedirs(work, exist_ok=True)
srv = subprocess.Popen(["sglang", "serve", "--model-path", model, "--port", str(port), "--host", "127.0.0.1"],
                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=work)
t0 = time.time()
while True:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            if r.status == 200:
                break
    except Exception:
        pass
    if srv.poll() is not None or time.time() - t0 > 1500:
        sys.exit(f"sglang did not come up (rc {srv.poll()}); see {out_dir}/sglang-server.log")
    time.sleep(3)
print(f"sglang ready in {time.time() - t0:.0f}s", flush=True)


async def sglang_send(client, url, r, clip_dir, tag):
    w, h, f = r["clip"]
    body = {"model": contract.MODEL_ID, "prompt": r["prompt"], "size": f"{w}x{h}", "num_frames": f,
            "fps": contract.FPS, "seed": r["seed"], "n": 1, "num_inference_steps": contract.STEPS,
            "guidance_scale": contract.GUIDANCE, "negative_prompt": contract.NEGATIVE_PROMPT,
            "max_sequence_length": contract.MAX_SEQ, "flow_shift": contract.FLOW_SHIFT}
    rec = {k: r[k] for k in ("idx", "prompt_idx", "seed", "pool") if k in r}
    rec.update(clip=contract.clip_name(r["clip"]), tag=tag)
    t0 = time.monotonic()
    rec["t_send"] = t0
    try:
        resp = await client.post(url + "/v1/videos", json=body, timeout=60)
        if resp.status_code != 200:
            rec.update(ok=False, latency=time.monotonic() - t0, error=f"HTTP {resp.status_code}: {resp.text[:200]}")
            return rec
        vid = resp.json()["id"]
        while True:
            st = (await client.get(f"{url}/v1/videos/{vid}", timeout=60)).json()
            if st.get("status") == "completed":
                break
            if st.get("status") in ("failed", "deleted") or time.monotonic() - t0 > contract.REQUEST_TIMEOUT_S:
                rec.update(ok=False, latency=time.monotonic() - t0, error=f"job {st.get('status')}: {st.get('error')}")
                return rec
            await asyncio.sleep(0.1)
        content = await client.get(f"{url}/v1/videos/{vid}/content", timeout=120)
        rec["latency"] = time.monotonic() - t0
        if content.status_code != 200 or len(content.content) < 1000:
            rec.update(ok=False, error=f"content HTTP {content.status_code}, {len(content.content)} bytes")
            return rec
        rec.update(ok=True, mp4_bytes=len(content.content), inference_time_s=st.get("inference_time_s"))
        if clip_dir:
            np.save(os.path.join(clip_dir, f"{tag}-{r['idx']}.npy"), np.zeros((1, 1, 1, 3), np.uint8))
    except Exception as e:
        rec.setdefault("latency", time.monotonic() - t0)
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
    return rec


replay.send = sglang_send


async def one_request():
    import httpx
    async with httpx.AsyncClient() as client:
        return await sglang_send(client, f"http://127.0.0.1:{port}", {"idx": 0, "prompt_idx": 0, "prompt": prompts[0],
                                                                      "clip": contract.CLIPS[0][0], "seed": 1},
                                 None, "check")


first = asyncio.run(one_request())
print(f"first request: ok={first.get('ok')} {first.get('latency', 0):.2f}s (inference {first.get('inference_time_s')}) "
      f"{first.get('error', '')}", flush=True)
if not first.get("ok"):
    os.killpg(srv.pid, 15)
    sys.exit(1)
try:
    for c in conc:
        out = asyncio.run(replay.replay(f"http://127.0.0.1:{port}", c, dur, 4242 + c, prompts,
                                        os.path.join(out_dir, f"clips-c{c}")))
        if not any(r.get("ok") for r in out["warmup"]):
            sys.exit(f"c={c}: every warm-up request failed: {out['warmup'][0].get('error')}")
        sc = replay.score(out)
        json.dump({"replay": out, "score": sc}, open(os.path.join(out_dir, f"sglang-c{c}.json"), "w"))
        per = {k: (v["n"], v["p50_s"], v["p90_s"]) for k, v in sc["per_clip"].items()}
        print(f"c={c}: {sc['requests']} clips in {sc['billed_s']} s, {sc['clips_per_s']} clips/s, "
              f"gross {sc['gross_dollars_per_dollar']}, utilization {sc['compute_utilization']}; per clip (n, p50, "
              f"p90): {per}", flush=True)
finally:
    os.killpg(srv.pid, 15)
