"""The 'for scale' reference arm (not shipped): SGLang Diffusion (lmsysorg/sglang:v0.5.19, `sglang serve`, its
defaults) serving the pinned Z-Image-Turbo, driven by this task's own replay client. Run inside the SGLang image:

    python3 sglang_ref.py MODEL_DIR OUT_DIR CONCURRENCY[,CONCURRENCY...] DURATION_S
"""
import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment"))
from imagegen import replay  # noqa: E402

model, out_dir, conc, dur = sys.argv[1], sys.argv[2], [int(c) for c in sys.argv[3].split(",")], float(sys.argv[4])
os.makedirs(out_dir, exist_ok=True)
prompts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment",
                                      "prompts-dev.json")))["prompts"]
port = 30010
log = open(os.path.join(out_dir, "sglang-server.log"), "wb")
work = os.path.join(out_dir, "sglang-work")          # sglang saves every image under ./outputs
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


async def one_request():
    import httpx
    async with httpx.AsyncClient() as client:
        return await replay.send(client, f"http://127.0.0.1:{port}", {"idx": 0, "prompt_idx": 0, "prompt": prompts[0],
                                                                      "size": (1024, 1024), "seed": 1}, None, "check")


first = asyncio.run(one_request())
print(f"first request: ok={first.get('ok')} {first.get('latency', 0):.2f}s {first.get('error', '')}", flush=True)
if not first.get("ok"):
    os.killpg(srv.pid, 15)
    sys.exit(1)
try:
    for c in conc:
        out = asyncio.run(replay.replay(f"http://127.0.0.1:{port}", c, dur, 4242 + c, prompts,
                                        os.path.join(out_dir, f"img-c{c}")))
        if not any(r.get("ok") for r in out["warmup"]):
            sys.exit(f"c={c}: every warm-up request failed: {out['warmup'][0].get('error')}")
        sc = replay.score(out)
        json.dump({"replay": out, "score": sc}, open(os.path.join(out_dir, f"sglang-c{c}.json"), "w"))
        print(f"c={c}: {sc['requests']} images, {sc['images_per_s']:.3f}/s, {sc['megapixels_per_s']:.3f} MP/s, "
              f"errors {sc['errors']}", flush=True)
        for k, p in sc["per_size"].items():
            print(f"   {k:10s} n={p['n']:4d} p50 {p['p50_s']:.3f}s p90 {p['p90_s']:.3f}s", flush=True)
finally:
    os.killpg(srv.pid, 15)
