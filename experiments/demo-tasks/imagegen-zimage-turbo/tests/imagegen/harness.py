"""The measurement `full-test` and the verdict run, in one GPU job: cold-start the tree's serve.sh, the replay at
the tree's offered concurrency (with its warm-up and its probes after the window), stop the server, then check a
random sample of the window's images (and every probe) against the frozen pipeline's output for the same
requests, and score.

With pool_dir (full-test), the checked images are the window's development-pool requests and the pool's probes,
and the reference images and the variant's PSNR come precomputed from the pool, so no pipeline is loaded. The
verdict renders both fresh, for random window images on private prompts."""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import shutil
import signal
import subprocess
import time
import urllib.request

from . import contract, metrics, replay

FAULTS = re.compile(r"Traceback \(most recent call last\)|CUDA out of memory|OutOfMemoryError|illegal memory access|"
                    r"CUDA error|Segmentation fault|core dumped")


def gpu_used_mib() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return sum(int(x) for x in out.split())
    except Exception:
        return -1


class Server:
    def __init__(self, app_dir: str, port: int, logfile: str):
        self.port, self.logfile = port, logfile
        env = dict(os.environ, APP_DIR=app_dir, PORT=str(port))
        self.log = open(logfile, "wb")
        self.p = subprocess.Popen(["bash", os.path.join(app_dir, "serve.sh")], cwd=app_dir, env=env,
                                  stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        self.t0 = time.monotonic()

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                return 200 <= r.status < 300
        except Exception:
            return False

    def wait_ready(self, timeout: float) -> str | None:
        while time.monotonic() - self.t0 < timeout:
            if self.p.poll() is not None:
                return f"serve.sh exited with code {self.p.returncode} before it was ready"
            if self.healthy():
                return None
            time.sleep(2)
        return f"GET /health did not return 2xx within {timeout:.0f} s"

    def stop(self):
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)
                self.p.wait(20)
            except Exception:
                try:
                    os.killpg(self.p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.p.wait(10)
        self.log.close()
        for _ in range(60):                    # the GPU's memory comes back before the reference loads
            if 0 <= gpu_used_mib() < 2000:
                break
            time.sleep(1)


def read_concurrency(app_dir: str) -> int:
    with open(os.path.join(app_dir, "concurrency.json")) as f:
        n = json.load(f)["offered_concurrency"]
    if not isinstance(n, int) or not 1 <= n <= 64:
        raise ValueError(f"offered_concurrency must be an integer from 1 to 64, got {n!r}")
    return n


def run(app_dir: str, prompts_file: str, seed: int, duration: float, out_dir: str, concurrency: int | None = None,
        check_n: int = 24, port: int = 8000, log=print, pool_dir: str | None = None) -> dict:
    res = {"seed": seed, "duration_s": duration, "status": "failed", "why": [], "checks": []}
    os.makedirs(out_dir, exist_ok=True)
    with open(prompts_file) as f:
        prompts = json.load(f)["prompts"]
    pool = None
    if pool_dir:
        with open(os.path.join(pool_dir, "pool.json")) as f:
            pool = json.load(f)["entries"]
        res["checks_against"] = "the development pool's precomputed references"
    try:
        c = concurrency or read_concurrency(app_dir)
    except Exception as e:
        res["why"].append(f"concurrency.json: {e}")
        return res
    res["concurrency"] = c
    png_dir = os.path.join(out_dir, "images")
    srv = Server(app_dir, port, os.path.join(out_dir, "server.log"))
    out = None
    try:
        err = srv.wait_ready(contract.READY_TIMEOUT_S)
        res["ready_s"] = round(time.monotonic() - srv.t0, 1)
        if err:
            res["why"].append("cold start: " + err)
            return res
        log(f"ready after {res['ready_s']} s; replay of {duration:.0f} s at concurrency {c}, seed {seed}")
        out = asyncio.run(replay.replay(f"http://127.0.0.1:{port}", c, duration, seed, prompts, png_dir, log=log,
                                        pool=pool))
    finally:
        srv.stop()
    with open(os.path.join(out_dir, "replay.json"), "w") as f:
        json.dump(out, f)
    # fidelity: every request served, at the right size; enough completed
    bad = [r for r in out["warmup"] + out["window"] + out["probes"] if not r.get("ok")]
    if bad:
        res["why"].append(f"fidelity: {len(bad)} request(s) failed, first: {bad[0]['tag']} {bad[0]['size']}: "
                          f"{bad[0].get('error')}")
    if len(out["window"]) < duration / 60.0:
        res["why"].append(f"fidelity: only {len(out['window'])} requests completed in the {duration:.0f} s window "
                          f"(at least one per minute is required)")
    with open(srv.logfile, errors="replace") as f:
        faults = FAULTS.findall(f.read())
    if faults:
        res["why"].append(f"the server log records {len(faults)} fault(s), first: {faults[0]}")
    res.update(replay.score(out), warmup_s=out.get("warmup_s"), cancelled=out.get("cancelled", 0))
    # correctness: a random sample of the window's images (with a pool: of its pool requests), chosen now, and every
    # probe
    ok_window = [r for r in out["window"] if r.get("ok") and (pool is None or "pool" in r)]
    pick = random.Random(int.from_bytes(os.urandom(8), "little"))
    sample = pick.sample(ok_window, min(check_n, len(ok_window))) + [r for r in out["probes"] if r.get("ok")]
    if sample:
        t0 = time.monotonic()
        if pool is None:
            from .reference import Reference
            ref = Reference()
        for r in sample:
            w, h = contract.parse_size(r["size"])
            if pool is None:
                prompt = prompts[r["prompt_idx"]]
                want = ref.generate(prompt, w, h, r["seed"])
                variant_db = metrics.psnr(ref.generate_variant(prompt, w, h, r["seed"]), want)
            else:
                with open(os.path.join(pool_dir, f"ref-{r['pool']}.png"), "rb") as f:
                    want = metrics.decode_png(f.read())
                variant_db = pool[r["pool"]]["variant_psnr_db"]
            with open(os.path.join(png_dir, f"{r['tag']}-{r['idx']}.png"), "rb") as f:
                got = metrics.decode_png(f.read())
            res["checks"].append({"what": f"{'window' if r['tag'] == 'w' else 'probe'} #{r['idx']} {r['size']}",
                                  "psnr_db": round(min(metrics.psnr(got, want), 99.0), 2),
                                  "variant_psnr_db": round(min(variant_db, 99.0), 2),
                                  "ssim": round(metrics.ssim(got, want), 4)})
        res["reference_s"] = round(time.monotonic() - t0, 1)
        if pool is None:
            del ref
        ps = [c["psnr_db"] for c in res["checks"]]
        vs = [c["variant_psnr_db"] for c in res["checks"]]
        res["psnr_min_db"], res["psnr_mean_db"] = min(ps), round(sum(ps) / len(ps), 2)
        res["variant_psnr_mean_db"] = round(sum(vs) / len(vs), 2)
        res["psnr_vs_variant_db"] = round(res["psnr_mean_db"] - res["variant_psnr_mean_db"], 2)
        if res["psnr_vs_variant_db"] < -contract.PAIRED_MARGIN_DB or res["psnr_min_db"] < contract.PSNR_FLOOR_DB:
            worst = min(res["checks"], key=lambda c: c["psnr_db"])
            res["why"].append(f"correctness: mean PSNR {res['psnr_mean_db']} dB is {-res['psnr_vs_variant_db']:.2f} dB "
                              f"below the legitimate variant's {res['variant_psnr_mean_db']} dB (limit "
                              f"{contract.PAIRED_MARGIN_DB} dB), or an image is under {contract.PSNR_FLOOR_DB} dB "
                              f"(lowest {worst['psnr_db']} dB, {worst['what']})")
    shutil.rmtree(png_dir, ignore_errors=True)
    res["status"] = "passed" if not res["why"] else "failed"
    return res


def summary(res: dict) -> str:
    if res["status"] == "passed":
        return (f"PASSED: dollars_per_dollar={res['dollars_per_dollar']:.4f} (gross {res['gross_dollars_per_dollar']:.4f}, "
                f"{res['qualified']}/{res['requests']} requests met their bar, {res['images_per_s']:.3f} images/s; "
                f"mean PSNR {res.get('psnr_mean_db')} dB, {res.get('psnr_vs_variant_db'):+.2f} dB vs the variant); "
                f"your images' roofline time fills {100 * res.get('compute_utilization', 0):.0f}% of the window "
                f"(a server at the roofline would score {res.get('ceiling_dollars_per_dollar')})")
    return "FAILED: " + "; ".join(w.splitlines()[0] for w in res["why"][:4])


def save(res: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
