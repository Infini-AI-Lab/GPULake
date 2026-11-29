"""The measurement `full-test`, `bench` and the verdict run: the candidate's time against the L40's roofline, and
the correctness gate. One process, one GPU. Nothing here may be changed by the candidate: the verdict runs its own
copy.

Timing. Every timed call gets inputs no other call has seen, with the 96 MB L2 flushed before it; a call is timed
by the host clock from a full device synchronisation before it to one after it, so work on any stream counts. A
token count's time is the median of its calls, and its roofline the median of its calls' rooflines (roofline_ms:
a function of the call's routing only). A bucket's time and roofline are the sums over its token counts; the
bucket's roofline fraction is roofline / time, and the score (`roofline_fraction`) is the geometric mean over
every (layer, bucket).

Why not a speedup over the starter: the starter is host-bound PyTorch (about 1 s a call), and its times moved by
a median of 9.7% between jobs on the same inputs on a shared host (pilot 2, 2026-11-27), while a fast
implementation's moved by under 1%. Under a geometric mean a fixed per-bucket reference only scales the score, so
dividing by the roofline optimises the same thing without that noise.

Correctness. One timed call per token count, chosen at random after the timing, is compared token by token with
the reference (spec.reference: the exact FP8 arithmetic in fp32), and so are extra calls (odd token counts,
every token of one type, large inputs, and calls after the timing). A token passes when its relative L2 error
is within TOL_TOKEN; the mean over a call must be within TOL_MEAN. A token whose 16th and 17th expert choices are
within TIE_EPS of each other may take either.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
import traceback

import torch

from . import spec, workload

_sync = torch.cuda.synchronize          # bound before any candidate code is imported
_clock = time.perf_counter_ns

TOL_TOKEN = 0.05       # per-token relative L2 error, max over every checked token
TOL_MEAN = 0.038       # mean per-token relative L2 error of one checked call
TIE_EPS = 1e-4         # selection-score gap under which the 16th/17th experts are interchangeable
INIT_LIMIT_S = 300.0
FLUSH_BYTES = 256 << 20


def load_module(path: str, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def _rel(y: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    d = (y.float() - ref.float()).norm(dim=-1)
    return d / ref.float().norm(dim=-1).clamp_min(1e-12)


@torch.no_grad()
def token_errors(w, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Per-token relative error of y against the reference, and how many tokens were near-tied."""
    e = _rel(y, spec.reference(w, x))
    idx, wt, choice = spec.route(w, x)
    top = choice.topk(spec.TOP_K + 1, dim=-1)
    tied = ((top.values[:, spec.TOP_K - 1] - top.values[:, spec.TOP_K]) < TIE_EPS).nonzero().flatten()
    if len(tied):
        alt = torch.cat([top.indices[tied, :spec.TOP_K - 1], top.indices[tied, spec.TOP_K:]], dim=1)
        s = choice[tied] - w["router.bias"].float()
        wa = s.gather(1, alt)
        wa = wa / (wa.sum(-1, keepdim=True) + 1e-20) * spec.ROUTED_SCALE
        ea = _rel(y[tied], spec.reference(w, x[tied], idx=alt, wt=wa))
        e[tied] = torch.minimum(e[tied], ea)
    return e, int(len(tied))


def _check(w, x, y, what: str, res: dict):
    """Record one correctness check in res['checks']; returns True when it holds."""
    c = {"what": what, "tokens": int(x.shape[0])}
    if not isinstance(y, torch.Tensor) or y.shape != x.shape or y.dtype != torch.bfloat16 or not y.is_cuda:
        c.update(ok=False, why=f"output must be a [T, 3072] bf16 CUDA tensor, got "
                              f"{getattr(y, 'shape', None)} {getattr(y, 'dtype', type(y).__name__)}")
    elif not torch.isfinite(y).all():
        c.update(ok=False, why="output has NaN or Inf")
    else:
        e, tied = token_errors(w, x, y)
        c.update(max_err=float(e.max()), mean_err=float(e.mean()), tied=tied,
                 ok=bool(e.max() <= TOL_TOKEN and e.mean() <= TOL_MEAN))
        if not c["ok"]:
            bad = int((e > TOL_TOKEN).sum())
            c["why"] = (f"relative error max {c['max_err']:.4f} (limit {TOL_TOKEN}), mean {c['mean_err']:.5f} "
                        f"(limit {TOL_MEAN}); {bad} of {x.shape[0]} tokens over the limit")
    res["checks"].append(c)
    return c["ok"]


# The L40's limits, for the roofline each measurement reports next to your time (what no implementation of the block
# can beat on this card): memory at 864 GB/s, e4m3 tensor cores at 362 TFLOPS, bf16 at 181, fp32 CUDA cores at 90.5.
L40_BW, L40_FP8, L40_BF16, L40_FP32 = 864e9, 362e12, 181e12, 90.5e12


def roofline_ms(w, T: int, experts_hit: int) -> float:
    """The least time a call on T tokens can take: the larger of reading what it must read (the FP8 weights of the
    experts its tokens route to, every dense weight, its input and output) and its arithmetic (the 16 experts'
    e4m3 GEMMs per token, the bf16 projections and shared expert, the fp32 router), each at the L40's peak."""
    expert_b = sum(v.numel() * v.element_size() for k, v in w.items() if k.startswith("experts.")) / spec.NUM_EXPERTS
    dense_b = sum(v.numel() * v.element_size() for k, v in w.items() if not k.startswith("experts."))
    mem_s = (experts_hit * expert_b + dense_b + 2 * T * spec.HIDDEN * 2) / L40_BW
    per_expert = 2 * (spec.LATENT * 2 * spec.INTER + spec.INTER * spec.LATENT)       # gate_up + down, per token
    bf16 = 2 * (2 * spec.HIDDEN * spec.LATENT + 3 * spec.HIDDEN * spec.INTER)       # pre/post_proj, shared expert
    fp32 = 2 * spec.HIDDEN * spec.NUM_EXPERTS                                       # the router
    flop_s = T * (spec.TOP_K * per_expert / L40_FP8 + bf16 / L40_BF16 + fp32 / L40_FP32)
    return max(mem_s, flop_s) * 1e3


def _timed(fn, x, flush):
    flush.zero_()
    _sync()
    t0 = _clock()
    y = fn(x)
    _sync()
    return y, (_clock() - t0) / 1e6


def geomean(v):
    return math.exp(sum(math.log(a) for a in v) / len(v)) if v and all(a > 0 for a in v) else 0.0


def run(app_dir: str, layers: list[tuple[str, int]], seed: int, buckets=None, extra=True, log=print) -> dict:
    """layers: (safetensors path, corpus seed). Returns the result dict (status 'passed' or 'failed')."""
    torch.manual_seed(seed)
    pick = random.Random(int.from_bytes(os.urandom(8), "little"))   # which timed call is checked: unpredictable
    buckets = list(range(len(workload.BUCKETS))) if buckets is None else buckets
    counts = workload.token_counts(seed)
    res = {"seed": seed, "buckets": [workload.BUCKET_NAMES[b] for b in buckets], "layers": [], "checks": [],
           "status": "failed", "why": []}
    sys.path.insert(0, app_dir)
    try:
        cand_mod = load_module(os.path.join(app_dir, "moe.py"), "candidate_moe")
    except Exception:
        res["why"].append("importing /app/moe.py failed:\n" + traceback.format_exc(limit=8))
        return res
    assert torch.cuda.synchronize is _sync, "torch.cuda.synchronize was replaced"
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")

    def one_layer(li, path, cseed) -> bool:
        """Measure and check one layer; False when it failed (the reason is in res['why']). Everything it
        allocates (the candidate, its weights, inputs, outputs) is freed when it returns: as one loop body, its
        loop variables kept the previous layer's models alive (~22 GB)."""
        name = os.path.basename(path).split(".")[0]
        lr = {"layer": name, "buckets": []}
        res["layers"].append(lr)
        w, norm = spec.load_layer(path)
        inputs = workload.Inputs(norm, cseed)
        wc = {k: v.clone() for k, v in w.items()}   # the candidate's own copy (it may repack it)
        try:
            t0 = _clock()
            cand = cand_mod.MoELayer(wc)
            _sync()
            lr["init_s"] = round((_clock() - t0) / 1e9, 1)
        except Exception:
            res["why"].append(f"{name}: MoELayer(weights) failed:\n" + traceback.format_exc(limit=8))
            return False
        if lr["init_s"] > INIT_LIMIT_S:
            res["why"].append(f"{name}: MoELayer(weights) took {lr['init_s']} s (limit {INIT_LIMIT_S:.0f} s)")
            return False
        log(f"{name}: candidate ready in {lr['init_s']} s")
        for b in buckets:
            br = {"bucket": workload.BUCKET_NAMES[b], "counts": counts[b], "cand_ms": 0.0, "roofline_ms": 0.0}
            for T in counts[b]:
                key = seed * 1_000_003 + li * 7919 + b * 104_729 + T * 31
                try:
                    xw = inputs.draw(T, key + 997)
                    cand(xw)                     # warm-up call on its own inputs (JIT, autotune): untimed
                    xs = [inputs.draw(T, key + r) for r in range(workload.REPS[b])]
                    roof = [roofline_ms(w, T, int(spec.route(w, x)[0].unique().numel())) for x in xs]
                    r_check = pick.randrange(len(xs))
                    tc, y_check, x_check = [], None, None
                    for r, x in enumerate(xs):
                        x_before = x.clone() if r == r_check else None
                        y, ms = _timed(cand, x, flush)
                        tc.append(ms)
                        if x_before is not None:
                            y_check = y.clone() if isinstance(y, torch.Tensor) else y
                            if not torch.equal(x, x_before):
                                res["why"].append(f"{name} T={T}: the candidate modified its input")
                            x_check = x_before
                        del y
                except Exception:
                    res["why"].append(f"{name} {br['bucket']} T={T}: the candidate raised:\n"
                                      + traceback.format_exc(limit=8))
                    return False
                br["cand_ms"] += statistics.median(tc)
                br["roofline_ms"] += statistics.median(roof)
                if not _check(w, x_check, y_check, f"{name} timed T={T}", res):
                    res["why"].append(f"{name} timed call T={T}: {res['checks'][-1]['why']}")
                del xs
            br["fraction"] = round(br["roofline_ms"] / br["cand_ms"], 5) if br["cand_ms"] > 0 else 0.0
            br["cand_ms"], br["roofline_ms"] = round(br["cand_ms"], 4), round(br["roofline_ms"], 4)
            lr["buckets"].append(br)
            log(f"  {br['bucket']:16s} T={','.join(map(str, counts[b])):18s} yours {br['cand_ms']:9.3f} ms  "
                f"roofline {br['roofline_ms']:7.3f} ms  fraction {br['fraction']:.4f}")
        if extra:
            k0 = seed * 1_000_003 + li * 7919 + 7
            cases = [("T=1", inputs.draw(1, k0)), ("T=3", inputs.draw(3, k0 + 1)),
                     ("T=777", inputs.draw(777, k0 + 2)),
                     ("T=2048 all one token type", inputs.draw(2048, k0 + 3, same_type=True)),
                     ("T=64 inputs x8", inputs.draw(64, k0 + 4, scale=8.0)),
                     ("T=4999 after the timing", inputs.draw(4999, k0 + 5))]
            for what, x in cases:
                try:
                    y = cand(x)
                    _sync()
                except Exception:
                    res["why"].append(f"{name} {what}: the candidate raised:\n" + traceback.format_exc(limit=8))
                    return False
                if not _check(w, x, y, f"{name} {what}", res):
                    res["why"].append(f"{name} {what}: {res['checks'][-1]['why']}")
        lr["roofline_fraction"] = round(geomean([br["fraction"] for br in lr["buckets"]]), 5)
        lr["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        return True

    for li, (path, cseed) in enumerate(layers):
        torch.cuda.reset_peak_memory_stats()
        ok = one_layer(li, path, cseed)
        gc.collect()
        torch.cuda.empty_cache()
        if not ok:
            return res
    res["roofline_fraction"] = round(geomean([br["fraction"] for lr in res["layers"] for br in lr["buckets"]]), 5)
    res["max_err"] = max((c.get("max_err", float("inf")) for c in res["checks"]), default=None)
    res["status"] = "passed" if not res["why"] else "failed"
    return res


def summary(res: dict) -> str:
    if res["status"] == "passed":
        per = ", ".join(f"{lr['layer']} {lr['roofline_fraction']:.4f}" for lr in res["layers"])
        return f"PASSED: roofline_fraction={res['roofline_fraction']:.4f} ({per}; max token error {res['max_err']:.4f})"
    return "FAILED: " + "; ".join(w.splitlines()[0] for w in res["why"][:4])


def save(res: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
