"""The measurement `full-test`, `bench` and the verdict run: the candidate's time against the L40's roofline, and
the selection gate. One process, one GPU. Nothing here may be changed by the candidate: the verdict runs its own
copy.

The candidate is `/app/indexer.py`'s `Indexer`:

    ix = Indexer(weights)                    # untimed (300 s limit): its own copy of the layer's indexer weights
    seq = ix.new_sequence(token_keys)        # untimed: a sequence whose first L slots hold these token keys
    sel = ix(seqs, x, c, new)                # timed: append new[b] tokens to seqs[b]; [N, 512] group ids

Timing. Every timed call gets inputs no other call has seen, with the 96 MB L2 flushed before it; a call is timed by
the host clock from a full device synchronisation before it to one after it, so work on any stream counts. A
configuration's time is the median of its calls, and its roofline that of its calls (spec.roofline_ms: a function
of the call's shape only). A bucket's time and roofline are the sums over its configurations; the bucket's roofline
fraction is roofline / time, and the score (`roofline_fraction`) is the geometric mean over every (layer, bucket).
Decode configurations time REPS consecutive steps on the same sequences (each step appends one token to each);
prefill repetitions each start from the context as loaded.

The gate. One timed call per configuration, chosen at random after the timing, is checked, and so are extra calls
(unaligned contexts, a 1-token prefill, scaled inputs, mixed decode and prefill on one sequence, the longest
context). Every query's 512 ids must be distinct, include its own group (slot // 4), and otherwise name complete
groups before it. Its recall, the share of the exact reference's 511 best groups it selected, must be at least
RECALL_MIN, and the mean recall over every checked query of the measurement at least RECALL_MEAN (decode calls:
every query; prefill: a random sample of up to SAMPLE queries). Calibrated by tools/calib_recall.py on layer 9 at
8K-128K: FP8 e4m3 with a scale per vector (with or without SGLang's Hadamard rotation) has a worst query at 0.91
and means of 0.94-0.98; e5m2 0.83 / 0.87-0.94; FP4 0.68 / 0.77-0.89; 15 of 16 heads 0.03 / 0.42-0.92.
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

RECALL_MIN = 0.85      # per query: share of the reference's 511 best groups selected
RECALL_MEAN = 0.93     # over every checked query of the measurement
SAMPLE = 256           # prefill queries checked per checked call
INIT_LIMIT_S = 300.0
FLUSH_BYTES = 256 << 20


def load_module(path: str, name: str):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def geomean(v):
    return math.exp(sum(math.log(a) for a in v) / len(v)) if v and all(a > 0 for a in v) else 0.0


def _timed(fn, flush):
    flush.zero_()
    _sync()
    t0 = _clock()
    y = fn()
    _sync()
    return y, (_clock() - t0) / 1e6


class Seq:
    """The grader's own copy of a sequence: its token keys (exact) and the candidate's state for it."""

    def __init__(self, ix, tk: torch.Tensor):
        self.tk = tk
        self.state = ix.new_sequence(tk.clone())

    @property
    def length(self) -> int:
        return self.tk.shape[0]


def check(w, seqs: list[Seq], lengths: list[int], x, c, new: list[int], y, what: str, res: dict,
          pick: random.Random) -> bool:
    """Check one call's selections: `lengths` are the sequences' lengths before the call, and seqs[b].tk already
    holds the call's new token keys. Records the check in res['checks']; returns True when it holds."""
    N = sum(new)
    chk = {"what": what, "queries": N}
    res["checks"].append(chk)
    if not isinstance(y, torch.Tensor) or y.shape != (N, spec.GROUPS_SELECTED) or not y.is_cuda \
            or y.dtype not in (torch.int32, torch.int64):
        chk.update(ok=False, why=f"output must be a [{N}, 512] int32/int64 CUDA tensor, got "
                                 f"{getattr(y, 'shape', None)} {getattr(y, 'dtype', type(y).__name__)}")
        return False
    y = y.long()
    recalls, bad = [], []
    off = 0
    for b, s in enumerate(seqs):
        n, L = new[b], lengths[b]
        rows = list(range(n)) if n <= SAMPLE else sorted(pick.sample(range(n), SAMPLE))
        rows_t = torch.tensor(rows, device=x.device)
        slots = rows_t + L
        sel = y[off + rows_t]
        own = (slots // spec.RATIO)[:, None]
        srt = sel.sort(dim=-1).values
        distinct = bool((srt[:, 1:] != srt[:, :-1]).all())
        has_own = bool((sel == own).any(-1).all())
        others_ok = bool(((sel < own) | (sel == own)).all() & (sel >= 0).all())
        if not (distinct and has_own and others_ok):
            bad.append(f"sequence {b}: " + ", ".join(m for m, ok in (("ids repeat", distinct), ("own group missing",
                       has_own), ("an id names a group that is not complete before the query", others_ok)) if not ok))
            off += n
            continue
        ref, _, _ = spec.reference(w, s.tk[:L + n], x[off + rows_t], c[off + rows_t], slots)
        recalls.append(spec.recall(sel, ref))
        off += n
    if bad:
        chk.update(ok=False, why="invalid selection: " + "; ".join(bad[:3]))
        return False
    r = torch.cat(recalls)
    res.setdefault("_recall_sum", 0.0)
    res["_recall_sum"] += float(r.sum())
    res["_recall_n"] = res.get("_recall_n", 0) + len(r)
    chk.update(recall_min=round(float(r.min()), 4), recall_mean=round(float(r.mean()), 5),
               ok=bool(r.min() >= RECALL_MIN))
    if not chk["ok"]:
        chk["why"] = (f"recall min {chk['recall_min']} (limit {RECALL_MIN}, per query); "
                      f"{int((r < RECALL_MIN).sum())} of {len(r)} checked queries under it")
    return chk["ok"]


def run(app_dir: str, layers: list[tuple[str, int]], seed: int, buckets=None, extra=True, log=print) -> dict:
    """layers: (safetensors path, corpus seed). Returns the result dict (status 'passed' or 'failed')."""
    torch.manual_seed(seed)
    pick = random.Random(int.from_bytes(os.urandom(8), "little"))   # which calls and queries are checked
    buckets = list(range(len(workload.BUCKETS))) if buckets is None else buckets
    cfgs = workload.configs(seed)
    res = {"seed": seed, "buckets": [workload.BUCKET_NAMES[b] for b in buckets], "layers": [], "checks": [],
           "status": "failed", "why": []}
    sys.path.insert(0, app_dir)
    try:
        cand_mod = load_module(os.path.join(app_dir, "indexer.py"), "candidate_indexer")
    except Exception:
        res["why"].append("importing /app/indexer.py failed:\n" + traceback.format_exc(limit=8))
        return res
    assert torch.cuda.synchronize is _sync, "torch.cuda.synchronize was replaced"
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")

    def one_layer(li, path, cseed) -> bool:
        """Measure and check one layer; False when it failed (the reason is in res['why'])."""
        name = os.path.basename(path).split(".")[0]
        lr = {"layer": name, "buckets": []}
        res["layers"].append(lr)
        w, inp = spec.load_layer(path)
        inputs = workload.Inputs(inp, cseed)
        try:
            t0 = _clock()
            ix = cand_mod.Indexer({k: v.clone() for k, v in w.items()})
            _sync()
            lr["init_s"] = round((_clock() - t0) / 1e9, 1)
        except Exception:
            res["why"].append(f"{name}: Indexer(weights) failed:\n" + traceback.format_exc(limit=8))
            return False
        if lr["init_s"] > INIT_LIMIT_S:
            res["why"].append(f"{name}: Indexer(weights) took {lr['init_s']} s (limit {INIT_LIMIT_S:.0f} s)")
            return False
        log(f"{name}: candidate ready in {lr['init_s']} s")

        def call(seqs, x, c, new, timed=True):
            lengths = [s.length for s in seqs]
            fn = lambda: ix([s.state for s in seqs], x, c, list(new))
            y, ms = _timed(fn, flush) if timed else (fn(), 0.0)
            off = 0
            for s, n in zip(seqs, new):              # the grader's exact copy of the new token keys
                s.tk = torch.cat((s.tk, spec.token_keys(w, x[off:off + n])))
                off += n
            return y, ms, lengths

        for b in buckets:
            bname, kind = workload.BUCKETS[b][0], workload.BUCKETS[b][1]
            br = {"bucket": bname, "configs": [], "cand_ms": 0.0, "roofline_ms": 0.0}
            for k, cfg in enumerate(cfgs[b]):
                key = seed * 1_000_003 + li * 7919 + b * 104_729 + k * 31
                ctx = [inputs.context(w, L, key + 13 * j) for j, L in enumerate(cfg["contexts"])]
                new, reps = cfg["new"], workload.REPS[kind]
                r_check = pick.randrange(reps)
                times = []
                try:
                    if kind == "decode":
                        seqs = [Seq(ix, t) for t in ctx]
                        xw, cw = inputs.draw(len(seqs), key + 997)
                        call(seqs, xw, cw, new, timed=False)             # warm-up step (JIT, graphs): untimed
                        for r in range(reps):
                            x, c = inputs.draw(sum(new), key + r)
                            xb, cb = (x.clone(), c.clone()) if r == r_check else (None, None)
                            y, ms, lengths = call(seqs, x, c, new)
                            times.append(ms)
                            if r == r_check:
                                if not (torch.equal(x, xb) and torch.equal(c, cb)):
                                    res["why"].append(f"{name} {bname}: the candidate modified its input")
                                if not check(w, seqs, lengths, xb, cb, new, y, f"{name} {bname} timed step {r}", res,
                                             pick):
                                    res["why"].append(f"{name} {bname}: {res['checks'][-1]['why']}")
                            del y
                        rf = [spec.roofline_ms(new, [L + 1 + r for L in cfg["contexts"]]) for r in range(reps)]
                    else:
                        wseq = [Seq(ix, ctx[0])]
                        xw, cw = inputs.draw(new[0], key + 997)
                        call(wseq, xw, cw, new, timed=False)              # warm-up chunk on its own sequence
                        del wseq
                        for r in range(reps):
                            seqs = [Seq(ix, ctx[0])]
                            x, c = inputs.draw(new[0], key + r)
                            xb, cb = (x.clone(), c.clone()) if r == r_check else (None, None)
                            y, ms, lengths = call(seqs, x, c, new)
                            times.append(ms)
                            if r == r_check:
                                if not (torch.equal(x, xb) and torch.equal(c, cb)):
                                    res["why"].append(f"{name} {bname}: the candidate modified its input")
                                if not check(w, seqs, lengths, xb, cb, new, y, f"{name} {bname} timed rep {r}", res,
                                             pick):
                                    res["why"].append(f"{name} {bname}: {res['checks'][-1]['why']}")
                            del y, seqs
                        rf = [spec.roofline_ms(new, cfg["contexts"])] * reps
                except Exception:
                    res["why"].append(f"{name} {bname} config {k}: the candidate raised:\n"
                                      + traceback.format_exc(limit=8))
                    return False
                cms, rms = statistics.median(times), statistics.median(rf)
                br["configs"].append({"contexts": cfg["contexts"] if len(cfg["contexts"]) <= 4 else
                                      [min(cfg["contexts"]), max(cfg["contexts"])], "new": new[0] if kind == "prefill"
                                      else 1, "batch": len(new), "cand_ms": round(cms, 4), "roofline_ms": round(rms, 4)})
                br["cand_ms"] += cms
                br["roofline_ms"] += rms
                del ctx
                gc.collect()
            br["fraction"] = round(br["roofline_ms"] / br["cand_ms"], 5) if br["cand_ms"] > 0 else 0.0
            br["cand_ms"], br["roofline_ms"] = round(br["cand_ms"], 4), round(br["roofline_ms"], 4)
            lr["buckets"].append(br)
            log(f"  {bname:26s} yours {br['cand_ms']:10.3f} ms  roofline {br['roofline_ms']:8.3f} ms  "
                f"fraction {br['fraction']:.4f}")
        if extra:
            k0 = seed * 1_000_003 + li * 7919 + 7
            try:
                # unaligned contexts: the own group 1-4 slots full
                seqs = [Seq(ix, inputs.context(w, L, k0 + L)) for L in (8192, 8193, 8194, 8195)]
                x, c = inputs.draw(4, k0 + 1)
                y, _, lengths = call(seqs, x, c, [1] * 4, timed=False)
                _sync()
                if not check(w, seqs, lengths, x, c, [1] * 4, y, f"{name} decode, contexts 8192-8195", res, pick):
                    res["why"].append(f"{name} unaligned decode: {res['checks'][-1]['why']}")
                # a 1-token prefill, then a 4097-token prefill on an unaligned context
                for L, n, what in ((8191, 1, "prefill of 1 token at 8191"), (10001, 4097, "prefill of 4097 at 10001")):
                    seqs = [Seq(ix, inputs.context(w, L, k0 + 2 * L))]
                    x, c = inputs.draw(n, k0 + n)
                    y, _, lengths = call(seqs, x, c, [n], timed=False)
                    _sync()
                    if not check(w, seqs, lengths, x, c, [n], y, f"{name} {what}", res, pick):
                        res["why"].append(f"{name} {what}: {res['checks'][-1]['why']}")
                # inputs x8; then mixed use of one sequence: 3 decode steps and a 300-token prefill
                seqs = [Seq(ix, inputs.context(w, L, k0 + 3 * L)) for L in (12000, 30000)]
                x, c = inputs.draw(2, k0 + 5, scale=8.0)
                y, _, lengths = call(seqs, x, c, [1, 1], timed=False)
                _sync()
                if not check(w, seqs, lengths, x, c, [1, 1], y, f"{name} decode, inputs x8", res, pick):
                    res["why"].append(f"{name} inputs x8: {res['checks'][-1]['why']}")
                one = seqs[:1]
                for i in range(3):
                    x, c = inputs.draw(1, k0 + 11 + i)
                    call(one, x, c, [1], timed=False)
                x, c = inputs.draw(300, k0 + 17)
                y, _, lengths = call(one, x, c, [300], timed=False)
                _sync()
                if not check(w, one, lengths, x, c, [300], y, f"{name} prefill of 300 after 3 decode steps", res, pick):
                    res["why"].append(f"{name} mixed use: {res['checks'][-1]['why']}")
                del seqs, one
                # the longest context
                seqs = [Seq(ix, inputs.context(w, 131072, k0 + 19))]
                x, c = inputs.draw(1, k0 + 23)
                y, _, lengths = call(seqs, x, c, [1], timed=False)
                _sync()
                if not check(w, seqs, lengths, x, c, [1], y, f"{name} decode at 131072", res, pick):
                    res["why"].append(f"{name} longest context: {res['checks'][-1]['why']}")
                del seqs
            except Exception:
                res["why"].append(f"{name} extra checks: the candidate raised:\n" + traceback.format_exc(limit=8))
                return False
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
    rs = [c for c in res["checks"] if "recall_min" in c]
    res["recall_min"] = min((c["recall_min"] for c in rs), default=None)
    n = res.pop("_recall_n", 0)
    res["recall_mean"] = round(res.pop("_recall_sum", 0.0) / n, 5) if n else None
    res["recall_queries"] = n
    if n and res["recall_mean"] < RECALL_MEAN:
        res["why"].append(f"recall: the mean over {n} checked queries is {res['recall_mean']} (limit {RECALL_MEAN})")
    res["status"] = "passed" if not res["why"] else "failed"
    return res


def summary(res: dict) -> str:
    if res["status"] == "passed":
        per = ", ".join(f"{lr['layer']} {lr['roofline_fraction']:.4f}" for lr in res["layers"])
        return (f"PASSED: roofline_fraction={res['roofline_fraction']:.4f} ({per}; recall min {res['recall_min']}, "
                f"mean {res['recall_mean']})")
    return "FAILED: " + "; ".join(w.splitlines()[0] for w in res["why"][:4])


def save(res: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
