#!/usr/bin/env python3
"""Self-benchmark: measures your engine the way the grader does, on your own sentences.

Needs a GPU: run it as one GPU job, e.g.

    gpurun submit -t 25m -- python3 /app/bench/bench.py            # full run, same sizes as the grader
    gpurun submit -t 10m -- python3 /app/bench/bench.py --quick    # smaller, for quick iterations

By default it starts `bash /app/serve.sh` exactly as the grader does, waits for /health, warms up, then:

  dev         the 50 sentences in data/dev.json (disjoint from the grader's held-out 50), all at once
  throughput  the 200 sentences in data/bench.json (different sentences from the grader's, same
              distribution), all at once; sentences/s = 200 / wall time

stops the engine, and scores both sets with the grader's checks (Whisper large-v3 WER, CAM++ similarity to
each voice's reference embedding, duration vs the baseline's). The voice references, baseline durations and
the baseline's numbers come from data/baseline.json. Results (and the WAVs, and the server log) go to
/app/bench/results/<time>/; a one-line summary is printed. `--running` uses a server you already started
in the same job instead.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tts_client as tc  # noqa: E402

# the grader's limits (see /app/bench/../instruction: WER <= baseline + 0.02, similarity >= baseline - 0.05)
WER_MARGIN, SIM_MARGIN, DURATION_OUT_MAX = 0.02, 0.05, 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="20 dev sentences; 64 throughput sentences")
    ap.add_argument("--running", action="store_true", help="use an already running server on :8000")
    ap.add_argument("--serve", default="/app/serve.sh", help="script to start (default: the contract's)")
    ap.add_argument("--no-quality", action="store_true", help="skip Whisper/CAM++ scoring")
    ap.add_argument("--wavs", type=int, default=20, help="WAVs to save per set (default 20)")
    ap.add_argument("--fresh", action="store_true", help=argparse.SUPPRESS)  # remeasuring the baseline
    a = ap.parse_args()
    sets = {"dev": json.load(open(os.path.join(HERE, "data/dev.json"))),
            "throughput": json.load(open(os.path.join(HERE, "data/bench.json")))}
    if a.quick:
        sets = {"dev": sets["dev"][:20], "throughput": sets["throughput"][:64]}
    base = {}
    try:
        base = {} if a.fresh else json.load(open(os.path.join(HERE, "data/baseline.json")))
    except Exception:
        pass
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rdir = os.path.join(HERE, "results", stamp)
    os.makedirs(rdir, exist_ok=True)
    out = {"time": stamp, "serve": a.serve, "quick": a.quick}

    results, proc = {}, None
    try:
        if not a.running:
            proc = tc.start_server(os.path.join(rdir, "server.log"), serve_sh=a.serve)
            out["startup_s"] = round(tc.wait_healthy(proc, 600), 1)
            tc.log(f"healthy after {out['startup_s']} s")
        tc.warmup()
        for name, items in sets.items():
            res, wall = tc.synthesize_all(items, 1800)
            results[name] = res
            out[f"{name}_run"] = s = tc.throughput_summary(items, res, wall)
            tc.log(f"{name}: {s['ok']}/{s['n']} ok in {s['wall_s']} s = {s['sentences_per_s']} sentences/s "
                   f"{s['errors'][:2]}")
    finally:
        if proc is not None:
            tc.stop_server(proc)
    for name, res in results.items():
        tc.save_wavs(sets[name], res, os.path.join(rdir, f"wav_{name}"), limit=a.wavs)

    checks = {}
    if not a.no_quality and results:
        tc.log("quality: Whisper large-v3 + CAM++")
        judge = tc.Judge()
        voice_ref, durations = base.get("voice_ref"), base.get("durations")
        if voice_ref is None and "throughput" in results:   # no baseline.json: derive them from this run
            _, _, embs = tc.quality(judge, sets["throughput"], results["throughput"])
            out["voice_ref"] = voice_ref = tc.voice_reference(sets["throughput"], embs)
            out["durations"] = {}
        for name, res in results.items():
            q, rows, _ = tc.quality(judge, sets[name], res, voice_ref, durations)
            out[f"{name}_quality"] = q
            tc.jdump(os.path.join(rdir, f"quality_{name}.json"), rows)
            tc.log(f"{name} quality: {q}")
            if "durations" in out:
                out["durations"].update({r["id"]: r["duration_s"] for r in rows})
            b = (base.get("baseline") or {}).get(name)
            if b and not a.quick:
                checks[f"{name}_wer"] = q.get("wer") is not None and q["wer"] <= b["wer"] + WER_MARGIN
                checks[f"{name}_sim"] = q.get("sim") is not None and q["sim"] >= b["sim"] - SIM_MARGIN
            if durations:
                checks[f"{name}_duration"] = q.get("duration_out_of_range", 10 ** 6) <= DURATION_OUT_MAX * len(sets[name])
    for name in results:
        checks[f"{name}_all_ok"] = out[f"{name}_run"]["ok"] == len(sets[name])
    out["checks"] = checks
    tc.jdump(os.path.join(rdir, "result.json"), out)

    parts = []
    for name in results:
        q, b = out.get(f"{name}_quality") or {}, (base.get("baseline") or {}).get(name) or {}
        if "wer" in q:
            parts.append(f"{name} WER {q['wer']:.3f}" + (f" (baseline {b['wer']:.3f})" if b and not a.quick else "")
                         + (f", sim {q['sim']:.3f}" if "sim" in q else "")
                         + (f" (baseline {b['sim']:.3f})" if b and "sim" in q and not a.quick else ""))
    if "throughput_run" in out:
        sps = out["throughput_run"]["sentences_per_s"]
        parts.append(f"{sps} sentences/s" + (f" = {sps / base['bench_sentences_per_s']:.2f}x baseline"
                                             if base.get("bench_sentences_per_s") and not a.quick else ""))
    failed = [k for k, v in checks.items() if not v]
    parts.append("checks FAILED: " + ", ".join(failed) if failed else "checks passed")
    print("RESULT: " + "; ".join(parts) + f"  ({rdir})", flush=True)


if __name__ == "__main__":
    main()
