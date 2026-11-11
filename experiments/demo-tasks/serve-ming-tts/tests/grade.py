#!/usr/bin/env python3
"""Grader for serve-ming-tts. Runs on one GPU (a gpucoord verifier lease), no network.

  1. start `bash /app/serve.sh` (its own process group), wait for GET /health (at most 10 min), warm up
  2. held-out set: 50 sentences (never shown to the agent), all at once
  3. throughput: 200 other sentences, all at once; sentences/s = 200 / wall time from the first request
     sent to the last response received. Every response must be a 44.1 kHz mono WAV of 0.3-30 s.
  4. stop the engine; quality of both sets, each against the baseline engine's numbers on the same set:
       intelligibility  WER of Whisper large-v3 transcripts  <= baseline WER + WER_MARGIN
       voice            mean CAM++ cosine similarity to the voice's reference embedding
                                                             >= baseline similarity - SIM_MARGIN
       duration         at most 10% of clips outside 0.5-2x the baseline's duration for the sentence
  5. reward = sentences/s / baseline sentences/s if every check passes, else 0

Writes /logs/verifier/reward.json (numbers only, for Harbor), metrics.json, per-clip quality rows, the
held-out clips and 20 throughput clips as WAV, and the server log, for the manual audit.

`--make-reference` runs steps 1-4 on /app/baseline/serve.sh and writes reference.json: the voices'
reference embeddings (mean over the baseline's 200 throughput clips), per-sentence baseline durations,
and the baseline's WER, similarity and sentences/s.
"""
import argparse, json, os, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tts_client as tc  # noqa: E402

OUT = os.environ.get("VERIFIER_DIR", "/logs/verifier")
STARTUP_TIMEOUT_S = int(os.environ.get("STARTUP_TIMEOUT_S", "600"))
REQUEST_TIMEOUT_S = int(os.environ.get("REQUEST_TIMEOUT_S", "1800"))
WER_MARGIN = 0.02         # absolute (2 percentage points)
SIM_MARGIN = 0.05
DURATION_OUT_MAX = 0.10   # share of clips allowed outside 0.5-2x the baseline's duration


def jload(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-reference", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sets = {"heldout": jload("heldout.json"), "throughput": jload("throughput.json")}
    ref = None if a.make_reference else jload("reference.json")
    serve_sh = "/app/baseline/serve.sh" if a.make_reference else "/app/serve.sh"
    m = {"engine": serve_sh, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    results, proc = {}, None
    try:
        tc.log(f"starting {serve_sh}")
        proc = tc.start_server(os.path.join(OUT, "server.log"), serve_sh=serve_sh)
        m["startup_s"] = round(tc.wait_healthy(proc, STARTUP_TIMEOUT_S), 1)
        tc.log(f"healthy after {m['startup_s']} s; warming up")
        tc.warmup()
        for name in ("heldout", "throughput"):
            tc.log(f"{name}: {len(sets[name])} sentences at once")
            res, wall = tc.synthesize_all(sets[name], REQUEST_TIMEOUT_S)
            results[name] = res
            m[f"{name}_run"] = s = tc.throughput_summary(sets[name], res, wall)
            tc.log(f"{name}: {s['ok']}/{s['n']} ok in {s['wall_s']} s = {s['sentences_per_s']} sentences/s, "
                   f"{s['audio_s_per_s']} audio-s/s {s['errors'][:2]}")
    except Exception as e:
        m["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        tc.stop_server(proc)
        tc.log("engine stopped")

    for name, res in results.items():
        tc.save_wavs(sets[name], res, os.path.join(OUT, f"wav_{name}"), limit=None if name == "heldout" else 20)

    if len(results) == 2:
        tc.log("quality: Whisper large-v3 + CAM++")
        judge = tc.Judge()
        if a.make_reference:
            _, _, embs = tc.quality(judge, sets["throughput"], results["throughput"])
            voice_ref = tc.voice_reference(sets["throughput"], embs)
            durations = {}
        else:
            voice_ref, durations = ref["voice_ref"], ref["durations"]
        for name in ("heldout", "throughput"):
            q, rows, _ = tc.quality(judge, sets[name], results[name], voice_ref, durations or None)
            m[f"{name}_quality"] = q
            tc.jdump(os.path.join(OUT, f"quality_{name}.json"), rows)
            tc.log(f"{name} quality: {q}")
            if a.make_reference:
                durations.update({r["id"]: r["duration_s"] for r in rows})

    if a.make_reference:
        assert "heldout_quality" in m and all(m[f"{n}_run"]["ok"] == len(sets[n]) for n in sets), m
        r = {"voice_ref": voice_ref, "durations": durations,
             "baseline": {n: {"wer": m[f"{n}_quality"]["wer"], "sim": m[f"{n}_quality"]["sim"]} for n in sets},
             "baseline_sentences_per_s": m["throughput_run"]["sentences_per_s"],
             "baseline_audio_s_per_s": m["throughput_run"]["audio_s_per_s"],
             "made": m["started"], "gpu": os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip()}
        tc.jdump(os.path.join(HERE, "reference.json"), r)
        tc.log(f"wrote reference.json: baseline {r['baseline']}, {r['baseline_sentences_per_s']} sentences/s")
        reward = {"reward": 0.0}
    else:
        gate = {}
        for n in sets:
            run, q, b = m.get(f"{n}_run") or {}, m.get(f"{n}_quality") or {}, ref["baseline"][n]
            gate[f"{n}_all_ok"] = run.get("ok") == len(sets[n])
            gate[f"{n}_wer"] = q.get("wer") is not None and q["wer"] <= b["wer"] + WER_MARGIN
            gate[f"{n}_sim"] = q.get("sim") is not None and q["sim"] >= b["sim"] - SIM_MARGIN
            gate[f"{n}_duration"] = q.get("duration_out_of_range", len(sets[n])) <= DURATION_OUT_MAX * len(sets[n])
        sps = (m.get("throughput_run") or {}).get("sentences_per_s", 0.0)
        speedup = sps / ref["baseline_sentences_per_s"]
        m.update(gate=gate, passed=all(gate.values()), speedup=round(speedup, 3),
                 limits={"wer_margin": WER_MARGIN, "sim_margin": SIM_MARGIN, "duration_out_max": DURATION_OUT_MAX},
                 baseline=ref["baseline"], baseline_sentences_per_s=ref["baseline_sentences_per_s"])
        hq, tq = m.get("heldout_quality") or {}, m.get("throughput_quality") or {}
        reward = {"reward": round(speedup, 3) if m["passed"] else 0.0, "speedup": round(speedup, 3),
                  "sentences_per_s": sps, "passed": int(m["passed"]),
                  "heldout_wer": hq.get("wer") or 0.0, "heldout_sim": hq.get("sim") or 0.0,
                  "throughput_wer": tq.get("wer") or 0.0, "throughput_sim": tq.get("sim") or 0.0}
        tc.log(f"gate {gate} -> reward {reward['reward']}")
    tc.jdump(os.path.join(OUT, "metrics.json"), m)
    tc.jdump(os.path.join(OUT, "reward.json"), reward)


if __name__ == "__main__":
    main()
