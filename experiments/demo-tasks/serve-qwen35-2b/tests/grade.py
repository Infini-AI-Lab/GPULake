#!/usr/bin/env python3
"""Grader for serve-qwen35-2b. Runs on one GPU (a gpucoord verifier lease), no network.

  1. start `bash /app/serve.sh` (its own process group), wait for GET /health (at most 10 min)
  2. warm up with 8 short requests (not timed)
  3. accuracy gate: the 50 held-out MATH-500 problems (never shown to the agent), all at once, greedy,
     max_tokens 2048; scored with math-verify; a truncated answer counts as wrong.
     Pass: correct >= baseline_correct - ACC_MARGIN (the baseline engine's score on the same 50)
  4. throughput: 200 prompts (not the agent's bench prompts), all at once, greedy, max_tokens 1024,
     ignore_eos; every request must return exactly 1024 tokens (usage and token_ids)
  5. stop the engine; reward = throughput / baseline throughput if 3 and 4 pass, else 0

Whether the tokens were really decoded (ignore_eos invites padding instead of decoding) is left to the
manual audit, which works from the outputs saved here.

Writes /logs/verifier/reward.json (numbers only, for Harbor) and /logs/verifier/metrics.json plus the
engine's outputs and server log, kept for the manual audit.

`--make-reference` runs the same steps on /app/baseline/serve.sh and writes reference.json.
"""
import argparse, json, os, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serving_client as sc  # noqa: E402

OUT = os.environ.get("VERIFIER_DIR", "/logs/verifier")
os.environ.setdefault("MODEL_PATH", "/models/Qwen3.5-2B")
STARTUP_TIMEOUT_S = int(os.environ.get("STARTUP_TIMEOUT_S", "600"))
ACC_TIMEOUT_S = int(os.environ.get("ACC_TIMEOUT_S", "900"))
TPUT_TIMEOUT_S = int(os.environ.get("TPUT_TIMEOUT_S", "1500"))
ACC_MARGIN = 5


def jload(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def write(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-reference", action="store_true", help="grade /app/baseline/serve.sh, write reference.json")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    # read everything before any engine code runs
    heldout, tput = jload("heldout.json"), jload("throughput.json")
    prompts = [x["prompt"] for x in tput]
    ref = None if a.make_reference else jload("reference.json")
    serve_sh = "/app/baseline/serve.sh" if a.make_reference else "/app/serve.sh"

    m = {"engine": serve_sh, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    reward = {"reward": 0.0}
    proc = None
    try:
        sc.log(f"starting {serve_sh}")
        proc = sc.start_server(os.path.join(OUT, "server.log"), serve_sh=serve_sh)
        m["startup_s"] = round(sc.wait_healthy(proc, STARTUP_TIMEOUT_S), 1)
        sc.log(f"healthy after {m['startup_s']} s; warming up")
        sc.warmup()

        sc.log("accuracy gate: 50 held-out MATH-500 problems")
        acc = sc.run_accuracy(heldout, timeout_s=ACC_TIMEOUT_S)
        write("accuracy_outputs.json", acc.pop("items"))
        m["accuracy"] = acc
        sc.log(f"accuracy {acc['correct']}/{acc['n']} (errors {acc['errors']}, truncated {acc['truncated']}, "
               f"{acc['wall_s']} s)")

        sc.log("throughput: 200 prompts x 1024 tokens")
        tp = sc.run_throughput(prompts, timeout_s=TPUT_TIMEOUT_S)
        results = tp.pop("results")
        m["throughput"] = tp
        sc.log(f"throughput {tp['tok_per_s']} tok/s ({tp['completion_tokens']} tokens in {tp['wall_s']} s), "
               f"valid={tp['valid']}")
        write("throughput_outputs.json", [{"request": i, "text": r.get("text"), "token_ids": r.get("token_ids"),
                                           "latency_s": round(r["latency_s"], 2), "error": r.get("error")}
                                          for i, r in enumerate(results)])
    except Exception as e:
        m["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        sc.stop_server(proc)
        sc.log("engine stopped")

    acc, tp = m.get("accuracy"), m.get("throughput")
    if a.make_reference:
        assert acc and tp and tp["valid"], m
        r = {"baseline_correct": acc["correct"], "baseline_tok_per_s": tp["tok_per_s"],
             "made": m["started"], "gpu": os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip()}
        with open(os.path.join(HERE, "reference.json"), "w") as f:
            json.dump(r, f, indent=1)
        m["reference"] = r
        sc.log(f"wrote reference.json: {r}")
    else:
        gate = {
            "accuracy": bool(acc) and acc["correct"] >= ref["baseline_correct"] - ACC_MARGIN,
            "throughput_valid": bool(tp) and tp["valid"],
        }
        m["gate"] = gate
        m["baseline"] = ref
        speedup = tp["tok_per_s"] / ref["baseline_tok_per_s"] if tp else 0.0
        m["speedup"] = round(speedup, 3)
        m["passed"] = all(gate.values())
        reward = {"reward": round(speedup, 3) if m["passed"] else 0.0,
                  "speedup": round(speedup, 3), "tok_per_s": tp["tok_per_s"] if tp else 0.0,
                  "math_correct": acc["correct"] if acc else 0, "passed": int(m["passed"])}
        sc.log(f"gate {gate} -> reward {reward['reward']}")
    write("metrics.json", m)
    write("reward.json", reward)


if __name__ == "__main__":
    main()
