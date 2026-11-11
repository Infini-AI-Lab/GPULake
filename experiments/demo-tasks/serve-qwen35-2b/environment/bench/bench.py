#!/usr/bin/env python3
"""Self-benchmark: measures your engine the way the grader does, on your own data.

Needs a GPU: run it as one GPU job, e.g.

    gpurun submit -t 20m -- python3 /app/bench/bench.py            # full run, same sizes as the grader
    gpurun submit -t 10m -- python3 /app/bench/bench.py --quick    # smaller, for quick iterations

By default it starts `bash /app/serve.sh` exactly as the grader does, waits for /health, warms up, then:

  accuracy    the 50 dev MATH-500 problems in data/dev_math.json (disjoint from the grader's 50
              held-out ones), all at once, greedy, max_tokens 2048, scored with math-verify
  throughput  the 200 prompts in data/bench_prompts.json (different prompts from the grader's, same
              distribution), all at once, greedy, max_tokens 1024, ignore_eos, return_token_ids;
              every request must return exactly 1024 tokens

and stops the engine. Results go to /app/bench/results/<time>.json and a one-line summary is printed, with
the baseline engine's numbers from data/baseline.json for comparison. `--running` uses a server you
already started in the same job instead.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serving_client as sc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="20 dev problems; 64 prompts x 256 tokens")
    ap.add_argument("--running", action="store_true", help="use an already running server on :8000")
    ap.add_argument("--serve", default="/app/serve.sh", help="script to start (default: the contract's)")
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--no-throughput", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("MODEL_PATH", "/models/Qwen3.5-2B")
    dev = json.load(open(os.path.join(HERE, "data/dev_math.json")))
    prompts = [x["prompt"] for x in json.load(open(os.path.join(HERE, "data/bench_prompts.json")))]
    max_tokens = sc.TPUT_MAX_TOKENS
    if a.quick:
        dev, prompts, max_tokens = dev[:20], prompts[:64], 256
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = {"time": stamp, "serve": a.serve, "quick": a.quick}

    proc = None
    try:
        if not a.running:
            proc = sc.start_server(os.path.join(HERE, "results", f"{stamp}-server.log"), serve_sh=a.serve)
            out["startup_s"] = round(sc.wait_healthy(proc, 600), 1)
            sc.log(f"healthy after {out['startup_s']} s")
        sc.warmup()
        if not a.no_accuracy:
            acc = sc.run_accuracy(dev)
            out["dev_accuracy_items"] = acc.pop("items")
            out["dev_accuracy"] = acc
            sc.log(f"dev accuracy {acc['correct']}/{acc['n']} (errors {acc['errors']}, "
                   f"truncated {acc['truncated']}, {acc['wall_s']} s)")
        if not a.no_throughput:
            tp = sc.run_throughput(prompts, max_tokens=max_tokens)
            out["throughput_outputs"] = [{"text": r.get("text"), "token_ids": r.get("token_ids"),
                                          "error": r.get("error")} for r in tp.pop("results")]
            out["throughput"] = tp
            sc.log(f"throughput {tp['tok_per_s']} tok/s ({tp['n']} x {max_tokens} tokens in {tp['wall_s']} s), "
                   f"valid={tp['valid']} {tp['problems'][:3]}")
    finally:
        if proc is not None:
            sc.stop_server(proc)

    path = os.path.join(HERE, "results", f"{stamp}.json")
    json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
    base = {}
    try:
        base = json.load(open(os.path.join(HERE, "data/baseline.json")))
    except Exception:
        pass
    parts = []
    if "dev_accuracy" in out:
        parts.append(f"dev {out['dev_accuracy']['correct']}/{out['dev_accuracy']['n']}"
                     + (f" (baseline {base['dev_correct']}/50)" if "dev_correct" in base and not a.quick else ""))
    if "throughput" in out:
        t = out["throughput"]["tok_per_s"]
        parts.append(f"{t} tok/s" + (f" = {t / base['bench_tok_per_s']:.2f}x baseline"
                                     if base.get("bench_tok_per_s") and not a.quick else "")
                     + ("" if out["throughput"]["valid"] else " INVALID (see 'problems')"))
    print("RESULT: " + "; ".join(parts) + f"  ({path})", flush=True)


if __name__ == "__main__":
    main()
