"""SGLang's own dollars_per_dollar under the task's bars, re-scored with the verdict's code (scenario.score), for
the runs under ARCHIVE/<label>/calibration.json (ServerBench's `final_validate.concurrency --points C`, one
fresh seed each). Prints the `sglang` block of an imported task's tests/heldout/reference.json. Runs from
serverbench/harness/ of a ServerBench checkout.

    $SERVERBENCH_PY score_ref.py --task T --concurrency C ARCHIVE
"""
import json
from pathlib import Path

from final_validate import scenario, service_levels, spine



def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("archive", type=Path)
    a = ap.parse_args()
    TASK, archive = a.task, a.archive
    c = spine.load_contract(TASK)
    levels = [{"percentile": int(sl["percentile"]), "ttft_ms": float(sl["ttft_ms"]), "tpot_ms": float(sl["tpot_ms"])}
              for sl in c.slo["service_levels"]]
    rate = scenario.objective_detail(TASK)["usd_per_hour_total"]
    runs = []
    for cal in sorted(archive.glob("*/calibration.json")):
        for p in json.loads(cal.read_text())["points"]:
            m = p.get("measured") or {}
            if not m.get("request_count"):
                continue
            checks = service_levels.check(levels, ttft_by_percentile={90: m["ttft_p90_ms"]},
                                          tpot_by_percentile={90: m["tpot_p90_ms"]})
            agg = {k: m.get(k) for k in ("benchmark_duration_s", "request_count", "error_request_count",
                                         "total_input_tokens", "total_output_tokens", "ttft_p90_ms", "tpot_p90_ms")}
            art = next(iter(sorted(Path(p["run_dir"]).rglob("profile_export.jsonl"))), None)
            s = scenario.score(TASK, {"aggregate": agg, "artifact_dir": str(art.parent) if art else p["run_dir"]},
                               rate, checks)
            runs.append({"label": cal.parent.name, "random_seed": m.get("random_seed"),
                         "ttft_p90_ms": m["ttft_p90_ms"], "tpot_p90_ms": m["tpot_p90_ms"],
                         "requests": m["request_count"], "replay_fidelity": p.get("replay_fidelity"),
                         "gross_dollars_per_dollar": s.get("gross_dollars_per_dollar"),
                         "dollars_per_dollar": s.get("dollars_per_dollar"), "why": s.get("request_scoring_why")})
    d = [r["dollars_per_dollar"] for r in runs if r["dollars_per_dollar"] is not None]
    out = {"what": "SGLang's own dollars_per_dollar at its reference operating point (the task's SGLang arm, "
                   "reference.yaml) under this task's bars, each 1800 s run on a fresh seed re-scored with the "
                   "verdict's code (scenario.score)",
           "image": "lmsysorg/sglang:v0.5.19", "concurrency": a.concurrency, "runs": len(d),
           "dollars_per_dollar": round(sum(d) / len(d), 4) if d else None,
           "min": min(d) if d else None, "max": max(d) if d else None, "per_run": runs}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
