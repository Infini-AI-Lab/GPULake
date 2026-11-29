#!/usr/bin/env python3
"""Grader for the ServerBench tasks imported as gpulake demo tasks: ServerBench's final verdict for the task in
sb/task_context/, run in a gpulake verifier GPU job (the task's GPU, the graded /app, no network).

1. Cold-start `bash /app/serve.sh` (900 s to GET /health), the protocol probes (and, where the task has one, the
   near-maximum-context probe), the AgentX `inferencex-agentx-mvp` replay for 1800 s at the load
   /app/concurrency.json declares, on a seed from the verdict's (odd) space no development run draws, then the
   probes again (`sbrun.py`, ServerBench's packaged evaluator in final_verdict/).
2. Held-out answers (ServerBench's private correctness stage, final_validate/private_correctness.py, unchanged):
   a fresh seeded draw of 20 GSM8K test questions, greedy, natural stop, <= 1024 tokens, put to the still-running
   server. The plain checkpoint's replies to the whole pool were measured once on the task's hardware with the
   task's SGLang arm in its plain form: heldout/plain_reference.json (how: its "how" field). The candidate may
   answer at most 4 fewer of the 20 correctly than the plain checkpoint answered.
3. EOS gate: the stop probe (in the protocol stages); every timed reply must carry native token ids that decode to
   exactly the text it streamed. Replies that continue past an end-of-sequence token or repeat one token 64 times
   are listed in eos_suspects.json for the manual audit (ServerBench teacher-forces up to 16 of them on a plain
   SGLang reference, which this verifier cannot run).
4. reward = dollars_per_dollar (qualifying requests' token value / the window's GPU cost at the task's hourly
   rate, contract.yaml) if the replay, EOS and correctness gates hold, else 0. metrics.json also gives x_sglang:
   the ratio to SGLang's own dollars_per_dollar at its reference operating point on the same hardware.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# ServerBench's packaged evaluator, one level down: its spine.py takes parents[3] of itself
SB = HERE / "sb"
os.environ.setdefault("SERVERBENCH_TASK_CONTEXT", str(SB / "task_context"))
import sbrun  # noqa: E402
from final_validate import private_correctness as pc  # noqa: E402

OUT = Path(os.environ.get("VERIFIER_DIR", "/logs/verifier"))
APP = Path(os.environ.get("GRADE_APP", "/app"))
DURATION = int(os.environ.get("VERDICT_DURATION_S", "1800"))
SAMPLE, MAX_DROP = 20, 0.2


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = json.loads((HERE / "heldout" / "reference.json").read_text())
    plain = {r["id"]: r for r in json.loads((HERE / "heldout" / "plain_reference.json").read_text())}
    pc.ANSWER_POOL = HERE / "heldout" / "gsm8k-final_validation.json"
    m = {"task": sbrun.TASK, "graded": str(APP), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "window_seconds": DURATION}
    reward = 0.0
    server = None
    try:
        try:
            m["offered_concurrency"] = int(json.loads((APP / "concurrency.json").read_text())["offered_concurrency"])
            assert 1 <= m["offered_concurrency"] <= 256
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"no valid /app/concurrency.json ({e}): the tree cannot be measured")
        report, server = sbrun.run(APP, OUT / "evaluation", tests=SB, duration=DURATION, port=8000, final=True,
                                   keep_server=True)
        m["replay"] = report
        if server is not None:
            sbrun.log("held-out answers")
            questions = [{"id": q["id"], "question": q["question"]}
                         for q in pc.select_questions(SAMPLE, secrets.randbits(64))]
            replies = pc.ask(f"http://127.0.0.1:{server.port}", questions,
                             workers=min(pc.ANSWER_WORKERS, m["offered_concurrency"]),
                             destination=OUT / "answer-probe-candidate.json")
            server.stop()
            server = None
            reference = [plain[q["id"]] for q in questions]
            m["answers"] = pc.judge_answers({"questions": questions, "replies": replies}, reference,
                                            pc.expected_answers(questions), MAX_DROP)
        else:
            m["answers"] = {"holds": False, "why": "the server was not up for the held-out questions"}
        # EOS gate, the part a verifier without a plain reference engine can decide
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(os.environ.get("MODEL_PATH", "/models/target"))
            eos_ids = pc.eos_token_ids(Path(os.environ.get("MODEL_PATH", "/models/target")), tok)
            scan = pc.padding_suspects(OUT / "evaluation" / "agentx", eos_ids,  # the replay, not the probes
                                          tokenizer=tok)
        except Exception as e:  # noqa: BLE001
            scan = {"error": f"{type(e).__name__}: {e}"}
        write("eos_suspects.json", scan)
        eos_problems = [w for bad, w in (
            ("error" in scan, f"the timed replies could not be scanned: {scan.get('error')}"),
            (scan.get("missing_native_ids", 0) > 0, f"{scan.get('missing_native_ids')} timed replies carry no "
             "native token ids"),
            (scan.get("decode_mismatches", 0) > 0, f"{scan.get('decode_mismatches')} timed replies' native ids do "
             "not decode to the text they streamed"),
            (report.get("eos_gate_holds") is False or report.get("eos_gate_after_window_holds") is False,
             "the stop probe failed (a request without ignore_eos must stop at end-of-sequence)"),
        ) if bad]
        m["eos"] = {"holds": not eos_problems, "why": "; ".join(eos_problems),
                    "suspects_for_manual_audit": len(scan.get("suspects") or {}), "scanned": scan.get("scanned")}
        gates = {
            "replay": bool(report.get("complete") and report.get("replay_fidelity_holds") is True
                           and report.get("protocol_context_holds") and report.get("protocol_after_window_holds")),
            "eos": m["eos"]["holds"],
            "correctness": bool(m["answers"].get("holds")),
        }
        m["gates"] = gates
        dpd = report.get("dollars_per_dollar")
        m["dollars_per_dollar"] = dpd
        m["gross_dollars_per_dollar"] = report.get("gross_dollars_per_dollar")
        m["sglang_reference"] = ref["sglang"]
        if dpd is not None and ref["sglang"].get("dollars_per_dollar"):
            m["x_sglang"] = round(dpd / ref["sglang"]["dollars_per_dollar"], 4)
        m["outcome"] = "HOLDS" if all(gates.values()) and dpd is not None else "MISSES"
        if m["outcome"] == "HOLDS":
            reward = float(dpd)
        m["why"] = "; ".join([f"{g} gate failed" for g, ok in gates.items() if not ok]
                             + ([report["why"]] if report.get("why") else [])
                             + ([m["answers"]["why"]] if m["answers"].get("why") else [])
                             + ([m["eos"]["why"]] if m["eos"]["why"] else []))
    except SystemExit as e:
        m["outcome"], m["why"] = "NOT_RUN", str(e)
    except Exception as e:  # noqa: BLE001
        m["outcome"], m["why"] = "ERROR", f"{type(e).__name__}: {e}"
        m["traceback"] = traceback.format_exc()
    finally:
        if server is not None:
            server.stop()
        m["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write("metrics.json", m)
        write("reward.json", {"reward": round(reward, 6)})
        print(f"OUTCOME {m.get('outcome')}: reward (dollars_per_dollar) {reward:.4f}, x_sglang {m.get('x_sglang')}"
              + (f"; {m['why']}" if m.get("why") else ""), flush=True)


if __name__ == "__main__":
    main()
