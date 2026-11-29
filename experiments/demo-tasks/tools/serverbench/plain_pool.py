"""The plain checkpoint's answers to the whole GSM8K held-out pool, the way the verdict's reference half asks
(tests/heldout/plain_reference.json of an imported task: copy DIR/replies.json there).

Same server (the task's SGLang arm with private_correctness.plain_reference_serve_extra: no speculative decoding,
Triton attention, deterministic inference, no radix cache, one request at a time unless --parallel), same prompt,
same greedy body, same judge. Runs from serverbench/harness/ of a ServerBench checkout, on the GPU host; the pool
is serverbench/artifacts/eval_samples/gsm8k-final_validation.json (the task's tests/heldout/ copy). The model dir
must hold real files, not a Hugging Face snapshot of symlinks into a shared blob store.

    $SERVERBENCH_PY plain_pool.py --task T --model-dir SNAP --gpu 7 --out DIR [--parallel 64] [--limit N]
"""
import argparse
import json
import time
from pathlib import Path

from final_validate import private_correctness as pc
from final_validate import spine
from final_validate.deploy import launch
from final_validate.lease import ExternalLease


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--port", type=int, default=31977)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=1, help="batch N requests: --enable-deterministic-inference "
                    "is batch-invariant, so the replies are those of one-at-a-time serving")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    contract = spine.load_contract(a.task)
    extra = pc.plain_reference_serve_extra(contract)
    if a.parallel > 1:
        assert "--max-running-requests 1" in extra and "--enable-deterministic-inference" in extra
        extra = extra.replace("--max-running-requests 1", f"--max-running-requests {a.parallel}")
    lease = ExternalLease([int(g) for g in a.gpu.split(",")])
    items = pc._pool()
    if a.limit:
        items = items[:a.limit]
    questions = [{"id": q["id"], "question": q["question"]} for q in items]
    want = pc.expected_answers(questions)
    (a.out / "serve_extra.txt").write_text(extra + "\n")
    t0 = time.time()
    server = launch("sglang", image="lmsysorg/sglang:v0.5.19", model_dir=a.model_dir,
                    device_spec=lease.device_spec, port=a.port, name=f"plain-pool-{a.port}",
                    log=a.out / "server.log", env=pc.plain_reference_server_env(), serve_extra=extra,
                    ready_timeout_s=1800)
    try:
        url = f"http://127.0.0.1:{server.port}"
        print(f"up in {time.time() - t0:.0f}s at {url}; asking {len(questions)} questions", flush=True)
        t1 = time.time()
        replies = pc.ask(url, questions, workers=max(a.parallel, pc.ANSWER_WORKERS), destination=a.out / "replies.json")
        wall = time.time() - t1
    finally:
        server.stop()
    rows = []
    for q, r in zip(questions, replies):
        rows.append({"id": q["id"], "correct": pc._correct(r, want.get(q["id"])),
                     "finish_reason": r.get("finish_reason"), "error": r.get("error", ""),
                     "extracted": pc.extracted_answer(r.get("text")), "expected": want.get(q["id"])})
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    summary = {"task": a.task, "n": n, "correct": k, "accuracy": k / n if n else None,
               "truncated": sum(r["finish_reason"] == "length" for r in rows),
               "errors": sum(bool(r["error"]) for r in rows), "ask_wall_s": round(wall, 1),
               "serve_extra": extra, "image": "lmsysorg/sglang:v0.5.19", "prompt": pc.ANSWER_PROMPT,
               "max_tokens": pc.ANSWER_MAX_TOKENS, "parallel": a.parallel}
    (a.out / "per_question.json").write_text(json.dumps(rows, indent=1) + "\n")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
