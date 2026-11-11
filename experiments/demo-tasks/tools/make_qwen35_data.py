#!/usr/bin/env python3
"""Build the data files of the serve-qwen35-2b task from MATH-500 (HuggingFaceH4/MATH-500, test.jsonl).

The 500 problems are split into four disjoint sets (seeded, reproducible):

  tests/heldout.json                     50  accuracy gate, grader only (stratified by level)
  environment/bench/data/dev_math.json   50  the agent's dev split for accuracy self-checks
  tests/throughput.json                 200  the grader's throughput workload (prompts only)
  environment/bench/data/bench_prompts.json 200  the agent's throughput workload (same distribution)

Every prompt is the problem wrapped in the MATH instruction and the model's own chat template with
thinking off (enable_thinking=False), so the server receives a ready-to-tokenize string.

    python3 make_qwen35_data.py --math500 .../test.jsonl --tokenizer .../Qwen3.5-2B --task ../serve-qwen35-2b
"""
import argparse, collections, json, os, random

MATH_QUERY_TEMPLATE = (
    "Solve the following math problem efficiently and clearly.  The last line of your response should be of "
    "the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without "
    "quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step "
    "before answering.\n\n{Question}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math500", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=20261110)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def prompt(problem):
        return tok.apply_chat_template([{"role": "user", "content": MATH_QUERY_TEMPLATE.format(Question=problem)}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)

    rows = [json.loads(l) for l in open(a.math500)]
    assert len(rows) == 500, len(rows)
    for i, r in enumerate(rows):
        r["id"] = f"math500-{i:03d}"
    rng = random.Random(a.seed)

    # held-out and dev: 10 problems per difficulty level each, so both splits are equally hard
    by_level = collections.defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r)
    heldout, dev = [], []
    for lvl in sorted(by_level):
        pool = by_level[lvl][:]
        rng.shuffle(pool)
        heldout += pool[:10]
        dev += pool[10:20]
    used = {r["id"] for r in heldout + dev}
    rest = [r for r in rows if r["id"] not in used]
    rng.shuffle(rest)
    tput, bench = rest[:200], rest[200:400]

    def math_item(r):
        return {"id": r["id"], "subject": r["subject"], "level": r["level"], "problem": r["problem"],
                "answer": r["answer"], "prompt": prompt(r["problem"])}

    out = {
        "tests/heldout.json": [math_item(r) for r in heldout],
        "environment/bench/data/dev_math.json": [math_item(r) for r in dev],
        "tests/throughput.json": [{"id": r["id"], "prompt": prompt(r["problem"])} for r in tput],
        "environment/bench/data/bench_prompts.json": [{"id": r["id"], "prompt": prompt(r["problem"])} for r in bench],
    }
    for rel, data in out.items():
        p = os.path.join(a.task, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        print(f"{rel}: {len(data)}")
    ids = [set(x["id"] for x in d) for d in out.values()]
    assert sum(map(len, ids)) == len(set().union(*ids)), "splits overlap"
    print("example prompt:", repr(out["tests/heldout.json"][0]["prompt"][-120:]))


if __name__ == "__main__":
    main()
