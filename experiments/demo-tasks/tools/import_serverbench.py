#!/usr/bin/env python3
"""Import a ServerBench task into a gpucoord demo task (serverbench-qwen38-27b-int4), or check that it is in step.

ServerBench (https://github.com/Infini-AI-Lab/Server-Bench) owns the task: its starter (demo/), its packaged
evaluator (tests/final_verdict, tests/replay-verify), its data (contract.yaml; reference.yaml without the private
`correctness` block) and the private correctness stage (final_validate/private_correctness.py and what it
imports). This copies them byte for byte, and renders instruction.md from instruction.md.in with the task's frozen
numbers (the p90 bars and SGLang's reference point from the task's YAML, SGLang's dollars_per_dollar from
tests/heldout/reference.json). sbrun.py (the in-container full-test, also the grader's runner) and the version
tool ship twice, identical.

    python3 import_serverbench.py --serverbench ~/server-bench-h200 [--task qwen3_8_27b_int4_standard_1xH200]
    python3 import_serverbench.py --check            # copies in step, instruction.md rendered (no checkout needed)
"""
from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "serverbench-qwen38-27b-int4"
TASK = "qwen3_8_27b_int4_standard_1xH200"
PRIVATE = ("private_correctness.py", "agentx_reference.py", "native_tokens.py")


def strip_private(src: Path, dst: Path):
    """reference.yaml without its top-level `correctness:` block (ServerBench's PRIVATE_KEYS)."""
    out, skipping = [], False
    for line in src.read_text().splitlines(keepends=True):
        if re.match(r"^correctness:", line):
            skipping = True
            continue
        if skipping and (line.startswith((" ", "\t")) or not line.strip()):
            continue
        skipping = False
        out.append(line)
    text = "".join(out)
    assert "max_absolute_accuracy_drop" not in text and "answer_sample_size" not in text
    dst.write_text(text)


def copytree(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def import_task(sb: Path, task: str):
    t = sb / "serving_tasks" / task
    assert (t / "contract.yaml").is_file(), f"no ServerBench task at {t}"
    env, tests = DEST / "environment", DEST / "tests"
    copytree(t / "demo", env / "app")
    for where in (env / "sb", tests / "sb"):
        copytree(t / "tests" / "final_verdict", where / "final_verdict")
        ctx = where / "task_context" / task
        if ctx.parent.exists():
            shutil.rmtree(ctx.parent)
        ctx.mkdir(parents=True)
        shutil.copy2(t / "contract.yaml", ctx / "contract.yaml")
        strip_private(t / "reference.yaml", ctx / "reference.yaml")
    shutil.copy2(t / "tests" / "replay-verify", env / "sb" / "replay-verify")
    (tests / "final_validate").mkdir(exist_ok=True)
    (tests / "final_validate" / "__init__.py").write_text("")
    for f in PRIVATE:
        shutil.copy2(sb / "serverbench" / "harness" / "final_validate" / f, tests / "final_validate" / f)
    print(f"imported {task} from {sb}")


def yaml_numbers():
    import yaml
    ctx = DEST / "tests" / "sb" / "task_context" / TASK
    c = yaml.safe_load((ctx / "contract.yaml").read_text())
    r = yaml.safe_load((ctx / "reference.yaml").read_text())
    sl = c["service_levels"][0]
    cs = r.get("concurrency_search") or {}
    return sl["ttft_ms"], sl["tpot_ms"], cs.get("adopted"), cs.get("selection_rule", "")


def render() -> str:
    ttft, tpot, ref_c, rule = yaml_numbers()
    ref = json.loads((DEST / "tests" / "heldout" / "reference.json").read_text())["sglang"]
    rules = {"max_gross_dollars_per_dollar_over_p90_e2e_seconds":
             "the load that maximises SGLang's gross dollars_per_dollar over its p90 end-to-end request latency, "
             "among 2, 4, 8, 16 and 32 sessions",
             "max_gross_dollars_per_dollar_over_p90_request_latency":
             "the load that maximises SGLang's gross dollars_per_dollar over its p90 end-to-end request latency",
             "slo_constrained_max_throughput": "the highest-throughput load that meets the bars"}
    detail = (f"mean of {ref['runs']} 1800-second runs at {ref['concurrency']} sessions, "
              f"range {ref['min']:.3f}-{ref['max']:.3f}")
    text = (DEST / "instruction.md.in").read_text()
    for k, v in {"__P90_TTFT__": f"{ttft:g}", "__P90_TPOT__": f"{tpot:g}", "__REF_C__": str(ref_c),
                 "__REF_RULE__": rules.get(rule, rule), "__SGLANG_DPD__": f"{ref['dollars_per_dollar']:.3f}",
                 "__SGLANG_DPD_DETAIL__": detail}.items():
        text = text.replace(k, v)
    left = re.findall(r"__[A-Z0-9_]+__", text)
    assert not left, f"unfilled placeholders: {left}"
    return text


def check() -> list[str]:
    bad = []
    pairs = [(DEST / "environment" / "sb" / "final_verdict", DEST / "tests" / "sb" / "final_verdict"),
             (DEST / "environment" / "sb" / "task_context", DEST / "tests" / "sb" / "task_context")]
    for a, b in pairs:
        cmp = filecmp.dircmp(a, b, ignore=["__pycache__"])
        stack = [cmp]
        while stack:
            d = stack.pop()
            if d.left_only or d.right_only or d.diff_files:
                bad.append(f"{a} vs {b}: {d.left_only} {d.right_only} {d.diff_files}")
            stack += d.subdirs.values()
    if (DEST / "environment" / "sbrun.py").read_bytes() != (DEST / "tests" / "sbrun.py").read_bytes():
        bad.append("environment/sbrun.py and tests/sbrun.py differ")
    if (DEST / "instruction.md").read_text() != render():
        bad.append("instruction.md is not rendered from instruction.md.in (run without --check)")
    ref = (DEST / "tests" / "sb" / "task_context" / TASK / "reference.yaml").read_text()
    if "correctness:" in ref:
        bad.append("the delivered reference.yaml carries the private correctness block")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--serverbench", type=Path, help="a ServerBench checkout holding the task")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        bad = check()
        print("\n".join(bad) or "in step")
        sys.exit(1 if bad else 0)
    if a.serverbench:
        import_task(a.serverbench.expanduser(), a.task)
    shutil.copy2(DEST / "environment" / "sbrun.py", DEST / "tests" / "sbrun.py")
    (DEST / "instruction.md").write_text(render())
    print(f"rendered {DEST / 'instruction.md'}")


if __name__ == "__main__":
    main()
