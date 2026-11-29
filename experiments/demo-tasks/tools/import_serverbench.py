#!/usr/bin/env python3
"""Import ServerBench tasks into gpulake demo tasks, or check that they are in step.

ServerBench (https://github.com/Infini-AI-Lab/Server-Bench) owns each task: its starter (demo/), its packaged
evaluator (tests/final_verdict, tests/replay-verify), its data (contract.yaml; reference.yaml without the private
`correctness` block) and the private correctness stage (serverbench/harness/final_validate/private_correctness.py
and what it imports). This copies them byte for byte, and renders instruction.md from instruction.md.in with the
task's frozen numbers (the p90 bars and SGLang's reference point from the task's YAML, SGLang's dollars_per_dollar
from tests/heldout/reference.json).

What gpulake adds is shared by every imported task and kept in tools/serverbench/: sbrun.py (the in-container
full-test, also the grader's runner; it ships twice per task, in the image and with the grader) and grade.py (the
verifier). Both find their task from the task context, so one copy serves every task.

    python3 import_serverbench.py --serverbench ~/Server-Bench --task gemma4_e4b_it_standard_1xL40
    python3 import_serverbench.py                    # copy the shared files, re-render every brief
    python3 import_serverbench.py --check            # everything in step (no checkout needed)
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
DEMO = HERE.parent
SHARED = HERE / "serverbench"
# ServerBench task -> gpulake demo task
TASKS = {
    "qwen3_8_27b_int4_standard_1xH200": "serverbench-qwen38-27b-int4",
    "gemma4_e4b_it_standard_1xL40": "serverbench-gemma4-e4b-it",
}
PRIVATE = ("private_correctness.py", "agentx_reference.py", "native_tokens.py")


def dest(task: str) -> Path:
    return DEMO / TASKS[task]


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
    d = dest(task)
    env, tests = d / "environment", d / "tests"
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
    print(f"imported {task} from {sb} into {d}")


def yaml_numbers(task: str):
    import yaml
    ctx = dest(task) / "tests" / "sb" / "task_context" / task
    c = yaml.safe_load((ctx / "contract.yaml").read_text())
    r = yaml.safe_load((ctx / "reference.yaml").read_text())
    sl = c["service_levels"][0]
    cs = r.get("concurrency_search") or {}
    return sl["ttft_ms"], sl["tpot_ms"], cs.get("adopted"), cs.get("selection_rule", "")


def render(task: str) -> str:
    d = dest(task)
    ttft, tpot, ref_c, rule = yaml_numbers(task)
    ref = json.loads((d / "tests" / "heldout" / "reference.json").read_text())["sglang"]
    rules = {"max_gross_dollars_per_dollar_over_p90_e2e_seconds":
             "the load that maximises SGLang's gross dollars_per_dollar over its p90 end-to-end request latency, "
             "among 2, 4, 8, 16 and 32 sessions",
             "max_gross_dollars_per_dollar_over_p90_request_latency":
             "the load that maximises SGLang's gross dollars_per_dollar over its p90 end-to-end request latency",
             "slo_constrained_max_throughput": "the highest-throughput load at which SGLang meets the bars"}
    runs = ref.get("runs") or 1
    detail = (f"mean of {runs} 1800-second runs at {ref['concurrency']} sessions, "
              f"range {ref['min']:.3f}-{ref['max']:.3f}") if runs > 1 else \
        f"one 1800-second run at {ref['concurrency']} sessions"
    text = (d / "instruction.md.in").read_text()
    for k, v in {"__P90_TTFT__": f"{ttft:g}", "__P90_TPOT__": f"{tpot:g}", "__REF_C__": str(ref_c),
                 "__REF_RULE__": rules.get(rule, rule), "__SGLANG_DPD__": f"{ref['dollars_per_dollar']:.3f}",
                 "__SGLANG_DPD_DETAIL__": detail}.items():
        text = text.replace(k, v)
    left = re.findall(r"__[A-Z0-9_]+__", text)
    assert not left, f"unfilled placeholders: {left}"
    return text


def shared_copies(task: str) -> list[tuple[Path, Path]]:
    d = dest(task)
    return [(SHARED / "sbrun.py", d / "environment" / "sbrun.py"), (SHARED / "sbrun.py", d / "tests" / "sbrun.py"),
            (SHARED / "grade.py", d / "tests" / "grade.py"), (HERE / "version", d / "environment" / "version"),
            (HERE / "version", d / "tests" / "version")]


def present() -> list[str]:
    return [t for t in TASKS if (dest(t) / "instruction.md.in").is_file()]


def check() -> list[str]:
    bad = []
    for task in present():
        d = dest(task)
        pairs = [(d / "environment" / "sb" / "final_verdict", d / "tests" / "sb" / "final_verdict"),
                 (d / "environment" / "sb" / "task_context", d / "tests" / "sb" / "task_context")]
        for a, b in pairs:
            stack = [filecmp.dircmp(a, b, ignore=["__pycache__"])]
            while stack:
                c = stack.pop()
                if c.left_only or c.right_only or c.diff_files:
                    bad.append(f"{a} vs {b}: {c.left_only} {c.right_only} {c.diff_files}")
                stack += c.subdirs.values()
        for src, dst in shared_copies(task):
            if not dst.is_file() or src.read_bytes() != dst.read_bytes():
                bad.append(f"{dst} is not a copy of {src} (run without --check)")
        if not (d / "tests" / "heldout" / "reference.json").is_file():
            bad.append(f"{d}: tests/heldout/reference.json (SGLang's reference point) not measured yet")
        elif (d / "instruction.md").read_text() != render(task):
            bad.append(f"{d}/instruction.md is not rendered from instruction.md.in (run without --check)")
        ctxs = sorted(p.name for p in (d / "tests" / "sb" / "task_context").iterdir())
        if ctxs != [task]:
            bad.append(f"{d}: task_context holds {ctxs}, not [{task}]")
        ref = (d / "tests" / "sb" / "task_context" / task / "reference.yaml").read_text()
        if "correctness:" in ref:
            bad.append(f"{d}: the delivered reference.yaml carries the private correctness block")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--serverbench", type=Path, help="a ServerBench checkout holding the task")
    ap.add_argument("--task", choices=sorted(TASKS), help="the ServerBench task to import (with --serverbench)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        bad = check()
        print("\n".join(bad) or f"in step: {', '.join(present())}")
        sys.exit(1 if bad else 0)
    if a.serverbench:
        assert a.task, "--serverbench needs --task"
        import_task(a.serverbench.expanduser(), a.task)
    for task in present():
        for src, dst in shared_copies(task):
            shutil.copy2(src, dst)
        if (dest(task) / "tests" / "heldout" / "reference.json").is_file():
            (dest(task) / "instruction.md").write_text(render(task))
            print(f"rendered {dest(task) / 'instruction.md'}")
        else:
            print(f"{task}: tests/heldout/reference.json not measured yet; instruction.md not rendered")


if __name__ == "__main__":
    main()
