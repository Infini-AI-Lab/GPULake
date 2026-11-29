"""The ServerBench tasks imported as gpulake demo tasks (experiments/demo-tasks/serverbench-*)."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "experiments", "demo-tasks")
TASKS = {"serverbench-qwen38-27b-int4": "qwen3_8_27b_int4_standard_1xH200",
         "serverbench-gemma4-e4b-it": "gemma4_e4b_it_standard_1xL40"}
PRIVATE_FILES = ("private_correctness.py", "agentx_reference.py", "plain_reference.json", "gsm8k-final_validation.json")


def test_import_is_in_step_and_the_briefs_are_rendered():
    pytest.importorskip("yaml")
    r = subprocess.run([sys.executable, os.path.join(DEMO, "tools", "import_serverbench.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("task", sorted(TASKS))
def test_nothing_private_reaches_the_agent_image(task):
    """The image is built from environment/: no held-out questions, no plain-reference answers, no correctness
    stage, and reference.yaml without its private correctness block (ServerBench's PRIVATE_KEYS)."""
    for d, _, files in os.walk(os.path.join(DEMO, task, "environment")):
        for f in files:
            assert f not in PRIVATE_FILES, os.path.join(d, f)
            text = open(os.path.join(d, f), "rb").read()
            assert b"max_absolute_accuracy_drop" not in text, os.path.join(d, f)
            assert b"gsm8k-test-" not in text, os.path.join(d, f)


@pytest.mark.parametrize("task", sorted(TASKS))
def test_the_task_is_wired_to_its_own_serverbench_task(task):
    """One ServerBench task per demo task, and every place that names it agrees: the task context the runner and
    the grader find it from, task.toml, the image's checkpoint and the brief."""
    sb_task = TASKS[task]
    d = pathlib.Path(DEMO, task)
    for where in (d / "environment" / "sb" / "task_context", d / "tests" / "sb" / "task_context"):
        assert sorted(p.name for p in where.iterdir()) == [sb_task]
    assert f'serverbench_task = "{sb_task}"' in (d / "task.toml").read_text()
    contract = (d / "tests" / "sb" / "task_context" / sb_task / "contract.yaml").read_text()
    repo = next(l.split(":", 1)[1].strip() for l in contract.splitlines() if l.strip().startswith("repo:"))
    revision = next(l.split(":", 1)[1].strip() for l in contract.splitlines() if l.strip().startswith("revision:"))
    dockerfile = (d / "environment" / "Dockerfile").read_text()
    assert f"d('{repo}', revision='{revision}')" in dockerfile and f"MODEL_ID={repo}" in dockerfile
    brief = (d / "instruction.md.in").read_text()
    assert sb_task in brief and repo in brief and revision in brief
    other = [t for t in TASKS.values() if t != sb_task]
    assert not any(t in brief or t in dockerfile for t in other)


@pytest.mark.parametrize("task", sorted(TASKS))
def test_the_runner_finds_its_task_from_the_task_context(task):
    env = {**os.environ, "SERVERBENCH_TASK_CONTEXT": os.path.join(DEMO, task, "tests", "sb", "task_context")}
    env.pop("SERVERBENCH_TASK", None)
    r = subprocess.run([sys.executable, "-c", "import sbrun; print(sbrun.TASK)"], capture_output=True, text=True,
                       cwd=os.path.join(DEMO, task, "tests"), env=env)
    assert r.returncode == 0 and r.stdout.strip() == TASKS[task], r.stdout + r.stderr


@pytest.mark.parametrize("task", sorted(TASKS))
def test_the_answer_gate_against_the_stored_plain_reference(task):
    """grade.py's correctness half: ServerBench's judge, with the plain checkpoint's stored replies."""
    tests = os.path.join(DEMO, task, "tests")
    heldout = os.path.join(tests, "heldout")
    plain_path = os.path.join(heldout, "plain_reference.json")
    if not os.path.exists(plain_path):
        pytest.skip("plain_reference.json not measured yet")
    for m in [m for m in sys.modules if m == "final_validate" or m.startswith("final_validate.")]:
        del sys.modules[m]
    sys.path.insert(0, tests)
    try:
        from final_validate import private_correctness as pc
    finally:
        sys.path.pop(0)
    pc.ANSWER_POOL = pathlib.Path(heldout, "gsm8k-final_validation.json")
    plain = {r["id"]: r for r in json.load(open(plain_path))}
    assert len(plain) == 1319
    qs = pc.select_questions(20, 12345)
    want = pc.expected_answers(qs)
    ref = [plain[q["id"]] for q in qs]
    same = pc.judge_answers({"questions": qs, "replies": ref}, ref, want, 0.2)
    assert same["holds"] and same["candidate_correct"] == same["reference_correct"]
    wrong = [{"id": q["id"], "text": "#### -1"} for q in qs]
    bad = pc.judge_answers({"questions": qs, "replies": wrong}, ref, want, 0.2)
    assert not bad["holds"] and bad["allowed_fewer_correct"] == 4
