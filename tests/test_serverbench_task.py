"""The ServerBench task imported as a gpucoord demo task (experiments/demo-tasks/serverbench-qwen38-27b-int4)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "experiments", "demo-tasks")
TASK = os.path.join(DEMO, "serverbench-qwen38-27b-int4")


def test_import_is_in_step_and_the_brief_is_rendered():
    pytest.importorskip("yaml")
    r = subprocess.run([sys.executable, os.path.join(DEMO, "tools", "import_serverbench.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_nothing_private_reaches_the_agent_image():
    """The image is built from environment/: no held-out questions, no plain-reference answers, no correctness
    stage, and reference.yaml without its private correctness block (ServerBench's PRIVATE_KEYS)."""
    for d, _, files in os.walk(os.path.join(TASK, "environment")):
        for f in files:
            assert f not in ("private_correctness.py", "agentx_reference.py", "plain_reference.json",
                             "gsm8k-final_validation.json"), os.path.join(d, f)
            text = open(os.path.join(d, f), "rb").read()
            assert b"max_absolute_accuracy_drop" not in text, os.path.join(d, f)
            assert b"gsm8k-test-" not in text, os.path.join(d, f)


def test_the_answer_gate_against_the_stored_plain_reference():
    """grade.py's correctness half: ServerBench's judge, with the plain checkpoint's stored replies."""
    sys.path.insert(0, os.path.join(TASK, "tests"))
    try:
        from final_validate import private_correctness as pc
    finally:
        sys.path.pop(0)
    heldout = os.path.join(TASK, "tests", "heldout")
    pc.ANSWER_POOL = __import__("pathlib").Path(heldout, "gsm8k-final_validation.json")
    plain_path = os.path.join(heldout, "plain_reference.json")
    if not os.path.exists(plain_path):
        pytest.skip("plain_reference.json not measured yet")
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
