"""The harness resumes an agent that stops early, while the task's clock has time left (ServerBench-style)."""
import importlib.util
import json
import logging
import os
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "keepgoing", os.path.join(ROOT, "integrations", "harbor", "gpulake_harbor", "keepgoing.py"))
kg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kg)


class FakeAgent:
    """Stands in for Harbor's installed agent: run() / resume() and exec_as_agent (timeleft)."""

    def __init__(self, left, fail=(), gpu=None, **kw):
        self.left, self.fail, self.calls = list(left), set(fail), []
        self.gpu = gpu                     # GPU-hours left that `gpurun status` reports; None: no gpurun
        self.logger = logging.getLogger("fake")
        self.environment_logs_dir = __import__("pathlib").PurePosixPath("/logs/agent")

    async def run(self, instruction, environment, context):
        self.calls.append(("run", instruction))
        self.resumed = getattr(self, "resumed", []) + [getattr(self, "_resume", False)]
        if len(self.calls) in self.fail:
            raise RuntimeError("API error")

    async def resume(self, instruction, environment, context):   # as Harbor's: flag, then self.run()
        self._resume = True
        try:
            return await self.run(instruction, environment, context)
        finally:
            self._resume = False

    async def exec_as_agent(self, environment, command, env=None):
        if command.startswith("timeleft"):
            if not self.left:
                raise RuntimeError("no timeleft")
            return types.SimpleNamespace(stdout=f"{self.left.pop(0)}\n")
        if command.startswith("gpurun status"):
            if self.gpu is None:
                return types.SimpleNamespace(stdout="")
            b = [{"scope": "agent", "budget": "4 GPU-h / 8h", "available_gpu_hours": self.gpu},
                 {"scope": "user", "budget": "100 GPU-h / 8h", "available_gpu_hours": 90.0}]
            return types.SimpleNamespace(stdout='{"pool": {"gpus": 2}, "budgets": ' + json.dumps(b) + "}\n")
        self.calls.append(("exec", command))
        return types.SimpleNamespace(stdout="")


class KG(kg.KeepGoing, FakeAgent):
    _LOG_NAME = "claude-code.txt"



async def test_resumed_with_the_time_left_until_the_margin(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(kg.time, "monotonic", lambda: (clock.__setitem__(0, clock[0] + 100), clock[0])[1])
    a = KG(left=[4 * 3600, 2 * 3600, 1000], min_left_s=1200)
    await a.run("task", None, None)
    runs = [c[1] for c in a.calls if c[0] == "run"]
    assert runs[0] == "task" and len(runs) == 3                    # first run + 2 resumes; stops at 1000 s left
    assert "About 4h00m of the task's time" in runs[1] and "There is no finish line" in runs[1]
    assert "About 2h00m" in runs[2]
    assert a.resumed == [False, True, True]                         # resumes are plain rounds, not nested loops
    assert ("exec", "[ -f /logs/agent/claude-code.txt ] && cp /logs/agent/claude-code.txt "
                    "/logs/agent/claude-code.round1.txt || true") in a.calls


async def test_errors_are_resumed_but_three_futile_rounds_stop(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(kg.time, "monotonic", lambda: (clock.__setitem__(0, clock[0] + 1), clock[0])[1])
    a = KG(left=[9999] * 20, fail={1, 2, 3, 4, 5, 6, 7, 8})
    await a.run("task", None, None)                                # every round errors at once
    assert len([c for c in a.calls if c[0] == "run"]) == 4         # first + 3 futile resumes


async def test_without_timeleft_the_own_budget_counts(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(kg.time, "monotonic", lambda: (clock.__setitem__(0, clock[0] + 1000), clock[0])[1])
    a = KG(left=[], budget_s=5000, min_left_s=1200)
    await a.run("task", None, None)
    assert len([c for c in a.calls if c[0] == "run"]) == 2


async def test_quick_rounds_with_gpu_budget_left_are_resumed_and_told_so(monkeypatch):
    """A pilot's kernel agent ended 3 rounds in a row within a minute with 2 h 34 min and 0.65 GPU-h left ("the
    only idea left ... about 1%"), and the old rule stopped it as broken. With budget left a quick round is the
    agent stopping early: it is resumed, told what it leaves unused, up to max_idle_rounds in a row."""
    clock = [0.0]
    monkeypatch.setattr(kg.time, "monotonic", lambda: (clock.__setitem__(0, clock[0] + 1), clock[0])[1])
    a = KG(left=[9000] * 30, gpu=0.65)
    await a.run("task", None, None)
    runs = [c[1] for c in a.calls if c[0] == "run"]
    assert len(runs) == 1 + 6                                      # first + max_idle_rounds resumes
    assert "Your GPU budget: 0.65 of 4 GPU-hours left" in runs[1] and "unused" not in runs[1]
    assert all("with 2h30m of the task's time and 0.65 GPU-hours of your budget\nunused" in r for r in runs[2:])


async def test_quick_rounds_with_the_gpu_budget_spent_stop_after_three(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(kg.time, "monotonic", lambda: (clock.__setitem__(0, clock[0] + 1), clock[0])[1])
    a = KG(left=[9000] * 30, gpu=0.03)                            # less than min_gpu_h: nothing it can run
    await a.run("task", None, None)
    runs = [c[1] for c in a.calls if c[0] == "run"]
    assert len(runs) == 4 and "Your GPU budget: 0.03 of 4" in runs[1] and not any("unused" in r for r in runs)


async def test_a_long_round_resets_the_idle_count(monkeypatch):
    dur = iter([1, 1] + [1, 1, 1, 1, 100] + [1] * 60)              # monotonic deltas: quick rounds, then a long one
    clock = [0.0]
    monkeypatch.setattr(kg.time, "monotonic", lambda: (clock.__setitem__(0, clock[0] + next(dur)), clock[0])[1])
    a = KG(left=[9000] * 40, gpu=1.0, max_idle_rounds=2)
    await a.run("task", None, None)
    assert len([c for c in a.calls if c[0] == "run"]) >= 4         # not stopped after the first two quick rounds


def test_the_version_tool_ships_identically_in_image_and_grader():
    d = os.path.join(ROOT, "experiments", "demo-tasks")
    src = open(os.path.join(d, "tools", "version")).read()
    for t in ("serve-qwen35-2b", "serve-ming-tts", "serverbench-qwen38-27b-int4", "serverbench-gemma4-e4b-it",
              "hy4-flash-fp8-moe", "imagegen-zimage-turbo"):
        for where in ("environment", "tests"):
            assert open(os.path.join(d, t, where, "version")).read() == src, (t, where)


def test_version_publish_restore_and_what_the_grader_restores(tmp_path):
    import subprocess
    tool = os.path.join(ROOT, "experiments", "demo-tasks", "tools", "version")
    app = tmp_path / "app"
    (app / "engine").mkdir(parents=True)
    (app / ".cache").mkdir()
    (app / ".cache" / "kernels").write_text("cached")
    env = dict(os.environ, VERSION_APP=str(app))
    run = lambda *a: subprocess.run(["python3", tool, *a], env=env, capture_output=True, text=True)  # noqa: E731
    (app / "serve.sh").write_text("v1")
    assert run("engine one, 10x").returncode == 0
    (app / "serve.sh").write_text("v2")
    (app / "engine" / "new.py").write_text("x")
    assert "published v2" in run("engine two, 12x").stdout
    (app / "serve.sh").write_text("broken experiment")            # unpublished work in progress
    (app / "scratch.py").write_text("junk")
    assert run("head").stdout.strip() == "v2"
    assert run("restore", "v2", "--quiet").returncode == 0           # what test.sh does before grading
    assert (app / "serve.sh").read_text() == "v2" and not (app / "scratch.py").exists()
    assert (app / ".cache" / "kernels").read_text() == "cached"      # caches are kept
    assert "changed  serve.sh" in run("show", "v2").stdout and "added    engine/new.py" in run("show", "v2").stdout


def test_version_notes_a_publish_that_was_not_measured(tmp_path):
    """A pilot agent published v1 after its last full test had failed (its fix was "verified separately").
    `version` still publishes, but says so; and names files changed after the newest passing full test."""
    import subprocess
    import time as _t
    tool = os.path.join(ROOT, "experiments", "demo-tasks", "tools", "version")
    app = tmp_path / "app"
    (app / "bench" / "results" / "r1").mkdir(parents=True)
    env = dict(os.environ, VERSION_APP=str(app))
    run = lambda *a: subprocess.run(["python3", tool, *a], env=env, capture_output=True, text=True).stdout  # noqa: E731
    (app / "moe.py").write_text("v1")
    assert "no full test of /app was found" in run("first")
    rep = app / "bench" / "results" / "r1" / "full-test.json"
    rep.write_text(json.dumps({"status": "failed"}))
    assert "did not pass (failed)" in run("after a failed test")
    rep.write_text(json.dumps({"status": "passed"}))
    old = _t.time() - 60
    os.utime(app / "moe.py", (old, old))
    assert "note:" not in run("measured")                              # nothing changed since the passing test
    (app / "NOTES.md").write_text("notes")                              # notes do not count
    (app / "moe.py").write_text("v2, untested")
    out = run("changed since")
    assert "1 file(s) changed after the newest passing full test" in out and "moe.py" in out and "NOTES" not in out
