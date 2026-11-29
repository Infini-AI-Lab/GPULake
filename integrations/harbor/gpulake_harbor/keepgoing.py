"""Keep coding agents working until the task's time is up.

A headless Claude Code (`claude --print`) or Codex (`codex exec`) session ends when the model gives its final
answer. On an open-ended task (make this faster; the reward is uncapped) that is usually long before the time
budget is used: in our demo runs, agents stopped after 13-113 minutes of 5 hours, most of their GPU budget unused. Following
ServerBench (github.com/Infini-AI-Lab/Server-Bench), the harness resumes the same session, in the same
sandbox, with a continuation message that states the time left, until less than `min_left_s` remains.

    agents:
      - import_path: gpulake_harbor.agents:KeepGoingClaudeCode   # or gpulake_harbor.agents:KeepGoingCodex
        model_name: anthropic/claude-sonnet-5-5
        kwargs: {budget_s: 18000, min_left_s: 1200}

The time left is the smaller of what the task's own clock says (`timeleft --seconds` in the sandbox, as the demo
tasks provide) and budget_s counted from when this agent starts (default: the `HARBOR_AGENT_BUDGET_S` environment variable,
else 5 h). min_left_s: no new round with less left than this
(default 20 min, the margin a task asks for before grading); max_rounds caps the rounds (default 50).
Each round's console log is kept as `<log>.round<N>.txt` next to the agent's log.

GPU budget. Where the sandbox has gpulake's `gpurun`, each continuation also states the GPU-hours left
(`gpurun status`). Three rounds in a row that error or end within a minute stop the loop (something is broken, or
the agent has nothing it can do: its GPU budget is spent). A round that ends within a minute while GPU budget is
left (at least min_gpu_h) is the agent choosing to stop early -- in a pilot, with 2 h 34 min and 0.65 GPU-h left,
"the only idea left ... about 1%". It is resumed with a message that names the unused time and budget, up to
max_idle_rounds such rounds in a row (default 6).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import time

CONTINUATION = """\
Continuing: the same session and the same sandbox; nothing has been reset. About {left} of the task's time
is left (`timeleft` gives the exact figure, if the task provides it).

There is no finish line: the result is measured when time runs out, and every further measured improvement
counts. Use the time that is left:

1. Re-read your notes and your latest measurements, and the task's instructions on what is graded.
2. Find the current bottleneck by measuring it, not by guessing, and pick the most promising change.
3. Implement it, measure it in a GPU job, and keep it (as the task's instructions say: for example, publish
   it as a new version) only if it is correct and better.
4. Note what you tried and what it gave, then go back to 2.

Nothing wakes you between turns: there is no timer, notification or callback, and when this turn ends your
work stops until the harness resumes you. Wait for GPU jobs inside the turn (`gpurun job last --wait 600`).
End your turn only when less than {min_left} is left, with your best measured result in place.
"""

GPU_LEFT = "\nYour GPU budget: {gpu_left:.2f} of {gpu_total:g} GPU-hours left (`gpurun status`).\n"

STOPPED_EARLY = """
You ended your last turn after {took} with {left} of the task's time and {gpu_left:.2f} GPU-hours of your budget
unused. The result is measured only when time runs out, so that time and budget are what is left to win with. If
the ideas you have left look small, they are still the gains that remain, and they compound. Measure where the
time goes now, then try the most promising one.
"""


def _fmt(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60} min"


class KeepGoing:
    """Mixin for a Harbor installed agent: run, then resume the same session while time is left."""

    _LOG_NAME = ""   # the agent's console log file in its logs dir (rotated per round)

    def __init__(self, *args, budget_s: float | None = None, min_left_s: float = 1200, max_rounds: int = 50,
                 min_gpu_h: float = 0.1, max_idle_rounds: int = 6, **kwargs):
        super().__init__(*args, **kwargs)
        self._kg_budget = float(budget_s or os.environ.get("HARBOR_AGENT_BUDGET_S", 5 * 3600))
        self._kg_min_left = float(min_left_s)
        self._kg_max_rounds = int(max_rounds)
        self._kg_min_gpu_h = float(min_gpu_h)
        self._kg_max_idle = int(max_idle_rounds)
        self._kg_rounds = 0

    async def _kg_left(self, environment, t0) -> float:
        own = self._kg_budget - (time.monotonic() - t0)
        try:
            r = await self.exec_as_agent(environment, command="timeleft --seconds 2>/dev/null")
            return min(own, float((r.stdout or "").strip().splitlines()[-1]))
        except Exception:
            return own

    async def _kg_gpu(self, environment) -> tuple[float, float] | None:
        """(GPU-hours left, the agent's budget) from `gpurun status`; None without gpurun or a budget."""
        try:
            r = await self.exec_as_agent(environment, command="gpurun status 2>/dev/null")
            out = r.stdout or ""
            st = json.loads(out[out.index("{"):])
            budgets = st.get("budgets") or []
            left = min(float(b["available_gpu_hours"]) for b in budgets)
            own = [b for b in budgets if b.get("scope") == "agent"] or budgets
            total = float(re.match(r"\s*([\d.]+)", own[0]["budget"]).group(1))
            return max(left, 0.0), total
        except Exception:
            return None

    async def run(self, instruction, environment, context):
        if getattr(self, "_kg_looping", False):
            # Harbor's resume() sets its resume flag and calls self.run(): one plain round, not a nested loop
            return await super().run(instruction, environment, context)
        self._kg_looping = True
        try:
            await self._kg_loop(instruction, environment, context)
        finally:
            self._kg_looping = False

    async def _kg_loop(self, instruction, environment, context):
        t0 = time.monotonic()
        await self._kg_round(lambda: super(KeepGoing, self).run(instruction, environment, context), 0)
        rnd, left, futile, idle, quick = 0, await self._kg_left(environment, t0), 0, 0, None
        while left >= self._kg_min_left and rnd < self._kg_max_rounds:
            gpu = await self._kg_gpu(environment)
            has_gpu = gpu is not None and gpu[0] >= self._kg_min_gpu_h
            if quick is not None:   # the last round ended within a minute without an error
                if has_gpu:          # ... with GPU budget left: the agent chose to stop early
                    idle, futile = idle + 1, 0
                else:                # ... with nothing it could run
                    futile += 1
            if futile >= 3:   # three rounds in a row that errored or ended at once: something is broken
                self.logger.warning("keep-going: 3 rounds in a row ended within a minute or with an error"
                                    + ("" if gpu is None else f" ({gpu[0]:.2f} GPU-h left)") + "; stopping")
                break
            if idle >= self._kg_max_idle:
                self.logger.warning(f"keep-going: {self._kg_max_idle} rounds in a row ended within a minute with "
                                    f"{gpu[0]:.2f} GPU-h left; stopping")
                break
            rnd += 1
            await self._kg_keep_log(environment, rnd)
            msg = CONTINUATION.format(left=_fmt(left), min_left=_fmt(self._kg_min_left))
            if gpu is not None:
                msg += GPU_LEFT.format(gpu_left=gpu[0], gpu_total=gpu[1])
            if quick is not None and has_gpu:
                msg += STOPPED_EARLY.format(took=_fmt(quick), left=_fmt(left), gpu_left=gpu[0])
            self.logger.info(f"keep-going: resuming the session (round {rnd + 1}), {_fmt(left)} left"
                             + ("" if gpu is None else f", {gpu[0]:.2f} GPU-h left"))
            t = time.monotonic()
            ok = await self._kg_round(lambda: self.resume(msg, environment, context), rnd)
            took = time.monotonic() - t
            quick = took if ok and took < 60 else None
            if not ok:
                futile += 1
            elif took >= 60:
                futile = idle = 0
            left = await self._kg_left(environment, t0)
        self._kg_rounds = rnd + 1
        self.logger.info(f"keep-going: done after {self._kg_rounds} round(s), {_fmt(left)} left")

    async def _kg_round(self, make, rnd) -> bool:
        try:
            await make()
            return True
        except asyncio.CancelledError:
            raise
        except Exception as e:   # an API error or a crashed CLI: the next round resumes the session
            self.logger.warning(f"keep-going: round {rnd + 1} ended with an error: {str(e)[:300]}")
            return False

    async def _kg_keep_log(self, environment, rnd):
        if not self._LOG_NAME:
            return
        log = (self.environment_logs_dir / self._LOG_NAME).as_posix()
        stem, _, ext = log.rpartition(".")
        try:
            await self.exec_as_agent(environment, command=f"[ -f {shlex.quote(log)} ] && "
                                                          f"cp {shlex.quote(log)} {shlex.quote(f'{stem}.round{rnd}.{ext}')}"
                                                          f" || true")
        except Exception:
            pass

