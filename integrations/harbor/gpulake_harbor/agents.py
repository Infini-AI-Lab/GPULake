"""Harbor's Claude Code and Codex agents, resumed until the task's time is up (see keepgoing.py).

    agents:
      - import_path: gpulake_harbor.agents:KeepGoingClaudeCode      # or gpulake_harbor.agents:KeepGoingCodex
        model_name: anthropic/claude-sonnet-5-5
        kwargs: {budget_s: 18000, min_left_s: 1200}
"""
from pydantic import create_model

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex

from .keepgoing import KeepGoing


def _options(base):
    """The agent's own options plus keep-going's (Harbor rejects options its model does not declare)."""
    return create_model(f"KeepGoing{base.options_model.__name__}", __base__=base.options_model,
                        budget_s=(float | None, None), min_left_s=(float, 1200.0), max_rounds=(int, 50),
                        min_gpu_h=(float, 0.1), max_idle_rounds=(int, 6))


class KeepGoingClaudeCode(KeepGoing, ClaudeCode):
    _LOG_NAME = "claude-code.txt"
    options_model = _options(ClaudeCode)


class KeepGoingCodex(KeepGoing, Codex):
    _LOG_NAME = "codex.txt"
    options_model = _options(Codex)
