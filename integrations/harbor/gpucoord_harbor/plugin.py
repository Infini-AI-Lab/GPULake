"""Harbor job plugin: makes gpucoord trials time-correct.

    harbor run -c job.yaml --plugin gpucoord_harbor:GpucoordPlugin

Harbor's `[verifier] timeout_sec` covers the whole verification. Without this plugin a verifier that
waits in gpucoord's queue (busy pool) spends its test budget waiting and can end in VerifierTimeoutError.
With it:
  * AGENT_END: the agent's leases are released at once (GPUs go back to the pool before artifact
    collection, and the agent's leftover jobs are stopped);
  * VERIFICATION_START (emitted *before* Harbor starts the verifier timer): the verifier's GPUs are
    leased, waiting in the queue as long as needed (`gpucoord_verifier_wait_s`); the test command then
    runs on the granted lease.
"""
from __future__ import annotations

from typing import Any

from harbor.models.job.plugin import BaseJobPlugin
from harbor.trial.hooks import TrialEvent, TrialHookEvent

from .environment import ENVIRONMENTS


class GpucoordPlugin(BaseJobPlugin):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    async def on_job_start(self, job) -> None:
        job.add_hook(TrialEvent.AGENT_END, self._agent_end)
        job.add_hook(TrialEvent.VERIFICATION_START, self._verification_start)

    async def on_job_end(self, job_result) -> None:
        return None

    @staticmethod
    async def _agent_end(event: TrialHookEvent) -> None:
        env = ENVIRONMENTS.get(event.trial_name)
        if env is not None:
            await env.gc_agent_ended()

    @staticmethod
    async def _verification_start(event: TrialHookEvent) -> None:
        env = ENVIRONMENTS.get(event.trial_name)
        if env is not None:
            await env.gc_before_verification()
