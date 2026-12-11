"""AMD ROCm job runner.

RocmRunner subclasses the existing DockerRunner; only the GPU arguments differ
(no `--gpus`, instead /dev/kfd + /dev/dri + HIP/ROCR visible-device env vars).
Sandboxes, snapshots, volumes-from and network-sharing all keep working.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import replace

from .runner import (DockerRunner, RunnerError, GpuFault, MachineUnavailable,
                     GPU_START_ERRORS, JOB_PREFIX)

ROCM_GPU_START_ERRORS = GPU_START_ERRORS + (
    "amdgpu", "kfd", "rocm", "hip", "hsa", "invalid device", "out of memory",
)
class RocmRunner(DockerRunner):
    """DockerRunner whose job containers see the host's AMD GPUs.

    The kfd device plus one render node expose all AMD GPUs to the container;
    per-GPU selection happens through HIP/ROCR visible-device env vars (indices).
    """

    def __init__(self, *a, render_node: str = "/dev/dri/renderD128", rocm_mounts: list[str] = (), **kw):
        super().__init__(*a, **kw)
        self.render_node = render_node
        self.rocm_mounts = [m for m in (rocm_mounts or ()) if m]
        self._gpu_index_by_uuid: dict[str, int] = {}

    def set_inventory(self, inv):
        """The backends layer hands us the inventory so start() can map uuid -> index."""
        self._gpu_index_by_uuid = {g.uuid: g.index for g in inv.gpus()}

    def _gpu_args(self, gpu_uuids: list[str]) -> list[str]:
        indices = ",".join(
            str(self._gpu_index_by_uuid.get(u, i))
            for i, u in enumerate(gpu_uuids)
        )
        args = ["--device", "/dev/kfd"]
        if os.path.exists(self.render_node):
            args += ["--device", self.render_node]
        args += ["--group-add", "video",
                 "-e", f"HIP_VISIBLE_DEVICES={indices}",
                 "-e", f"ROCR_VISIBLE_DEVICES={indices}"]
        if self.cfg.get("hsa_gfx"):
            args += ["-e", f"HSA_OVERRIDE_GFX_VERSION={self.cfg['hsa_gfx']}"]
        for m in self.rocm_mounts:  # host ROCm SDK dirs, mounted read-only
            args += ["-v", f"{m}:{m}:ro"]
        for m in self.cfg.get("extra_ro_mounts") or []:  # e.g. the uv python + venv
            args += ["-v", f"{m}:{m}:ro"]
        return args

    # --- DockerRunner.start() calls the module-level `sh(...)` for every docker
    # command, including the `docker run` with `--gpus device=<uuids>`. We swap
    # the module's `sh` for the duration of one start() so those two tokens are
    # replaced by our AMD device args; everything else (watch, reattach, rm)
    # keeps working unchanged.
    async def start(self, job_id: int, lease_id: int, gpu_uuids: list[str], sb,
                    argv: list[str], cwd: str, env: dict[str, str], user: str,
                    snapshot: bool = False, pretaken: bool = False) -> str:
        from . import runner as runner_mod
        self._pending_gpu_args = self._gpu_args(gpu_uuids)
        # The job must run on a ROCm-capable image (the sandbox's image may not
        # have the ROCm userspace). Mount the host's ROCm SDK dirs read-only so
        # host-built venvs work inside the job.
        # A sandbox image rarely has the ROCm userspace: run on a ROCm base image
        # instead, with the host's SDK / venv dirs mounted read-only (below).
        want_rocm_image = self.cfg.get("default_image")
        if want_rocm_image and sb.image != want_rocm_image:
            sb = replace(sb, image=want_rocm_image)
        orig_sh = runner_mod.sh

        async def amd_sh(*args, timeout=60):
            out, skip = [], False
            for a in args:
                if skip:
                    skip = False
                    continue
                if a == "--gpus":
                    out.extend(self._pending_gpu_args)
                    skip = True  # the next token is the device=<...> value
                    continue
                out.append(a)
            return await orig_sh(*out, timeout=timeout)

        runner_mod.sh = amd_sh
        try:
            return await super().start(job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user,
                                       snapshot=snapshot, pretaken=pretaken)
        finally:
            runner_mod.sh = orig_sh
