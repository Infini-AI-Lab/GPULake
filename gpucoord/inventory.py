"""GPU inventory via NVML (plus a fake for tests)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GpuInfo:
    uuid: str
    index: int
    name: str = ""
    mem_used_mib: int = 0
    mem_total_mib: int = 0
    util: int = 0
    pids: list[int] = field(default_factory=list)


class NvmlInventory:
    def __init__(self):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()

    def gpus(self) -> list[GpuInfo]:
        nv = self.nv
        out = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            uuid = nv.nvmlDeviceGetUUID(h)
            uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
            name = nv.nvmlDeviceGetName(h)
            name = name.decode() if isinstance(name, bytes) else name
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            try:
                util = nv.nvmlDeviceGetUtilizationRates(h).gpu
            except nv.NVMLError:
                util = 0
            pids = []
            for fn in (nv.nvmlDeviceGetComputeRunningProcesses, nv.nvmlDeviceGetGraphicsRunningProcesses):
                try:
                    pids += [p.pid for p in fn(h)]
                except nv.NVMLError:
                    pass
            out.append(GpuInfo(uuid, i, name, mem.used // 2**20, mem.total // 2**20, util, sorted(set(pids))))
        return out


class FakeInventory:
    def __init__(self, n: int = 4):
        self.state = {f"GPU-fake-{i}": GpuInfo(f"GPU-fake-{i}", i, "FakeGPU", 0, 81920) for i in range(n)}

    def gpus(self) -> list[GpuInfo]:
        return list(self.state.values())

    def set_busy(self, uuid: str, busy: bool = True):
        g = self.state[uuid]
        g.pids = [4242] if busy else []
        g.mem_used_mib = 4096 if busy else 0


def resolve(gpus: list[GpuInfo], spec) -> GpuInfo:
    """Resolve an index (int or digit string) or a (prefix of a) UUID."""
    s = str(spec)
    if s.isdigit():
        for g in gpus:
            if g.index == int(s):
                return g
    hits = [g for g in gpus if g.uuid.startswith(s) or g.uuid.startswith("GPU-" + s)]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"unknown or ambiguous GPU {spec!r}")
