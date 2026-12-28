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
    procs: list[tuple[int, int]] = field(default_factory=list)  # (pid, used MiB; -1 if NVML doesn't say)
    compute_cap: str = ""      # e.g. "9.0"
    max_sm_clock_mhz: int = 0
    sm_count: int = 0          # streaming multiprocessors (0: unknown)
    mem_bw_gbps: int = 0       # peak DRAM bandwidth, GB/s (0: unknown)
    types: list[str] = field(default_factory=list)   # a rented backend: the GPU types this slot can be rented as


CORES_PER_SM = {"7": 64, "8.0": 64}   # FP32 cores per SM; 128 for 8.6, 8.9, 9.x, 10.x, 12.x


def sm_count(cuda_cores: int, cc: str) -> int:
    per = CORES_PER_SM.get(cc) or CORES_PER_SM.get(cc.split(".")[0]) or 128
    return cuda_cores // per if cuda_cores else 0


class NoGpuInventory:
    """A host without (usable) NVIDIA GPUs: the coordinator only schedules rented GPUs (`backends:`)."""
    cuda_driver = ""

    def gpus(self) -> list[GpuInfo]:
        return []


def local_inventory(setting="auto", log=None):
    """NVML on this host. setting: "auto" (no NVML/driver: no local GPUs, with a warning), True (must work),
    False (never look: a laptop or CPU server that only rents GPUs)."""
    if setting is False or str(setting).lower() in ("false", "no", "off", "0"):
        return NoGpuInventory()
    try:
        return NvmlInventory()
    except Exception as e:
        if setting is True or str(setting).lower() in ("true", "yes", "on", "1"):
            raise SystemExit(f"local_gpus is on, but NVML is not usable here: {e}")
        if log:
            log.warning("no local GPUs (NVML: %s): only rented GPUs (`backends:`) are scheduled", e)
        return NoGpuInventory()


class NvmlInventory:
    def __init__(self):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self._static: dict[int, tuple[str, int]] = {}
        try:
            v = pynvml.nvmlSystemGetCudaDriverVersion()
            self.cuda_driver = f"{v // 1000}.{v % 1000 // 10}"
        except Exception:
            self.cuda_driver = ""

    def _static_info(self, i, h) -> tuple[str, int]:
        if i not in self._static:
            nv = self.nv
            try:
                cc = "%d.%d" % nv.nvmlDeviceGetCudaComputeCapability(h)
            except Exception:
                cc = ""
            try:
                clk = int(nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM))
            except Exception:
                clk = 0
            try:
                sms = sm_count(int(nv.nvmlDeviceGetNumGpuCores(h)), cc)
            except Exception:
                sms = 0
            try:   # bus width (bits) x memory clock x 2 (double data rate)
                bw = int(nv.nvmlDeviceGetMemoryBusWidth(h) / 8 * nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)
                         * 2 / 1000)
            except Exception:
                bw = 0
            self._static[i] = (cc, clk, sms, bw)
        return self._static[i]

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
            procs: dict[int, int] = {}
            for fn in (nv.nvmlDeviceGetComputeRunningProcesses, nv.nvmlDeviceGetGraphicsRunningProcesses):
                try:
                    for p in fn(h):
                        used = p.usedGpuMemory
                        procs[p.pid] = max(procs.get(p.pid, -1), used // 2**20 if isinstance(used, int) else -1)
                except nv.NVMLError:
                    pass
            cc, clk, sms, bw = self._static_info(i, h)
            out.append(GpuInfo(uuid, i, name, mem.used // 2**20, mem.total // 2**20, util, sorted(procs),
                               sorted(procs.items()), cc, clk, sms, bw))
        return out


class FakeInventory:
    def __init__(self, n: int = 4):
        self.state = {f"GPU-fake-{i}": GpuInfo(f"GPU-fake-{i}", i, "FakeGPU", 0, 81920, compute_cap="9.0",
                                               max_sm_clock_mhz=1980) for i in range(n)}
        self.cuda_driver = "12.8"

    def gpus(self) -> list[GpuInfo]:
        return list(self.state.values())

    def set_busy(self, uuid: str, busy: bool = True):
        self.set_procs(uuid, [(4242, 4096)] if busy else [])

    def set_procs(self, uuid: str, procs: list[tuple[int, int]], extra_mem_mib: int = 0):
        g = self.state[uuid]
        g.procs = sorted(procs)
        g.pids = sorted(p for p, _ in procs)
        g.mem_used_mib = sum(max(m, 0) for _, m in procs) + extra_mem_mib


def resolve(gpus: list[GpuInfo], spec) -> GpuInfo:
    """Resolve an index (int or digit string) or a (prefix of a) UUID."""
    s = str(spec)
    if s.isdigit():
        for g in gpus:
            if g.index == int(s):
                return g
    exact = [g for g in gpus if g.uuid == s]
    if exact:
        return exact[0]
    hits = [g for g in gpus if g.uuid.startswith(s) or g.uuid.startswith("GPU-" + s)]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"unknown or ambiguous GPU {spec!r}")
