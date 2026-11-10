"""Keep every SM of the first visible GPU busy for SECONDS (real GPU work, measurable with nvidia-smi).

Uses only the CUDA driver API through ctypes and a small PTX kernel that spins on the SM clock, so it runs in
any image with python3 (libcuda comes from the NVIDIA container runtime). Prints one JSON line when done.

    python3 gpu_work.py SECONDS
"""
import ctypes
import json
import sys
import time

PTX = rb"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry spin(.param .u64 cycles)
{
  .reg .u64 %rd<5>;
  .reg .pred %p;
  ld.param.u64 %rd1, [cycles];
  mov.u64 %rd2, %clock64;
LOOP:
  mov.u64 %rd3, %clock64;
  sub.u64 %rd4, %rd3, %rd2;
  setp.lt.u64 %p, %rd4, %rd1;
  @%p bra LOOP;
  ret;
}
"""


def ck(r, what):
    if r != 0:
        raise SystemExit(f"{what} failed: CUDA error {r}")


def main(seconds: float) -> dict:
    t_start = time.time()
    cu = ctypes.CDLL("libcuda.so.1")
    ck(cu.cuInit(0), "cuInit")
    dev, ctx, mod, fn = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ck(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
    ck(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(PTX)), "cuModuleLoadData")
    ck(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"spin"), "cuModuleGetFunction")
    sms, khz = ctypes.c_int(), ctypes.c_int()
    ck(cu.cuDeviceGetAttribute(ctypes.byref(sms), 16, dev), "SM count")       # MULTIPROCESSOR_COUNT
    ck(cu.cuDeviceGetAttribute(ctypes.byref(khz), 13, dev), "clock rate")     # CLOCK_RATE (kHz)
    cycles = ctypes.c_uint64(int(khz.value * 1000 * 0.05))                     # ~50 ms per launch
    arg = ctypes.c_void_p(ctypes.addressof(cycles))
    params = (ctypes.c_void_p * 1)(arg)
    t_ready = time.time()
    launches = 0
    while time.time() - t_ready < seconds:
        ck(cu.cuLaunchKernel(fn, sms.value * 4, 1, 1, 256, 1, 1, 0, None, params, None), "cuLaunchKernel")
        ck(cu.cuCtxSynchronize(), "cuCtxSynchronize")
        launches += 1
    t_end = time.time()
    return {"setup_s": round(t_ready - t_start, 3), "work_s": round(t_end - t_ready, 3), "launches": launches,
            "sms": sms.value}


if __name__ == "__main__":
    print(json.dumps(main(float(sys.argv[1]))), flush=True)
