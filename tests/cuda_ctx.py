"""Hold a CUDA context on the first visible GPU for N seconds, using only the driver API (no torch).
Used by the integration tests to put a real process on a GPU:  python3 cuda_ctx.py SECONDS"""
import ctypes
import sys
import time

cu = ctypes.CDLL("libcuda.so.1")
assert cu.cuInit(0) == 0, "cuInit failed"
dev, ctx = ctypes.c_int(), ctypes.c_void_p()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0, "cuCtxCreate failed"
print("context ready", flush=True)
time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 60)
