"""GPU workload run inside a job container: checks it sees exactly the leased GPUs, then holds some
memory and runs matmuls for a while.

    python3 gpu_job.py <uuid,uuid | AUTO<n>> <seconds> <mem_gb>
With STRESS_LIGHT=1 it only checks visibility with nvidia-smi and sleeps (no CUDA context).
"""
import json
import os
import subprocess
import sys
import time

LIGHT = os.environ.get("STRESS_LIGHT") == "1"  # no CUDA: only check visibility, then sleep
exp, secs, mem = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
uuids = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).split()
if LIGHT:
    ok = (len(uuids) == int(exp[4:] or 1)) if exp.startswith("AUTO") else sorted(uuids) == sorted(exp.split(","))
    time.sleep(secs)
    print(json.dumps({"ok": ok, "n": len(uuids), "uuids": uuids, "light": True}), flush=True)
    sys.exit(0 if ok else 3)
import torch  # noqa: E402

n = torch.cuda.device_count()
if exp.startswith("AUTO"):
    ok = n == len(uuids) == int(exp[4:] or 1)
else:
    ok = n == len(uuids) and sorted(uuids) == sorted(exp.split(","))
bufs = [torch.empty(int(mem * 2**30), dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
mats = [torch.randn(4096, 4096, device=f"cuda:{i}") for i in range(n)]
t0, iters = time.time(), 0
while time.time() - t0 < secs:
    for m in mats:
        m @ m
    torch.cuda.synchronize()
    iters += 1
print(json.dumps({"ok": ok, "n": n, "uuids": uuids, "iters": iters}), flush=True)
sys.exit(0 if ok else 3)
