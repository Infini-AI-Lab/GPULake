"""Holds 1 GB on the GPU forever; records the pre-expiry signal. Killed at lease expiry.

    python3 sig_job.py <record-file>
"""
import os
import signal
import sys
import time

path = sys.argv[1]


def on_usr1(*_):
    with open(path, "a") as f:
        f.write(f"USR1 {time.time()}\n")


signal.signal(signal.SIGUSR1, on_usr1)
if os.environ.get("STRESS_LIGHT") != "1":
    import torch
    buf = torch.empty(2**30, dtype=torch.uint8, device="cuda:0")
with open(path, "a") as f:
    f.write(f"START {time.time()}\n")
while True:
    time.sleep(1)
