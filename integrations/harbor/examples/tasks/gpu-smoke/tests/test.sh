#!/bin/bash
mkdir -p /logs/verifier
ok=1
grep -q "^GPU 0: NVIDIA" /app/gpu.txt || { echo "gpu.txt missing or wrong: $(cat /app/gpu.txt 2>&1)"; ok=0; }
# the verifier also runs on a gpucoord GPU when the task declares gpus = N
nvidia-smi -L > /logs/verifier/verifier_gpu.txt 2>&1 || { echo "verifier has no GPU"; ok=0; }
[ -f /app/README.txt ] || { echo "image content not visible in /app"; ok=0; }
echo $ok > /logs/verifier/reward.txt
