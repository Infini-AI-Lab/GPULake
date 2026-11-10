#!/bin/bash
mkdir -p /logs/verifier
ok=1
grep -q "^GPU 0: NVIDIA" /app/gpu.txt || { echo "gpu.txt missing or wrong: $(cat /app/gpu.txt 2>&1)"; ok=0; }
nvidia-smi -L > /logs/verifier/verifier_gpu.txt 2>&1 || { echo "verifier has no GPU"; ok=0; }
# the GPU job that runs this script shares the sandbox's network namespace: still no internet
if python3 -c "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)" 2>/dev/null; then
  echo "internet reachable from the GPU job"; ok=0
fi
echo $ok > /logs/verifier/reward.txt
