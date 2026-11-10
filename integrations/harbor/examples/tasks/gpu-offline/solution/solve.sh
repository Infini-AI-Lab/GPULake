#!/bin/bash
set -e
gpurun batch -g 1 -t 0.05 -p "oracle: nvidia-smi" -- sh -c 'nvidia-smi -L | head -1 > /app/gpu.txt'
cat /app/gpu.txt
