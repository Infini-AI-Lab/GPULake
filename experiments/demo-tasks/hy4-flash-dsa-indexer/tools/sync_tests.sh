#!/bin/bash
# Copy the frozen pieces the verdict uses into tests/ (the verdict never reads the image's copies).
set -e
cd "$(dirname "$0")/.."
rm -rf tests/hy4idx && cp -r environment/hy4idx tests/hy4idx && rm -rf tests/hy4idx/__pycache__
cp environment/version tests/
chmod +x tests/test.sh tests/version solution/solve.sh
echo "tests/ synced: $(ls tests | tr '\n' ' ')"
