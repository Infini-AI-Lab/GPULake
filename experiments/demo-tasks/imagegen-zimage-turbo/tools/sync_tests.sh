#!/bin/bash
# Copy the frozen pieces the verdict uses into tests/ (the verdict never reads the image's copies).
set -e
cd "$(dirname "$0")/.."
rm -rf tests/imagegen && cp -r environment/imagegen tests/imagegen && rm -rf tests/imagegen/__pycache__
cp environment/version tests/
chmod +x tests/test.sh tests/version
[ -x solution/solve.sh ] && true
echo "tests/ synced: $(ls tests | tr '\n' ' ')"
