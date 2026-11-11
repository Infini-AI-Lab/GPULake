#!/bin/bash
# Measure the baseline engine of serve-qwen35-2b on one GPU and write
#   tests/reference.json                     (grader: baseline accuracy on the held-out 50, throughput)
#   environment/bench/data/baseline.json     (agent: the same numbers on its dev/bench data)
# Then rebuild the image so /app/bench/data/baseline.json is in it.
#
#   tools/make_qwen35_reference.sh <gpu index> [image]
# Pick a GPU nobody else is using (nvidia-smi shows no processes on it).
set -euo pipefail
GPU=${1:?gpu index}
IMG=${2:-gpucoord-demo/serve-qwen35-2b:dev}
TASK=$(cd "$(dirname "$0")/../serve-qwen35-2b" && pwd)
OUT=${OUT:-$(mktemp -d)}
echo "outputs in $OUT"

# grader on the baseline engine -> tests/reference.json
docker run --rm --gpus "\"device=$GPU\"" --network none --shm-size 16g \
    -v "$TASK/tests:/tests" -v "$OUT/verifier:/logs/verifier" "$IMG" \
    python3 /tests/grade.py --make-reference
# the agent's self-benchmark on the baseline engine -> bench/data/baseline.json
docker run --rm --gpus "\"device=$GPU\"" --network none --shm-size 16g \
    -v "$OUT/bench:/app/bench/results" "$IMG" \
    python3 /app/bench/bench.py --serve /app/baseline/serve.sh
python3 - "$OUT/bench" "$TASK/environment/bench/data/baseline.json" "$TASK/tests/reference.json" <<'EOF'
import glob, json, sys
r = json.load(open(sorted(glob.glob(sys.argv[1] + "/*.json"))[-1]))
ref = json.load(open(sys.argv[3]))
b = {"dev_correct": r["dev_accuracy"]["correct"], "bench_tok_per_s": r["throughput"]["tok_per_s"],
     "startup_s": r.get("startup_s"), "gpu": ref.get("gpu"), "made": r["time"]}
json.dump(b, open(sys.argv[2], "w"), indent=1)
print("baseline.json:", b)
print("reference.json:", ref)
EOF
cd "$TASK/environment" && docker build -q -t "$IMG" . >/dev/null && echo "rebuilt $IMG"
