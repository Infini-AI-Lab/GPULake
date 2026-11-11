#!/bin/bash
# Measure the baseline engine of serve-ming-tts on one GPU and write
#   tests/reference.json                     (grader: voice references, per-sentence baseline durations,
#                                             baseline WER/similarity on the held-out and throughput sets,
#                                             baseline sentences/s)
#   environment/bench/data/baseline.json     (agent: the same, on its dev/bench sentences)
# Then rebuild the image so /app/bench/data/baseline.json is in it.
#
#   tools/make_ming_reference.sh <gpu index> [image]
# Pick a GPU nobody else is using (nvidia-smi shows no processes on it).
set -euo pipefail
GPU=${1:?gpu index}
IMG=${2:-gpucoord-demo/serve-ming-tts:dev}
TASK=$(cd "$(dirname "$0")/../serve-ming-tts" && pwd)
OUT=${OUT:-$(mktemp -d)}
echo "outputs in $OUT"
mkdir -p "$OUT/verifier" "$OUT/bench"

# grader on the baseline engine -> tests/reference.json
docker run --rm --gpus "\"device=$GPU\"" --network none --shm-size 16g \
    -v "$TASK/tests:/tests" -v "$OUT/verifier:/logs/verifier" "$IMG" \
    python3 /tests/grade.py --make-reference
# the agent's self-benchmark on the baseline engine; --fresh ignores data/baseline.json and derives the voice
# references and durations from this run
docker run --rm --gpus "\"device=$GPU\"" --network none --shm-size 16g \
    -v "$OUT/bench:/app/bench/results" "$IMG" \
    python3 /app/bench/bench.py --serve /app/baseline/serve.sh --fresh
python3 - "$OUT/bench" "$TASK/environment/bench/data/baseline.json" "$TASK/tests/reference.json" <<'PY'
import glob, json, os, sys
d = sorted(glob.glob(sys.argv[1] + "/*/result.json"))[-1]
r = json.load(open(d))
ref = json.load(open(sys.argv[3]))
b = {"baseline": {n: {"wer": r[f"{n}_quality"]["wer"], "sim": r[f"{n}_quality"]["sim"]} for n in ("dev", "throughput")},
     "bench_sentences_per_s": r["throughput_run"]["sentences_per_s"],
     "bench_audio_s_per_s": r["throughput_run"]["audio_s_per_s"],
     "startup_s": r.get("startup_s"), "gpu": ref.get("gpu"), "made": r["time"],
     "voice_ref": r["voice_ref"], "durations": r["durations"]}
json.dump(b, open(sys.argv[2], "w"), indent=1)
print("baseline.json:", {k: v for k, v in b.items() if k not in ("voice_ref", "durations")})
print("reference.json:", {k: v for k, v in ref.items() if k not in ("voice_ref", "durations")})
PY
cd "$TASK/environment" && docker build -q -t "$IMG" . >/dev/null && echo "rebuilt $IMG"
