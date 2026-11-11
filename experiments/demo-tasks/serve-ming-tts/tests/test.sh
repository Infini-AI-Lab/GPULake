#!/bin/bash
# Verifier entrypoint (runs in a GPU job container: one GPU, the agent's /app, no network).
mkdir -p /logs/verifier
cd /tests
timeout "${GRADER_TIMEOUT:-3400}" python3 /tests/grade.py 2>&1 | tee /logs/verifier/grader.log
if [ ! -s /logs/verifier/reward.json ]; then
  echo '{"reward": 0.0}' > /logs/verifier/reward.json
  echo "grader produced no reward.json; reward 0"
fi
cat /logs/verifier/reward.json
