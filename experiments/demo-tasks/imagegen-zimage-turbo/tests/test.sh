#!/bin/bash
# Verifier entrypoint (runs in a GPU job container: one L40, the agent's /app, no network).
mkdir -p /logs/verifier
cd /tests
# The graded server is the last published version (`version "why"`), else /app as it is.
V=$(VERSION_APP=/app python3 /tests/version head 2>/dev/null)
if [ -n "$V" ]; then
  VERSION_APP=/app python3 /tests/version restore "$V" --quiet && echo "grading published version $V" \
    || { echo "could not restore published version $V; reward 0"; echo '{"reward": 0.0}' > /logs/verifier/reward.json; exit 0; }
else
  echo "no version was published: grading /app as it is"
fi
echo "${V:-working-tree}" > /logs/verifier/graded_version.txt
timeout "${GRADER_TIMEOUT:-3300}" python3 /tests/grade.py 2>&1 | tee /logs/verifier/grader.log
if [ ! -s /logs/verifier/reward.json ]; then
  echo '{"reward": 0.0}' > /logs/verifier/reward.json
  echo "grader produced no reward.json; reward 0"
fi
cat /logs/verifier/reward.json
