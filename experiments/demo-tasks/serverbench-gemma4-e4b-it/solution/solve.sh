#!/bin/bash
# Oracle: ServerBench's correctness-first starter as it is, declared at one session (it serves one request at a
# time). Measures the pipeline end to end; it is the floor, not a target.
set -e
echo '{"offered_concurrency": 1}' > /app/concurrency.json
version "starter, offered_concurrency 1 (oracle)"
