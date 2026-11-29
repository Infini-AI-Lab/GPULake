#!/bin/bash
# Oracle: the starter as it is (the diffusers pipeline, one image at a time), declared at one lane. Measures the
# pipeline end to end; it is the floor, not a target.
set -e
echo '{"offered_concurrency": 1}' > /app/concurrency.json
version "starter, offered_concurrency 1 (oracle)"
