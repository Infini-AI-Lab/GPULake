#!/bin/bash
# THE CONTRACT: the grader starts your engine with exactly `bash /app/serve.sh` (cwd /app, one GPU,
# MODEL_PATH=/models/Qwen3.5-2B, PORT=8000, no network). It must serve /health and /v1/completions on
# 0.0.0.0:8000. Replace the line below with your engine; everything it needs must live under /app.
exec python3 /app/baseline/server.py
