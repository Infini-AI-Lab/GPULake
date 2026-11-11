#!/bin/bash
# THE CONTRACT: the grader starts your engine with exactly `bash /app/serve.sh` (cwd /app, one GPU,
# MODEL_PATH=/models/Ming-3.0-tts-0.5B, PORT=8000, no network). It must serve /health and
# /v1/audio/speech on 0.0.0.0:8000. Replace the line below with your engine; everything it needs must live
# under /app (Ming's reference code is at /opt/ming-tts; copy what you change into /app).
exec python3 /app/baseline/server.py
