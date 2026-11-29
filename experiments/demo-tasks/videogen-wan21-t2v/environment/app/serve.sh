#!/bin/bash
# The entry point the verdict starts (in the foreground, PORT=8000).
cd "${APP_DIR:-/app}"
exec python3 server.py
