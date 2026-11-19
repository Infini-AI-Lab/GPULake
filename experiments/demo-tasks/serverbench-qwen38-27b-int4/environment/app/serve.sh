# Starter launcher for qwen3_8_27b_int4_standard_1xH200.
# Generated task bar: p90 TTFT <= 13,680.3 ms; p90 TPOT <= 52.7699 ms.
# AGENT_TASK.md is the task's specification.

set -e
APP_DIR="${APP_DIR:-/app}"
[ -r "$APP_DIR/gpu_env.sh" ] && . "$APP_DIR/gpu_env.sh"
exec python3 "$APP_DIR/server.py"
