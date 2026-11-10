#!/usr/bin/env bash
# Example: launch an agent sandbox that can use the GPU coordinator.
#   examples/launch_sandbox.sh <agent-name> <workspace-dir> <image> [extra docker run args...]
# The sandbox itself gets no GPUs. It gets GPU_COORD_URL / GPU_COORD_TOKEN and the `gpurun`
# client; GPU work runs in sibling job containers that share its volumes and network.
set -euo pipefail
agent=$1 ws=$2 image=$3; shift 3
user=${GPUCOORD_USER:-$USER}
here=$(cd "$(dirname "$0")/.." && pwd)
gpuctl=${GPUCTL:-$here/.venv/bin/gpuctl}

# The workspace MUST be a volume or bind mount: job containers only see the sandbox's mounts.
# The container name binds the token to this sandbox (it is rejected from anywhere else), and
# the agent's leases are released automatically when the container goes away.
# shellcheck disable=SC2046
docker run -d $("$gpuctl" docker-args --user "$user" --agent "$agent" --container "$agent" --ttl 7d) \
  -v "$ws:/work" -w /work "$@" "$image" sleep infinity

# For Claude Code inside the sandbox, register the MCP server (or ship the .mcp.json below):
#   claude mcp add --transport http gpu "$GPU_COORD_URL/mcp" --header "Authorization: Bearer $GPU_COORD_TOKEN"
# .mcp.json:
#   {"mcpServers": {"gpu": {"type": "http", "url": "${GPU_COORD_URL}/mcp",
#                           "headers": {"Authorization": "Bearer ${GPU_COORD_TOKEN}"}}}}
#
# When the sandbox is torn down:  gpuctl token revoke --agent <agent-name>
