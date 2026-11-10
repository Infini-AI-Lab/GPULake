# gpucoord quick reference

| Command | What it does |
|---|---|
| `gpurun request GPUS HOURS -p "purpose" -w SECS --retry-denied` | Request a lease; exit 0 granted, 3 queued, 4 denied. |
| `gpurun wait LEASE -t SECS` | Wait for a queued lease. |
| `gpurun LEASE -- CMD...` | Run CMD on the leased GPU; exits with CMD's exit code. |
| `gpurun --detach LEASE -- CMD...` / `gpurun logs -f JOB` | Background job and its output. |
| `gpurun extend LEASE HOURS` | Extend a lease. |
| `gpurun release LEASE` / `gpurun release --all` | Give the lease back. |
| `gpurun status` | Your leases and jobs. |

Plain jobs see your mounted workspace (e.g. /app). Inside a job the GPU is `cuda:0`.
