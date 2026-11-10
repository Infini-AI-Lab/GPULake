# Stress test results (2026-11-09)

Deployed: `gpucoord` systemd user service with pool GPUs 4 and 5 (H200 NVL) on the shared 8-GPU host,
config `~/.gpucoord.yaml`, lingering enabled. Harness: `tests/stress/stress.py`.

| Run | Target | Jobs | Scale | Agent scenarios | Violations | Ledger overlaps | Leaks |
|---|---|---|---|---|---|---|---|
| light-1 | test instance (:7171) | nvidia-smi + sleep | 100×30 API cycles; 16 sandboxes / 4 nets / 15 min | many denied (bug, see below) | 0 / 937 samples | 0 / 3044 leases | none |
| light-2 (after fixes) | test instance (:7171) | nvidia-smi + sleep | same | **142/142 ok** | 0 / 1026 | 0 / 3131 | none |
| cuda-1 | **deployed** (:7070) | PyTorch on GPU | 50×20 API; 8 sandboxes / 2 nets / 10 min | restart bugs (pre-fix client) | 0 / 744 | 0 / 1023 | none |
| cuda-2 (after fixes) | **deployed** (:7070) | PyTorch on GPU | same | **36/36 ok**, 5 timeouts* | 0 / 983 | 0 / 1034 | none |

\* 2-GPU requests that waited out their 300 s limit. Another user's process was on GPU 4 for part of the
run (the monitor saw it in 447 of its samples), and the coordinator correctly did not hand that GPU out.

**API load:**
- 12,000 requests from 100 concurrent host agents in 17–21 s (560–690 req/s), with 0 errors.
- p99 latency 180–290 ms with 100 concurrent agents; under 100 ms for most calls with 50 (status p99 was
  379 ms in cuda-2).

**Faults, all handled:**
- `systemctl restart`: back in 0.5 s.
- SIGKILL of the daemon: systemd restarted it in 3.4–3.6 s.
- Sandbox removed while holding GPUs: its leases and jobs were cleared in 3.3–3.5 s.
- A stolen token used from another sandbox or from the host was rejected.
- Another agent's job and lease could not be stopped, read or released.

**What the monitor checked every second:**
- no GPU in two leases;
- each job container has only its lease's GPUs;
- no job outlives its lease by more than `stop_timeout` (worst observed: 29.8 s, against a 30 s limit);
- no GPU handed over while an old job is still alive;
- every process on a pool GPU belongs to the lease holding it.

## Bugs found and fixed

1. **A daemon restart during `gpurun request -w` orphaned a queued lease.**
   - Cause: the wait happened inside the POST that creates the lease, so the client never learned the
     lease id. The orphaned lease then blocked the agent under `max_pending_requests`.
   - Effect: 2,360 denials in light-1.
   - Fix: create the lease with `wait_s=0`, then wait with retriable GETs. Same change for `batch`.
2. **Following a job's output crashed on `http.client.IncompleteRead`** when the daemon restarted
   mid-stream. It now reconnects.
3. **`gpurun` retries:**
   - A refused connection never reached the server, so it is retried for every call.
   - Calls that are safe to repeat (GET, release, stop) ride out a restart of up to about 30 s.
4. **Two coordinators on one host removed each other's job containers.**
   - Cause: both used the name `gpucoord-j<N>`, and `reconcile()` adopts or removes every job container
     it finds.
   - Fix: added `server.instance`; containers are named `<instance>-j<N>` and labelled
     `gpucoord.instance`.
5. **The user journal is not readable on this host**, so the unit now writes to
   `~/.gpucoord/daemon.log`.
