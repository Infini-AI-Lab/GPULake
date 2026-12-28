"""Minimal MCP server (streamable HTTP transport, stateless, JSON responses).

Implements initialize / ping / tools/list / tools/call, which is all a tool-only
server needs. Each POST carries the agent's bearer token, so every call is
authenticated on its own; no MCP session state is kept.
"""
from __future__ import annotations

import json

from .coordinator import ApiError, Coordinator, Principal

PROTOCOL_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

INSTRUCTIONS = """\
GPU coordinator for a shared GPU server. Your sandbox has no GPUs; GPU work runs in a
job container next to your sandbox (same image, same mounted workspace, same localhost).
Other agents share the GPUs: hold one only while something runs on it.

Default workflow (iterating on GPU code):
 1. gpu_info() once: the GPU model and what to compile for (nvcc -arch=sm_XX, TORCH_CUDA_ARCH_LIST).
    Compile in your sandbox for that target; never -arch=native here (there is no GPU to detect).
 2. Copy the built candidate to its own directory (runs/vN/) and gpu_submit(gpus, hours, command):
    it returns a job_id at once, starts when a GPU is free and gives it back when it exits.
    hours is an honest hard limit (0.05 = 3 min). Put correctness + benchmark in one job.
 3. Keep working on the CPU meanwhile; gpu_logs(job_id, wait_s=...) for the result.

Interactive work (a server you query, a debugger, long training): gpu_request(gpus, hours, purpose)
-> a lease (granted / queued / denied, with a reason); if queued gpu_wait(lease_id); run with
`gpurun <lease_id> -- <cmd>` or gpu_run(lease_id, command) (`gpurun --detach` for servers, reachable
on localhost for a local GPU; add expose=[PORT] / `--expose PORT` for a URL that works from anywhere, any
backend); gpu_release(lease_id) as soon as you are done. Idle leases are reclaimed; usage counts
against your GPU-hour budget, and what paid GPUs cost against your dollar cap if you have one (see gpu_status). Jobs are stopped when the lease expires; to checkpoint
first, handle a signal and run with `gpurun --notify-signal USR1 <lease_id> -- <cmd>`.

Any response may carry `notices` (a queued request was granted, a submitted job finished, a lease
expired). A grant made while you were queued becomes yours when you are told about it; if you make no
call within a few minutes, the GPUs go to the next request. To hear about a grant right away, keep
calling gpu_wait, or run `gpurun wait <lease_id> -t 3600` in the background.

Without a sandbox (a host token, e.g. an app on this machine) or with workspace=false, a job runs on a
remote machine in the lease's image and nothing of yours is copied: give it `files` (an upload id from
`gpurun upload PATH...` or POST /v1/files with a tar) and `outputs` (paths relative to its working
directory); when it exits, download them with `gpurun outputs <job_id>` (GET /v1/jobs/<job_id>/outputs).
"""

_LEASE = {"type": "string", "description": "Lease id, e.g. L12"}
_PORTS = {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 65535}, "maxItems": 8}
_JOB = {"type": "string", "description": "Job id, e.g. J7"}
_WS = {
    "workspace": {"type": "boolean", "description": "false: run on a remote machine in its image without copying your "
                                                    "sandbox's working directory (always so for a host token). Then "
                                                    "use files / outputs."},
    "files": {"type": "string", "description": "Optional, jobs without a workspace: id of uploaded input files (a tar "
                                               "from `gpurun upload PATH...` / POST /v1/files), unpacked in the job's "
                                               "working directory"},
    "outputs": {"type": "array", "items": {"type": "string"}, "maxItems": 32,
                "description": "Optional, jobs without a workspace: paths relative to the job's working directory to "
                               "bring back when it exits (`gpurun outputs <job_id>` downloads them)"}}
_IMAGE = {"type": "string", "description": "Optional: a named image (gpu_info lists each backend's `images`) the "
                                           "machine, or a local job, runs in instead of the default image; only "
                                           "backends offering it are used"}

TOOLS = [
    {"name": "gpu_request",
     "description": "Request GPUs from the shared GPU server for a fixed time. Returns a lease with state "
                    "granted (GPUs are yours until expires_at), queued (see queue_position/eta; call gpu_wait), "
                    "or denied (see reason and retry_at). Usage is charged in GPU-hours against your budget.",
     "inputSchema": {"type": "object", "properties": {
         "gpus": {"type": "integer", "minimum": 1, "description": "Number of GPUs"},
         "hours": {"type": ["number", "string"], "description": "How long you need them: hours (0.5) or a duration ('30m')"},
         "purpose": {"type": "string", "description": "One line: what the GPUs are for"},
         "backend": {"type": "string", "description": "Optional: where to run, e.g. local, runpod, vast "
                                                        "(comma-separated for several). Omit to let the scheduler "
                                                        "pick; gpu_info lists the backends and GPUs you may use."},
         "gpu_type": {"type": "string", "description": "Optional: GPU model or compute capability, e.g. H200, "
                                                         "4090, 8.9; several, comma-separated, in order of "
                                                         "preference. gpu_offers shows what each costs now. "
                                                         "Omit to let the scheduler pick."},
         "wait_s": {"type": "integer", "minimum": 0, "maximum": 120, "default": 0,
                    "description": "Wait up to this many seconds for a grant if the request is queued"},
         "image": _IMAGE,
         "ports": dict(_PORTS, description="Optional: TCP ports jobs on this lease will expose (gpu_run expose). "
                                           "Required up front on backends that open ports only when the machine "
                                           "is created (modal, daytona); if given, jobs may expose only these.")},
         "required": ["gpus", "hours", "purpose"]}},
    {"name": "gpu_wait",
     "description": "Wait for a queued lease to be granted (returns early when its state changes).",
     "inputSchema": {"type": "object", "properties": {
         "lease_id": _LEASE, "wait_s": {"type": "integer", "minimum": 0, "maximum": 300, "default": 120}},
         "required": ["lease_id"]}},
    {"name": "gpu_extend",
     "description": "Extend a granted lease by more hours. Denied if others are waiting or limits are hit.",
     "inputSchema": {"type": "object", "properties": {
         "lease_id": _LEASE, "hours": {"type": "number", "exclusiveMinimum": 0}},
         "required": ["lease_id", "hours"]}},
    {"name": "gpu_release",
     "description": "Release a lease (granted or queued). Running jobs on it are stopped. Only the time "
                    "actually held is charged.",
     "inputSchema": {"type": "object", "properties": {"lease_id": _LEASE}, "required": ["lease_id"]}},
    {"name": "gpu_status",
     "description": "Your leases, jobs, remaining GPU-hour budgets, limits, and free GPUs on the server.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "gpu_info",
     "description": "The pool's GPU models: name, compute capability, memory, and the nvcc -arch / "
                    "TORCH_CUDA_ARCH_LIST to compile for them in your GPU-less sandbox. Needs no GPU; use it "
                    "instead of an nvidia-smi job.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "gpu_offers",
     "description": "Every GPU type you may ask for (gpu_type of gpu_request / gpu_submit) with its price per hour "
                    "and whether one can be had right now. Prices and stock of rented GPUs change by the hour: look "
                    "before a long or large request.",
     "inputSchema": {"type": "object", "properties": {
         "image": _IMAGE, "gpus": {"type": "integer", "minimum": 1, "default": 1,
                                   "description": "GPUs in one machine"}}}},
    {"name": "gpu_run",
     "description": "Run a shell command on the leased GPUs (in a job container with your sandbox's image, "
                    "mounted workspace and localhost). Waits up to wait_s; if the command finishes, returns its "
                    "exit_code and output tail, otherwise it keeps running in the background: use gpu_logs / "
                    "gpu_stop with the returned job_id.",
     "inputSchema": {"type": "object", "properties": {
         "lease_id": _LEASE,
         "command": {"type": "string", "description": "Shell command, run with sh -c"},
         "cwd": {"type": "string", "description": "Working directory (default: the sandbox's workdir)"},
         "wait_s": {"type": "integer", "minimum": 0, "maximum": 300, "default": 60},
         "tail": {"type": "integer", "minimum": 0, "maximum": 2000, "default": 100},
         "notify_signal": {"type": "string", "enum": ["USR1", "USR2", "INT", "TERM", "HUP"],
                           "description": "Optional: send this signal to the command notify_before_s seconds "
                                          "before the lease expires (e.g. to checkpoint). The command must "
                                          "handle it: unhandled, it terminates the process."},
         "notify_before_s": {"type": "integer", "minimum": 1, "maximum": 3600, "default": 300},
         "snapshot": {"type": "boolean",
                      "description": "Start the job from a snapshot of your sandbox's current filesystem, so it "
                                     "sees changes outside the shared workspace (patched installed libraries, "
                                     "pip installs). Costs a few seconds or more per job; files the job writes "
                                     "outside the workspace are not copied back. Default: the sandbox's setting."},
         "expose": dict(_PORTS, description="TCP ports of a server the command starts (e.g. [8000]): each gets a URL "
                                            "reachable from other machines and containers, in the job's `endpoints` "
                                            "while it runs. The server must listen on 0.0.0.0. Use wait_s=0 for a "
                                            "server, then poll its URL; gpu_logs shows the endpoints too."),
         **_WS},
         "required": ["lease_id", "command"]}},
    {"name": "gpu_submit",
     "description": "Queue a GPU job and return at once (no lease to manage): it starts by itself when `gpus` GPUs "
                    "are free and releases them when it exits. Keep doing CPU work meanwhile (edit, compile, "
                    "analyze), then collect the result with gpu_logs(job_id, wait_s=...). Ask for the time the "
                    "job really needs (`hours`, e.g. 0.05 = 3 min): short requests start sooner, and the job is "
                    "stopped if it runs past it. Put several measurements in one job rather than many tiny ones.",
     "inputSchema": {"type": "object", "properties": {
         "gpus": {"type": "integer", "minimum": 1},
         "hours": {"type": ["number", "string"], "description": "Time limit for the job: hours (0.05) or a duration ('3m', '90s')"},
         "command": {"type": "string", "description": "Shell command, run with sh -c"},
         "purpose": {"type": "string"},
         "backend": {"type": "string", "description": "Optional: where to run, e.g. local, runpod, vast "
                                                        "(comma-separated for several). Omit to let the scheduler "
                                                        "pick; gpu_info lists the backends and GPUs you may use."},
         "gpu_type": {"type": "string", "description": "Optional: GPU model or compute capability, e.g. H200, "
                                                         "4090, 8.9; several, comma-separated, in order of "
                                                         "preference. gpu_offers shows what each costs now. "
                                                         "Omit to let the scheduler pick."},
         "image": _IMAGE,
         "cwd": {"type": "string", "description": "Working directory (default: the sandbox's workdir)"},
         "snapshot": {"type": "boolean",
                      "description": "Capture your sandbox's filesystem now, so the job runs exactly what you have "
                                     "at submit time even if you keep editing. Default: the sandbox's setting."},
         "expose": dict(_PORTS, description="TCP ports of a server the job starts: each gets a URL (the job's "
                                            "`endpoints`, see gpu_logs) while it runs. The server must listen on "
                                            "0.0.0.0."),
         **_WS},
         "required": ["gpus", "hours", "command"]}},
    {"name": "gpu_logs",
     "description": "Output of a job (last `tail` lines). With wait_s > 0, first waits for the job to finish "
                    "(a submitted job: also while it is queued).",
     "inputSchema": {"type": "object", "properties": {
         "job_id": _JOB, "tail": {"type": "integer", "minimum": 1, "maximum": 2000, "default": 100},
         "wait_s": {"type": "integer", "minimum": 0, "maximum": 300, "default": 0}},
         "required": ["job_id"]}},
    {"name": "gpu_stop",
     "description": "Stop a running job (SIGTERM, then SIGKILL after a timeout). The lease stays granted, "
                    "except for a submitted job, whose lease ends with it. A queued submitted job is cancelled.",
     "inputSchema": {"type": "object", "properties": {"job_id": _JOB}, "required": ["job_id"]}},
]


async def call_tool(c: Coordinator, p: Principal, name: str, a: dict) -> dict:
    if name in ("gpu_request", "gpu_submit"):
        await c.look(p, a["gpus"], a.get("backend"), a.get("gpu_type"), a.get("image"))
    if name == "gpu_request":
        v = c.request(p, a["gpus"], a["hours"], a.get("purpose", ""), backend=a.get("backend"),
                      gpu_type=a.get("gpu_type"), ports=a.get("ports"), image=a.get("image"))
        if v["state"] == "queued" and a.get("wait_s"):
            v2 = await c.wait(p, v["lease_id"], min(int(a["wait_s"]), 120))
            v2.setdefault("notes", v.get("notes", []))
            v = v2
        return v
    if name == "gpu_wait":
        return await c.wait(p, a["lease_id"], min(int(a.get("wait_s", 120)), 300))
    if name == "gpu_extend":
        return c.extend(p, a["lease_id"], a["hours"])
    if name == "gpu_release":
        return c.release(p, a["lease_id"])
    if name == "gpu_status":
        return c.status(p)
    if name == "gpu_info":
        return c.gpu_info(p)
    if name == "gpu_offers":
        return await c.offers(p, image=a.get("image"), gpus=int(a.get("gpus", 1)))
    if name == "gpu_run":
        v = await c.submit_job(p, a["lease_id"], ["sh", "-c", a["command"]], cwd=a.get("cwd"), detach=True,
                               notify_signal=a.get("notify_signal"), notify_before=a.get("notify_before_s"),
                               snapshot=a.get("snapshot"), expose=a.get("expose"), workspace=a.get("workspace"),
                               files=a.get("files"), outputs=a.get("outputs"))
        if v["state"] == "running":
            v = dict(await c.wait_job(p, v["job_id"], min(int(a.get("wait_s", 60)), 300)),
                     warnings=v.get("warnings", []))
        v["output_tail"] = c.log_tail(int(v["job_id"][1:]), int(a.get("tail", 100)))
        if v["state"] == "running":
            v["hint"] = f"Still running. Check with gpu_logs(job_id='{v['job_id']}'), stop with gpu_stop."
        return v
    if name == "gpu_submit":
        return await c.submit(p, a["gpus"], a["hours"], ["sh", "-c", a["command"]], purpose=a.get("purpose", ""),
                              cwd=a.get("cwd"), snapshot=a.get("snapshot"), backend=a.get("backend"),
                              gpu_type=a.get("gpu_type"), expose=a.get("expose"), image=a.get("image"),
                              workspace=a.get("workspace"), files=a.get("files"), outputs=a.get("outputs"))
    if name == "gpu_logs":
        v = await c.wait_job(p, a["job_id"], min(int(a.get("wait_s", 0)), 300))
        v["output_tail"] = c.log_tail(int(v["job_id"][1:]), int(a.get("tail", 100)))
        return v
    if name == "gpu_stop":
        return await c.stop_job(p, a["job_id"])
    raise ApiError(404, f"unknown tool {name!r}")


def _err(id_, code, msg):
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": msg}}


async def handle_rpc(c: Coordinator, p: Principal, msg: dict) -> dict | None:
    """Handle one JSON-RPC message; returns None for notifications."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _err(None, -32600, "invalid request")
    method, id_ = msg.get("method"), msg.get("id")
    if "id" not in msg or method is None:  # notification (or a response from the client)
        return None
    params = msg.get("params") or {}
    if method == "initialize":
        want = params.get("protocolVersion")
        return {"jsonrpc": "2.0", "id": id_, "result": {
            "protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "gpulake", "version": "0.1.0"},
            "instructions": INSTRUCTIONS}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": id_, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": id_, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            out, is_err = c.annotate(p, await call_tool(c, p, name, args)), False
        except ApiError as e:
            out, is_err = {"error": e.msg}, True
        except (KeyError, TypeError, ValueError) as e:
            out, is_err = {"error": f"bad arguments: {e!r}"}, True
        return {"jsonrpc": "2.0", "id": id_, "result": {
            "content": [{"type": "text", "text": json.dumps(out, indent=1)}], "isError": is_err}}
    return _err(id_, -32601, f"method not found: {method}")
