"""Live GPU monitor: a web page that shows, every few seconds, who holds each GPU, what it runs, the queue,
every agent's state and GPU budget, and a live timeline.

    python -m gpulake.monitor RUN_DIR             # a harbor_demo output dir (coord.db, coord.yaml, jobs/)
    python -m gpulake.monitor coord.db --harbor-jobs jobs --config coord.yaml
    gpuctl monitor                                  # the configured coordinator

It reads the coordinator's SQLite database read-only (the daemon keeps running and writing), so it can be
started and stopped at any time, also before the run creates the database. It listens on 127.0.0.1 by
default: from another machine, forward the port (ssh -L 8790:localhost:8790 HOST). `--host 0.0.0.0` shows the
page (agents' names and job command lines) to anyone who can reach the port.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import timeline

RECENT_S = 600   # the per-GPU sparkline covers the last 10 minutes at full resolution


class Source:
    def __init__(self, db, harbor_jobs=None, config=None):
        self.db, self.harbor_jobs, self.config = db, harbor_jobs, config
        self._gpu_info, self._lock, self._cache = None, threading.Lock(), (0.0, None)

    def gpu_info(self):
        """uuid -> {name, mem_total} from nvidia-smi (once; empty without it)."""
        if self._gpu_info is None:
            info = {}
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout
                for line in out.splitlines():
                    u, name, mem = [x.strip() for x in line.split(",")]
                    info[u] = {"name": name, "mem_total": int(mem)}
            except Exception:
                pass
            self._gpu_info = info
        return self._gpu_info

    def _config(self):
        with open(self.config) as f:
            text = f.read()
        try:
            return json.loads(text)   # harbor_demo writes JSON (valid YAML too)
        except ValueError:
            import yaml
            return yaml.safe_load(text)

    def budget(self):
        """The coding agents' GPU-hour budget from the coordinator config (first default budget), if known."""
        try:
            b = (self._config().get("policy", {}).get("defaults", {}).get("budgets") or [{}])[0]
            return {"gpu_hours": b.get("gpu_hours"), "window": b.get("window")}
        except Exception:
            return None

    def agent_budgets(self, agents):
        """Each agent's own GPU-hour budget (its first one), as the coordinator's policy gives it: per-agent
        patterns included (harbor_demo's per-task budgets). agents: (user, agent) pairs; {} without a config."""
        try:
            from .config import deep_merge, load_config
            from .policy import Policy
            pol = Policy(deep_merge(load_config(None), self._config())["policy"])
        except Exception:
            return {}
        out = {}
        for user, agent in agents:
            b = pol.agent_limits(user, agent).budgets
            if b:
                out[(user, agent)] = b[0].gpu_hours
        return out

    def trials(self):
        """trial dir name -> what Harbor recorded: agent phase finished, reward, exception."""
        out = {}
        if not self.harbor_jobs or not os.path.isdir(self.harbor_jobs):
            return out
        for job in os.listdir(self.harbor_jobs):
            jd = os.path.join(self.harbor_jobs, job)
            if not os.path.isdir(jd):
                continue
            for trial in os.listdir(jd):
                if not os.path.isdir(os.path.join(jd, trial)):
                    continue
                r = {}
                try:
                    with open(os.path.join(jd, trial, "result.json")) as f:
                        r = json.load(f)
                except Exception:
                    pass
                rew = (r.get("verifier_result") or {}).get("rewards") or {}
                ex = r.get("exception_info") or {}
                out[trial] = {"job": job.split("--")[0],
                              "agent_done": bool((r.get("agent_execution") or {}).get("finished_at")),
                              "done": bool(r.get("finished_at")), "reward": rew.get("reward"),
                              "exception": ex.get("exception_type")}
        return out

    def state(self):
        with self._lock:   # one reader at a time; several open pages share the result for a second
            t, cached = self._cache
            if cached is not None and time.time() - t < 1.0:
                return cached
            s = self._state()
            self._cache = (time.time(), s)
            return s

    def _state(self):
        if not os.path.exists(self.db):
            return {"waiting_for": self.db, "now": time.time()}
        d = timeline.load(self.db, self.harbor_jobs, max_points=1200)
        now = time.time()
        d["now"] = now
        # the last 10 minutes of samples per GPU, at full resolution, and the latest one
        db = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        info = self.gpu_info()
        for g in d["gpus"]:
            rows = db.execute("SELECT t, util, mem_mib FROM gpu_samples WHERE uuid=? AND t>=? ORDER BY t",
                              (g["uuid"], now - RECENT_S)).fetchall()
            g["recent"] = [[round(t - now, 1), u, m] for t, u, m in rows]
            g["latest"] = {"age": round(now - rows[-1][0], 1), "util": rows[-1][1], "mem": rows[-1][2]} if rows else None
            g.update(info.get(g["uuid"], {}))
        # the lease name of each agent key (a coding agent's leases are "<trial>__env"; its grader's are not its own)
        names = {}
        for user, agent in db.execute("SELECT DISTINCT user, agent FROM leases").fetchall():
            if not agent.endswith(".verify"):
                names[agent[: -len("__env")] if agent.endswith("__env") else agent] = (user, agent)
        db.close()
        d["budget"] = self.budget()
        d["trials"] = self.trials()
        self._stable_agents(d)
        # an agent that has not asked for a GPU yet: its key matches the same per-task patterns ("*/<task>__*")
        who = {a["key"]: names.get(a["key"], (a.get("user") or "", a["key"])) for a in d["agents"]}
        budgets = self.agent_budgets(set(who.values()))
        for a in d["agents"]:
            if who[a["key"]] in budgets:
                a["budget_h"] = budgets[who[a["key"]]]
        return d

    @staticmethod
    def _stable_agents(d):
        """List every Harbor trial from the start (not only those that asked for a GPU yet), and give each agent
        a color that never changes during the run: slots follow (harness, trial name), both fixed at launch."""
        agents = {a["key"]: a for a in d["agents"]}
        for trial, t in d["trials"].items():
            if trial not in agents:
                name, _, suffix = trial.partition("__")
                agents[trial] = {"key": trial, "user": "", "label": name + (f" ({suffix})" if suffix else ""), "job": t["job"]}
        order = sorted(agents.values(), key=lambda a: (a["job"] or "", a["label"], a["key"]))
        groups = sorted({a["job"] for a in order if a["job"]})
        by = "agent" if len(order) <= timeline.SLOTS else ("job" if 1 < len(groups) <= timeline.SLOTS else "repeat")
        for i, a in enumerate(order):
            a["slot"] = groups.index(a["job"]) if by == "job" else i % timeline.SLOTS
        d["agents"], d["color_by"], d["color_groups"] = order, by, groups


class Handler(BaseHTTPRequestHandler):
    source: Source = None
    page: bytes = b""

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            try:   # the current state inline: the page draws at once, before its first poll
                init = json.dumps(self.source.state(), separators=(",", ":")).replace("</", "<\\/")
            except Exception:
                init = "null"
            self._send(200, "text/html; charset=utf-8", self.page.replace(b"__INIT__", init.encode()))
        elif self.path.startswith("/api/state"):
            try:
                body = json.dumps(self.source.state(), separators=(",", ":")).encode()
                self._send(200, "application/json", body)
            except Exception as e:
                self._send(500, "application/json", json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())
        else:
            self._send(404, "text/plain", b"not found")

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def serve(source: Source, host="127.0.0.1", port=8790, title="GPU monitor"):
    Handler.source = source
    Handler.page = _PAGE.replace("__TITLE__", html.escape(title)).encode()
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    print(f"GPU monitor: http://{'localhost' if host in ('127.0.0.1', 'localhost') else host}:{port}/  "
          f"(database {source.db})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="a harbor_demo output dir (with coord.db), or a coordinator database")
    ap.add_argument("--harbor-jobs", help="Harbor jobs dir (default: SRC/jobs for a run dir)")
    ap.add_argument("--config", help="coordinator config, for the agents' GPU budget (default: SRC/coord.yaml)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("-p", "--port", type=int, default=8790)
    ap.add_argument("--title", default="GPU monitor")
    a = ap.parse_args(argv)
    if os.path.isdir(a.src):
        db = os.path.join(a.src, "coord.db")
        jobs = a.harbor_jobs or os.path.join(a.src, "jobs")
        cfg = a.config or os.path.join(a.src, "coord.yaml")
    else:
        db, jobs, cfg = a.src, a.harbor_jobs, a.config
    serve(Source(os.path.abspath(db), jobs, cfg), a.host, a.port, a.title)


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f4f3ef; --surface: #fcfcfb; --surface2: #f0efea; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.09); --wait: #b9b8b0; --util: #4f4e4a; --track: #e7e6e0;
  --good: #128a5c; --warn: #b77700; --bad: #c73a3a;
  --s0: #2a78d6; --s1: #eb6834; --s2: #1baf7a; --s3: #eda100; --s4: #e87ba4; --s5: #008300; --s6: #6250d6; --s7: #e34948;
  --shadow: 0 1px 2px rgba(0,0,0,.04), 0 6px 24px rgba(0,0,0,.05);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --surface2: #222220; --ink: #f0efec; --ink2: #c3c2b7; --muted: #8f8e88;
    --grid: #2c2c2a; --axis: #3d3d3a; --ring: rgba(255,255,255,0.09); --wait: #5a5953; --util: #c9c8c0; --track: #2c2c2a;
    --good: #2fbf85; --warn: #e0a128; --bad: #ec6b6b;
    --s0: #3987e5; --s1: #d95926; --s2: #199e70; --s3: #c98500; --s4: #d55181; --s5: #008300; --s6: #9085e9; --s7: #e66767;
    --shadow: 0 1px 2px rgba(0,0,0,.3), 0 6px 24px rgba(0,0,0,.25);
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --surface2: #222220; --ink: #f0efec; --ink2: #c3c2b7; --muted: #8f8e88;
  --grid: #2c2c2a; --axis: #3d3d3a; --ring: rgba(255,255,255,0.09); --wait: #5a5953; --util: #c9c8c0; --track: #2c2c2a;
  --good: #2fbf85; --warn: #e0a128; --bad: #ec6b6b;
  --s0: #3987e5; --s1: #d95926; --s2: #199e70; --s3: #c98500; --s4: #d55181; --s5: #008300; --s6: #9085e9; --s7: #e66767;
  --shadow: 0 1px 2px rgba(0,0,0,.3), 0 6px 24px rgba(0,0,0,.25);
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
       font-variant-numeric: tabular-nums; }
main { max-width: 1440px; margin: 0 auto; padding: 20px 16px 48px; }
header { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 14px; }
h1 { font-size: 22px; font-weight: 650; margin: 0; letter-spacing: -0.01em; }
h2 { font-size: 13px; font-weight: 600; margin: 0 0 10px; color: var(--ink2); text-transform: uppercase; letter-spacing: .06em; }
.live { display: inline-flex; align-items: center; gap: 8px; font-size: 13px; color: var(--ink2);
        background: var(--surface); border: 1px solid var(--ring); border-radius: 999px; padding: 4px 12px 4px 10px; }
.dot { width: 9px; height: 9px; border-radius: 50%; background: var(--good); position: relative; }
.dot::after { content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 2px solid var(--good); opacity: 0;
              animation: pulse 2s ease-out infinite; }
.live.stale .dot, .live.stale .dot::after { background: var(--warn); border-color: var(--warn); }
.live.down .dot, .live.down .dot::after { background: var(--bad); border-color: var(--bad); animation: none; }
@keyframes pulse { 0% { transform: scale(.6); opacity: .8; } 100% { transform: scale(1.6); opacity: 0; } }
@media (prefers-reduced-motion: reduce) { .dot::after { animation: none; } }
.spacer { flex: 1; }
.meta { color: var(--ink2); font-size: 13px; }
button, .seg button { font: inherit; font-size: 12px; color: var(--ink); background: var(--surface); border: 1px solid var(--axis);
         border-radius: 6px; padding: 4px 10px; cursor: pointer; }
.seg { display: inline-flex; border: 1px solid var(--axis); border-radius: 7px; overflow: hidden; }
.seg button { border: 0; border-radius: 0; background: transparent; color: var(--ink2); }
.seg button + button { border-left: 1px solid var(--axis); }
.seg button.on { background: var(--ink); color: var(--page); }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; padding: 16px; box-shadow: var(--shadow); }
section { margin-top: 16px; }

/* GPU hero cards */
.gpus { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 620px), 1fr)); gap: 16px; }
.gpu { display: grid; grid-template-columns: 148px 1fr; gap: 20px; align-items: center; position: relative; overflow: hidden; }
.gpu::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--accent, var(--track)); }
.gauge { position: relative; width: 148px; height: 148px; }
.gauge svg { display: block; }
.gauge .val { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.gauge .num { font-size: 34px; font-weight: 650; letter-spacing: -0.02em; line-height: 1; }
.gauge .lbl { font-size: 11px; color: var(--ink2); margin-top: 4px; }
.gpu .top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.gpu .gname { font-size: 13px; color: var(--ink2); }
.holder { font-size: 20px; font-weight: 650; display: flex; align-items: center; gap: 10px; margin: 2px 0 2px; }
.holder .sw { width: 14px; height: 14px; border-radius: 4px; }
.holder.idle { color: var(--muted); font-weight: 500; }
.sub { color: var(--ink2); font-size: 13px; }
.cmd { font: 12px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--surface2); border-radius: 6px;
       padding: 6px 8px; margin: 8px 0 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--ink); }
.facts { display: flex; gap: 18px; flex-wrap: wrap; font-size: 12px; color: var(--ink2); margin-top: 6px; }
.facts b { color: var(--ink); font-weight: 600; font-size: 13px; }
.meter { height: 6px; border-radius: 3px; background: var(--track); overflow: hidden; margin-top: 4px; width: 120px; }
.meter i { display: block; height: 100%; border-radius: 3px; background: var(--util); }
.spark { width: 100%; height: 62px; display: block; margin-top: 10px; }

/* tiles */
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 10px 14px; }
.tile .l { color: var(--ink2); font-size: 12px; }
.tile .v { font-size: 22px; font-weight: 650; letter-spacing: -0.01em; }
.tile .h { color: var(--muted); font-size: 11px; }

/* queue + agents */
.cols { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2.2fr); gap: 16px; align-items: start; }
@media (max-width: 980px) { .cols { grid-template-columns: 1fr; } .gpu { grid-template-columns: 1fr; } .gauge { margin: 0 auto; } }
.q { list-style: none; margin: 0; padding: 0; }
.q li { display: grid; grid-template-columns: 22px 1fr auto; gap: 8px; align-items: center; padding: 8px 0; border-bottom: 1px solid var(--grid); }
.q li:last-child { border-bottom: 0; }
.q .pos { color: var(--muted); font-size: 12px; text-align: right; }
.q .who { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.q .w { font-weight: 600; }
.empty { color: var(--muted); font-size: 13px; padding: 6px 0; }
.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
th { color: var(--ink2); font-weight: 600; font-size: 12px; }
td.num, th.num { text-align: right; }
.sw { width: 10px; height: 10px; border-radius: 3px; display: inline-block; vertical-align: -1px; flex: none; }
.pill { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; padding: 2px 9px; border-radius: 999px;
        background: var(--surface2); color: var(--ink2); }
.pill i { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
.pill.run { color: var(--ink); } .pill.run i { background: var(--good); }
.pill.hold i { background: var(--good); opacity: .5; }
.pill.wait { color: var(--ink); } .pill.wait i { background: var(--warn); }
.pill.grade i { background: var(--s6); }
.pill.done i { background: var(--ink2); }
.pill.err { color: var(--bad); } .pill.err i { background: var(--bad); }
.bud { display: inline-flex; align-items: center; gap: 8px; }
.bud .meter { width: 90px; margin: 0; }
.bud .meter i.hi { background: var(--warn); } .bud .meter i.full { background: var(--bad); }

/* timeline */
.tl-head { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
.tl-head h2 { margin: 0; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; color: var(--ink2); font-size: 12px; margin-bottom: 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
svg text { font: 11px system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--ink2); }
svg .lane-label { fill: var(--ink); font-size: 12px; }
svg .tick { fill: var(--muted); }
.feed { list-style: none; margin: 0; padding: 0; font-size: 13px; }
.feed li { display: grid; grid-template-columns: 64px 1fr; gap: 10px; padding: 5px 0; border-bottom: 1px solid var(--grid); }
.feed li:last-child { border-bottom: 0; }
.feed .t { color: var(--muted); text-align: right; font-size: 12px; }
.feed .who b { font-weight: 600; }
#tip { position: fixed; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--ring);
       box-shadow: 0 6px 24px rgba(0,0,0,.18); border-radius: 8px; padding: 8px 10px; font-size: 12px; max-width: 400px;
       display: none; z-index: 10; }
#tip .k { color: var(--ink2); }
.foot { color: var(--muted); font-size: 12px; margin-top: 20px; }
.banner { padding: 40px; text-align: center; color: var(--ink2); }
</style>
</head>
<body>
<main>
<header>
  <h1>__TITLE__</h1>
  <span class="live" id="live"><i class="dot"></i><span id="livetxt">connecting…</span></span>
  <span class="meta" id="meta"></span>
  <span class="spacer"></span>
  <button id="theme" title="Switch light / dark">◐ Theme</button>
</header>
<div id="app"><div class="card banner">Waiting for the coordinator's data…</div></div>
<p class="foot" id="foot"></p>
</main>
<div id="tip"></div>
<script>
const NS = "http://www.w3.org/2000/svg";
const SLOTS = 8;
let D = __INIT__, lastOk = D ? Date.now() : 0, failing = false, win = 900;   // timeline window: seconds back from now (0 = whole run)
try { win = +(localStorage.getItem("gm-win") ?? 900); } catch (e) {}
try { const t = new URLSearchParams(location.search).get("theme") || localStorage.getItem("gm-theme");
      if (t === "dark" || t === "light") document.documentElement.dataset.theme = t; } catch (e) {}
document.getElementById("theme").onclick = () => {
  const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const nx = cur === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = nx;
  try { localStorage.setItem("gm-theme", nx); } catch (e) {}
  if (D) render();
};

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmtDur = s => { if (s == null || !isFinite(s)) return "–"; s = Math.max(0, s);
  if (s < 60) return Math.round(s) + "s"; if (s < 3600) return Math.floor(s / 60) + "m " + String(Math.round(s % 60)).padStart(2, "0") + "s";
  return Math.floor(s / 3600) + "h " + String(Math.floor(s % 3600 / 60)).padStart(2, "0") + "m"; };
const fmtMin = s => s == null ? "–" : (s / 60).toFixed(s < 600 ? 1 : 0) + " min";
const ago = s => s < 5 ? "just now" : fmtDur(s) + " ago";
function el(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
const tip = document.getElementById("tip");
function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - w - 8) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - h - 8) + "px"; }
function hideTip() { tip.style.display = "none"; }

// ------------------------------------------------------------------ model helpers (D times are seconds from D.t0)
let byAgent, leaseById, nowRel;
const color = a => a ? `var(--s${a.slot})` : "var(--muted)";
const name = a => a ? (a.job ? a.job.replace(/^demo-/, "") + " · " : "") + a.label : "?";
// task name, plus the trial id when several trials of a harness share the task
const short = a => { if (!a) return "?"; const base = a.label.replace(/ \(.*\)$/, "");
  return D.agents.filter(b => b.job === a.job && b.label.replace(/ \(.*\)$/, "") === base).length > 1 ? a.label : base; };
const harness = a => a && a.job ? a.job.replace(/^demo-/, "") : "";
const who = a => `<i class="sw" style="background:${color(a)}"></i> <b>${esc(short(a))}</b>${harness(a) ? ` <span class="sub">${esc(harness(a))}</span>` : ""}`;
const end = v => v == null ? nowRel : v;
const runningJob = l => D.jobs.find(j => j.lease === l.id && j.start != null && j.end == null && ["starting", "running"].includes(j.state));

function agentStatus(a) {
  const ls = D.leases.filter(l => l.agent === a.key);
  const tr = (D.trials || {})[a.key];
  const g = ls.find(l => l.state === "granted" && !l.verify), q = ls.find(l => l.state === "queued" && !l.verify);
  const gv = ls.find(l => l.state === "granted" && l.verify), qv = ls.find(l => l.state === "queued" && l.verify);
  if (g) return runningJob(g) ? {k: "run", t: "Running a job", since: runningJob(g).start}
                              : {k: "hold", t: "Holding the GPU", since: g.granted};
  if (q) return {k: "wait", t: "Waiting for the GPU", since: q.requested};
  if (gv) return {k: "grade", t: "Being graded", since: gv.granted};
  if (qv) return {k: "wait", t: "Waiting to be graded", since: qv.requested};
  if (tr && tr.done) return tr.reward != null ? {k: "done", t: "Done"} : {k: "err", t: tr.exception ? "Failed: " + tr.exception : "Done, no reward"};
  if (tr && tr.agent_done) return {k: "done", t: "Agent finished"};
  return {k: "cpu", t: "Working on CPU"};
}
const usedSec = a => D.leases.filter(l => l.agent === a.key && !l.verify && l.granted != null)
  .reduce((s, l) => s + (end(l.ended) - l.granted) * Math.max(1, l.gpus.length), 0);

// ------------------------------------------------------------------ rendering
function render() {
  const app = document.getElementById("app");
  if (D.waiting_for) { app.innerHTML = `<div class="card banner">Waiting for the run to start: no database yet at<br><code>${esc(D.waiting_for)}</code></div>`; return; }
  byAgent = Object.fromEntries(D.agents.map(a => [a.key, a]));
  leaseById = Object.fromEntries(D.leases.map(l => [l.id, l]));
  nowRel = D.now - D.t0;
  if (!app.dataset.built) {
    app.innerHTML = `
      <section class="gpus" id="gpus"></section>
      <section class="tiles" id="tiles"></section>
      <section class="cols">
        <div class="card"><h2>Queue</h2><ul class="q" id="queue"></ul></div>
        <div class="card"><h2>Agents</h2><div class="tablewrap"><table id="agents"></table></div></div>
      </section>
      <section class="card">
        <div class="tl-head"><h2>Timeline</h2><span class="spacer"></span>
          <span class="seg" id="win"><button data-w="900">15 min</button><button data-w="3600">1 hour</button><button data-w="0">Whole run</button></span></div>
        <div class="legend" id="legend"></div>
        <div id="chart"></div>
      </section>
      <section class="cols">
        <div class="card"><h2>Recent events</h2><ul class="feed" id="feed"></ul></div>
        <div class="card"><h2>GPU time, by agent</h2><div id="bars"></div></div>
      </section>`;
    app.dataset.built = 1;
    document.querySelectorAll("#win button").forEach(b => b.onclick = () => { win = +b.dataset.w; try { localStorage.setItem("gm-win", win); } catch (e) {} render(); });
  }
  document.querySelectorAll("#win button").forEach(b => b.classList.toggle("on", +b.dataset.w === win));
  document.getElementById("meta").textContent = `${D.gpus.length} GPU · ${D.agents.length} agents · started ${new Date(D.t0 * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"})} · running ${fmtDur(nowRel)}`;
  renderGpus(); renderTiles(); renderQueue(); renderAgents(); renderLegend(); drawTimeline(); renderFeed(); renderBars();
  document.getElementById("foot").textContent = `Source: ${D.db}. Utilization is NVML's (share of time a kernel ran). Refreshes every 2 s.`;
}

function ring(pct, accent) {
  const r = 62, c = 2 * Math.PI * r, v = Math.max(0, Math.min(100, pct ?? 0));
  return `<svg width="148" height="148" viewBox="0 0 148 148" aria-hidden="true">
    <circle cx="74" cy="74" r="${r}" fill="none" stroke="var(--track)" stroke-width="12"/>
    <circle cx="74" cy="74" r="${r}" fill="none" stroke="${accent}" stroke-width="12" stroke-linecap="round"
      stroke-dasharray="${(v / 100 * c).toFixed(1)} ${c.toFixed(1)}" stroke-opacity="${v > 0 ? 1 : 0}" transform="rotate(-90 74 74)" style="transition: stroke-dasharray .6s ease"/></svg>`;
}

function spark(g) {
  const W = 600, H = 62, HU = 48, pts = (g.recent || []).filter(p => p[1] != null);
  const x = t => Math.max(0, Math.min(W, (t + 600) / 600 * W)), y = v => HU - 2 - (v ?? 0) / 100 * (HU - 4);
  // who held the GPU: a strip under the line, light = leased, solid = job running
  let strip = "";
  D.leases.filter(l => l.granted != null && l.gpus.includes(g.idx) && end(l.ended) > nowRel - 600).forEach(l => {
    const a = byAgent[l.agent], s0 = l.granted - nowRel, s1 = end(l.ended) - nowRel;
    const seg = (t0, t1, op) => { const a0 = x(t0), a1 = x(t1); if (a1 - a0 > 0.3) strip += `<rect x="${a0.toFixed(1)}" y="${HU + 4}" width="${(a1 - a0).toFixed(1)}" height="8" fill="${l.verify ? `url(#hatch-${a.slot})` : color(a)}" fill-opacity="${op}"/>`; };
    seg(s0, s1, l.verify ? 1 : .35);
    if (!l.verify) D.jobs.filter(j => j.lease === l.id && j.start != null).forEach(j => seg(j.start - nowRel, end(j.end) - nowRel, 1));
  });
  if (!pts.length) return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${strip}</svg>`;
  const accent = "var(--util)";
  const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
  const area = line + `L${x(pts[pts.length - 1][0]).toFixed(1)},${HU}L${x(pts[0][0]).toFixed(1)},${HU}Z`;
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="utilization, last 10 minutes">
    <line x1="0" x2="${W}" y1="${HU - 0.5}" y2="${HU - 0.5}" stroke="var(--axis)" stroke-width="1" vector-effect="non-scaling-stroke"/>
    <path d="${area}" fill="${accent}" fill-opacity=".12"/>${strip}
    <path d="${line}" fill="none" stroke="${accent}" stroke-width="1.5" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
}

function renderGpus() {
  document.getElementById("gpus").innerHTML = D.gpus.map(g => {
    const l = D.leases.find(l => l.state === "granted" && l.gpus.includes(g.idx));
    const a = l && byAgent[l.agent], lt = g.latest;
    const accent = a ? color(a) : (lt && (lt.util > 0 || lt.mem > 1024) ? "var(--warn)" : "var(--track)");
    const util = lt ? lt.util : null;
    const memPct = lt && g.mem_total ? 100 * lt.mem / g.mem_total : null;
    let holderHtml, detail = "";
    if (a) {
      const j = runningJob(l), left = l.hours * 3600 - (nowRel - l.granted);
      holderHtml = `<div class="holder"><i class="sw" style="background:${color(a)}"></i>${esc(short(a))}${l.verify ? " · grading" : ""}</div>
             <div class="sub">${esc(harness(a))}${l.purpose ? " · " + esc(l.purpose) : ""}</div>`;
      detail = (j ? `<div class="cmd" title="${esc(j.argv)}">$ ${esc(j.argv)}</div>` : `<div class="cmd" style="color:var(--muted)">no job running: leased, idle</div>`) +
        `<div class="facts"><span>lease <b>L${l.id}</b></span><span>held <b>${fmtDur(nowRel - l.granted)}</b></span>` +
        (j ? `<span>job <b>J${j.id}</b> running <b>${fmtDur(nowRel - j.start)}</b></span>` : "") +
        `<span>lease left <b>${fmtDur(left)}</b></span>` +
        (memPct != null ? `<span>memory <b>${(lt.mem / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(0)} GiB</b><div class="meter"><i style="width:${memPct.toFixed(1)}%"></i></div></span>` : "") + `</div>`;
    } else if (lt && (lt.util > 0 || lt.mem > 1024)) {
      holderHtml = `<div class="holder" style="color:var(--warn)">In use outside gpulake</div><div class="sub">another user's process; the coordinator waits for it to finish</div>`;
      detail = memPct != null ? `<div class="facts"><span>memory <b>${(lt.mem / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(0)} GiB</b><div class="meter"><i style="width:${memPct.toFixed(1)}%"></i></div></span></div>` : "";
    } else {
      const q = D.leases.filter(l => l.state === "queued").length;
      holderHtml = `<div class="holder idle">Idle</div><div class="sub">${q ? q + " waiting: being handed over" : "nobody holds it"}</div>`;
    }
    return `<div class="card gpu" style="--accent:${accent}">
      <div class="gauge">${ring(util, a ? color(a) : "var(--util)")}<div class="val"><div class="num">${util == null ? "–" : util + "%"}</div><div class="lbl">utilization</div></div></div>
      <div style="min-width:0"><div class="top"><span class="gname">${esc(g.label || "GPU " + g.idx)}${g.name ? " · " + esc(g.name) : ""}</span></div>
        ${holderHtml}${detail}${spark(g)}
        <div class="facts" style="justify-content:space-between;margin-top:0"><span>10 min ago</span><span>now</span></div></div></div>`;
  }).join("");
}

function union(iv) { let tot = 0, cs = null, ce = null;
  for (const [s, e] of iv.slice().sort((a, b) => a[0] - b[0])) { if (ce == null || s > ce) { if (ce != null) tot += ce - cs; cs = s; ce = e; } else ce = Math.max(ce, e); }
  return ce == null ? tot : tot + ce - cs; }

function renderTiles() {
  const held = D.leases.filter(l => l.granted != null), cap = Math.max(1, nowRel) * D.gpus.length;
  const sumHeld = D.gpus.reduce((s, g) => s + union(held.filter(l => l.gpus.includes(g.idx)).map(l => [l.granted, end(l.ended)])), 0);
  const sumJob = D.gpus.reduce((s, g) => s + union(D.jobs.filter(j => j.start != null && leaseById[j.lease].gpus.includes(g.idx)).map(j => [j.start, end(j.end)])), 0);
  const waits = held.filter(l => !l.verify).map(l => l.granted - l.requested).sort((a, b) => a - b);
  const p = q => waits.length ? waits[Math.min(waits.length - 1, Math.floor(q * waits.length))] : null;
  const st = D.agents.map(agentStatus);
  const count = ks => st.filter(s => ks.includes(s.k)).length;
  const rewards = Object.values(D.trials || {}).filter(t => t.reward != null);
  const tiles = [
    ["Agents on the GPU now", count(["run", "hold", "grade"]), `${count(["wait"])} waiting · ${count(["cpu"])} on CPU`],
    ["Finished", count(["done", "err"]) + " / " + D.agents.length, rewards.length ? `${rewards.length} graded` : "none graded yet"],
    ["GPU time leased", (100 * sumHeld / cap).toFixed(0) + "%", "of the run so far"],
    ["GPU time running jobs", (100 * Math.min(sumJob, cap) / cap).toFixed(0) + "%", "of the run so far"],
    ["Queue wait, median", fmtDur(p(0.5)), "95th percentile " + fmtDur(p(0.95))],
    ["Leases · jobs", `${D.leases.length} · ${D.jobs.length}`, `${D.jobs.filter(j => j.exit_code != null && j.exit_code !== 0).length} jobs failed`],
  ];
  document.getElementById("tiles").innerHTML = tiles.map(([l, v, h]) => `<div class="tile"><div class="l">${l}</div><div class="v">${v}</div><div class="h">${h}</div></div>`).join("");
}

function renderQueue() {
  const q = D.leases.filter(l => l.state === "queued").sort((a, b) => a.requested - b.requested);
  document.getElementById("queue").innerHTML = q.length ? q.map((l, i) => {
    const a = byAgent[l.agent];
    return `<li><span class="pos">${i + 1}</span><span class="who" title="${esc(name(a))}">${who(a)}<span class="sub">${l.verify ? " · grading" : ""} · ${(l.hours * 60).toFixed(0)} min</span></span><span class="w">${fmtDur(nowRel - l.requested)}</span></li>`;
  }).join("") : `<li class="empty" style="display:block">Nobody is waiting.</li>`;
}

// an agent's GPU budget in seconds: its own (per-task budgets) or the run's default; null when unknown
function budgetSec(a) {
  const h = a.budget_h != null ? a.budget_h : D.budget && D.budget.gpu_hours;
  return h ? h * 3600 : null;
}

function renderAgents() {
  // one harness for every agent: name it once in the header, so the table fits without scrolling sideways
  const hs = [...new Set(D.agents.map(harness))], oneH = hs.length === 1;
  const rows = D.agents.map(a => {
    const B = budgetSec(a);
    const s = agentStatus(a), u = usedSec(a), tr = (D.trials || {})[a.key];
    const pct = B ? Math.min(100, 100 * u / B) : null;
    const jobs = D.jobs.filter(j => leaseById[j.lease] && leaseById[j.lease].agent === a.key && !leaseById[j.lease].verify);
    const lastJ = jobs.filter(j => j.start != null).map(j => end(j.end)).reduce((m, v) => Math.max(m, v), -1);
    return `<tr><td><i class="sw" style="background:${color(a)}"></i> ${esc(short(a))}</td>${oneH ? "" : `<td class="sub">${esc(harness(a))}</td>`}
      <td><span class="pill ${s.k}"><i></i>${esc(s.t)}${s.since != null ? " · " + fmtDur(nowRel - s.since) : ""}</span></td>
      <td>${B ? `<span class="bud"><span class="meter"><i class="${pct >= 100 ? "full" : pct >= 80 ? "hi" : ""}" style="width:${pct.toFixed(1)}%"></i></span>${fmtMin(u)} / ${fmtMin(B)}</span>` : fmtMin(u)}</td>
      <td class="num">${jobs.length}</td><td class="num">${lastJ >= 0 ? ago(nowRel - lastJ) : "–"}</td>
      <td class="num">${tr && tr.reward != null ? `<b>${(+tr.reward).toFixed(tr.reward >= 10 ? 1 : 3)}</b>` : "–"}</td></tr>`;
  }).join("");
  document.getElementById("agents").innerHTML = `<thead><tr><th>agent${oneH && hs[0] ? ` <span class="sub" style="font-weight:400">· ${esc(hs[0])}</span>` : ""}</th>${oneH ? "" : "<th>harness</th>"}<th>now</th><th>GPU budget used</th>
    <th class="num">jobs</th><th class="num">last job</th><th class="num">reward</th></tr></thead><tbody>${rows}</tbody>`;
}

function renderLegend() {
  const lg = D.color_by === "job"
    ? D.color_groups.map((g, i) => `<span><i class="sw" style="background:var(--s${i})"></i>${esc(g.replace(/^demo-/, ""))}</span>`)
    : D.agents.map(a => `<span><i class="sw" style="background:${color(a)}"></i>${esc(short(a))}${harness(a) ? " · " + esc(harness(a)) : ""}</span>`);
  if (D.color_by === "repeat") lg.push(`<span>colors repeat past 8 agents; lanes name each agent</span>`);
  lg.push(`<span><i class="sw" style="background:var(--s0);opacity:.35"></i>leased, no job</span>`, `<span><i class="sw" style="background:var(--s0)"></i>job running</span>`,
          `<span><svg width="12" height="12"><rect width="12" height="12" rx="3" fill="url(#hatch-0)"/></svg>grading</span>`,
          `<span><i class="sw" style="background:var(--wait);height:4px"></i>waiting</span>`);
  document.getElementById("legend").innerHTML = lg.join("");
}

function drawTimeline() {
  const host = document.getElementById("chart"); host.innerHTML = "";
  const W = host.clientWidth, LBL = Math.min(240, Math.max(130, W * 0.2)), R = 10, plotW = Math.max(100, W - LBL - R);
  const v0 = win ? Math.max(0, nowRel - win) : 0, v1 = Math.max(nowRel, v0 + 1);
  const LANE = 22, UTIL = 30, AX = 22;
  const rows = [];
  D.gpus.forEach(g => { rows.push({kind: "gpu", g, h: 26}); rows.push({kind: "util", g, h: UTIL}); });
  rows.push({kind: "head", h: 22});
  D.agents.forEach(a => rows.push({kind: "agent", a, h: LANE}));
  let y = AX; rows.forEach(r => { r.y = y; y += r.h + (r.kind === "util" ? 10 : r.kind === "agent" ? 6 : 2); });
  const H = y + 2;
  const svg = el("svg", {width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "live GPU timeline"}, host);
  const defs = el("defs", {}, svg);
  for (let i = 0; i < SLOTS; i++) {
    const p = el("pattern", {id: `hatch-${i}`, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"}, defs);
    el("rect", {width: 6, height: 6, fill: `var(--s${i})`, "fill-opacity": .25}, p); el("rect", {width: 3, height: 6, fill: `var(--s${i})`}, p);
  }
  const cp = el("clipPath", {id: "clip"}, defs); el("rect", {x: LBL, y: 0, width: plotW, height: H}, cp);
  const x = t => LBL + (t - v0) / (v1 - v0) * plotW;
  const span = v1 - v0, target = span / Math.max(2, plotW / 110);
  const step = [10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200].find(s => s >= target) || 7200;
  // ticks as minutes before now
  for (let k = 0; ; k++) { const t = nowRel - k * step; if (t < v0) break;
    el("line", {x1: x(t), x2: x(t), y1: AX - 4, y2: H, stroke: "var(--grid)"}, svg);
    const tx = el("text", {x: x(t), y: AX - 8, "text-anchor": "middle", class: "tick"}, svg);
    const back = k * step;
    tx.textContent = k === 0 ? "now" : back < 60 ? `−${back}s` : back < 3600 ? `−${+(back / 60).toFixed(1)}m` : `−${+(back / 3600).toFixed(1)}h`; }
  const g = el("g", {"clip-path": "url(#clip)"}, svg);
  const bar = (a0, a1, yy, h, attrs, info) => {
    const a = Math.max(x(a0), LBL - 2), b = Math.min(x(a1), LBL + plotW + 2); if (b < LBL || a > LBL + plotW) return;
    const w = Math.max(1.5, b - a - (b - a > 4 ? 2 : 0));
    const r = el("rect", Object.assign({x: a + (b - a > 4 ? 1 : 0), y: yy, width: w, height: h, rx: Math.min(4, w / 2)}, attrs), g);
    if (info) { r.addEventListener("mousemove", e => showTip(e, info())); r.addEventListener("mouseleave", hideTip); }
  };
  const leaseTip = l => { const a = byAgent[l.agent];
    return `<b>${esc(name(a))}</b>${l.verify ? " · grading" : ""}<br><span class="k">lease</span> L${l.id}${l.purpose ? " · " + esc(l.purpose) : ""}<br>` +
      `<span class="k">waited</span> ${fmtDur(l.granted != null ? l.granted - l.requested : nowRel - l.requested)} · <span class="k">held</span> ${fmtDur(l.granted != null ? end(l.ended) - l.granted : null)}` +
      (l.ended != null ? `<br><span class="k">ended</span> ${esc(l.end_reason || l.state)}` : ""); };
  const jobTip = (j, l) => leaseTip(l) + `<br><span class="k">job</span> J${j.id}: ${esc(j.argv)}<br><span class="k">ran</span> ${fmtDur(end(j.end) - j.start)}${j.exit_code != null ? " · exit " + j.exit_code : ""}`;
  const leaseBars = (l, a, yy, h) => {
    bar(l.granted, end(l.ended), yy, h, l.verify ? {fill: `url(#hatch-${a.slot})`} : {fill: color(a), "fill-opacity": .35}, () => leaseTip(l));
    if (!l.verify) D.jobs.filter(j => j.lease === l.id && j.start != null).forEach(j => bar(j.start, end(j.end), yy, h, {fill: color(a)}, () => jobTip(j, l)));
  };
  rows.forEach(r => {
    if (r.kind === "gpu") {
      const t = el("text", {x: 4, y: r.y + r.h / 2 + 4, class: "lane-label", "font-weight": 600}, svg); t.textContent = r.g.label || `GPU ${r.g.idx}`;
      D.leases.filter(l => l.granted != null && l.gpus.includes(r.g.idx)).forEach(l => leaseBars(l, byAgent[l.agent], r.y + 2, r.h - 4));
    } else if (r.kind === "util") {
      const t = el("text", {x: 4, y: r.y + r.h / 2 + 4}, svg); t.textContent = "utilization";
      el("line", {x1: LBL, x2: LBL + plotW, y1: r.y + r.h, y2: r.y + r.h, stroke: "var(--axis)"}, svg);
      const yv = v => r.y + r.h - v / 100 * (r.h - 2);
      // full-resolution recent samples where the window allows, the run's bucketed series elsewhere
      const rec = (r.g.recent || []).map(p => [nowRel + p[0], p[1]]);
      const cut = rec.length ? rec[0][0] : Infinity;
      const pts = r.g.util.filter(p => p[0] < cut && p[0] >= v0 - 30).concat(rec.filter(p => p[0] >= v0 - 5 && p[1] != null));
      if (pts.length) {
        const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${yv(p[1]).toFixed(1)}`).join("");
        el("path", {d: line + `L${x(pts[pts.length - 1][0]).toFixed(1)},${r.y + r.h}L${x(pts[0][0]).toFixed(1)},${r.y + r.h}Z`, fill: "var(--util)", "fill-opacity": .14}, g);
        el("path", {d: line, fill: "none", stroke: "var(--util)", "stroke-width": 1.5, "stroke-linejoin": "round"}, g);
      }
    } else if (r.kind === "head") {
      const t = el("text", {x: 4, y: r.y + 15, class: "lane-label", "font-weight": 600}, svg); t.textContent = "Agents";
    } else {
      const a = r.a;
      el("rect", {x: 4, y: r.y + r.h / 2 - 5, width: 10, height: 10, rx: 3, fill: color(a)}, svg);
      const t = el("text", {x: 20, y: r.y + r.h / 2 + 4, class: "lane-label"}, svg);
      let s = short(a) + (harness(a) ? " · " + harness(a) : ""); t.textContent = s;
      while (t.getComputedTextLength() > LBL - 26 && s.length > 4) { s = s.slice(0, -2); t.textContent = s + "…"; }
      el("line", {x1: LBL, x2: LBL + plotW, y1: r.y + r.h + 3, y2: r.y + r.h + 3, stroke: "var(--grid)"}, svg);
      D.leases.filter(l => l.agent === a.key).forEach(l => {
        const wEnd = l.granted ?? end(l.ended);
        if (wEnd - l.requested > 0) bar(l.requested, wEnd, r.y + r.h / 2 - 2, 4, {fill: "var(--wait)"}, () => leaseTip(l));
        if (l.granted != null) leaseBars(l, a, r.y + 2, r.h - 4);
      });
    }
  });
  el("line", {x1: x(nowRel), x2: x(nowRel), y1: AX - 4, y2: H, stroke: "var(--ink)", "stroke-width": 1, "stroke-dasharray": "2 3", opacity: .5}, svg);
}

function renderFeed() {
  const ev = [];
  for (const l of D.leases) {
    const w = `<span class="who">${who(byAgent[l.agent])}</span>`;
    const what = l.verify ? "grading lease" : "GPU";
    if (l.granted != null) ev.push([l.granted, `${w} got the ${what} after ${fmtDur(l.granted - l.requested)}`]);
    else if (l.state === "queued") ev.push([l.requested, `${w} asked for the ${what}`]);
    if (l.ended != null && l.granted != null) ev.push([l.ended, `${w} released the ${what} (${esc(l.end_reason || l.state)})`]);
  }
  for (const j of D.jobs) {
    const l = leaseById[j.lease]; if (!l || l.verify || j.start == null) continue;
    const w = `<span class="who">${who(byAgent[l.agent])}</span>`;
    const cmd = esc(j.argv.length > 70 ? j.argv.slice(0, 70) + "…" : j.argv);
    ev.push([j.start, `${w} started J${j.id}: <code>${cmd}</code>`]);
    if (j.end != null) ev.push([j.end, `${w} J${j.id} ${j.exit_code === 0 ? "finished" : "ended" + (j.exit_code != null ? " with exit " + j.exit_code : "")} after ${fmtDur(j.end - j.start)}`]);
  }
  ev.sort((p, q) => q[0] - p[0]);
  document.getElementById("feed").innerHTML = ev.slice(0, 14).map(([t, h]) => `<li><span class="t">${ago(nowRel - t)}</span><span>${h}</span></li>`).join("")
    || `<li class="empty" style="display:block">Nothing yet.</li>`;
}

function renderBars() {
  // GPU time held and job time per agent, sorted by held (one measure, one axis); a tick at each agent's budget
  const rows = D.agents.map(a => {
    const ls = D.leases.filter(l => l.agent === a.key && !l.verify && l.granted != null);
    const held = usedSec(a);
    const job = ls.reduce((s, l) => s + union(D.jobs.filter(j => j.lease === l.id && j.start != null).map(j => [j.start, end(j.end)])), 0);
    return {a, held, job, B: budgetSec(a)};
  }).sort((p, q) => q.held - p.held);
  const Bs = [...new Set(rows.map(r => r.B).filter(b => b))];
  const max = Math.max(...Bs, ...rows.map(r => r.held), 1);
  document.getElementById("bars").innerHTML = rows.map(r => `<div style="display:grid;grid-template-columns:minmax(120px,250px) 1fr auto;gap:10px;align-items:center;margin:5px 0;font-size:13px">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(name(r.a))}"><i class="sw" style="background:${color(r.a)}"></i> ${esc(short(r.a))} <span class="sub">${esc(harness(r.a))}</span></span>
      <span style="position:relative;height:14px;background:var(--track);border-radius:4px;overflow:hidden">
        <i style="position:absolute;left:0;top:0;bottom:0;width:${(100 * r.held / max).toFixed(2)}%;background:${color(r.a)};opacity:.35;border-radius:4px"></i>
        <i style="position:absolute;left:0;top:0;bottom:0;width:${(100 * r.job / max).toFixed(2)}%;background:${color(r.a)};border-radius:4px"></i>
        ${r.B ? `<i style="position:absolute;top:-2px;bottom:-2px;width:2px;left:calc(${(100 * r.B / max).toFixed(2)}% - 1px);background:var(--ink);opacity:.6"></i>` : ""}
      </span><span class="sub" style="text-align:right;white-space:nowrap;min-width:70px">${fmtMin(r.held)}${r.B ? " / " + fmtMin(r.B) : ""}</span></div>`).join("") +
    `<div class="legend" style="margin-top:10px"><span><i class="sw" style="background:var(--s0)"></i>running jobs</span><span><i class="sw" style="background:var(--s0);opacity:.35"></i>leased</span>${Bs.length ? `<span><i class="sw" style="background:var(--ink);width:2px;opacity:.6"></i>budget${Bs.length === 1 ? ` (${fmtMin(Bs[0])})` : ""}</span>` : ""}</div>`;
}

// ------------------------------------------------------------------ polling
async function tick() {
  try {
    const r = await fetch("api/state", {cache: "no-store"});
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    D = j; lastOk = Date.now(); failing = false; render();
  } catch (e) { failing = true; console.warn(e); }
  updateLive();
}
function updateLive() {
  const live = document.getElementById("live"), txt = document.getElementById("livetxt");
  const age = lastOk ? (Date.now() - lastOk) / 1000 : Infinity;
  live.classList.toggle("down", failing && age > 10); live.classList.toggle("stale", !failing && age > 10);
  txt.textContent = !lastOk ? (failing ? "can't reach the monitor" : "connecting…") : failing && age > 10 ? `offline · last update ${fmtDur(age)} ago` : "Live";
}
if (D) render(); else tick();
updateLive();
setInterval(tick, 2000); setInterval(updateLive, 1000);
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => D && render(), 150); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
