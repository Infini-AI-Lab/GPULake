"""GPU sharing timeline: which agent held which GPU when, what ran on it, and who waited.

Reads a coordinator database (read-only; works on a live one or after the run) and writes a self-contained
HTML page:
- one lane per pool GPU: the lease holding it, colored by agent (light: held, solid: a job running,
  hatched: a verifier lease), with the GPU's utilization (NVML, % of time a kernel ran) underneath;
- one lane per agent: waiting for a lease (gray), holding one, running jobs;
- a table of every lease.
Hover any bar for details; drag across the chart to zoom, double-click to reset.

    python -m gpucoord.timeline coord.db -o timeline.html [--harbor-jobs JOBS_DIR] [--json data.json]
    gpuctl timeline -o timeline.html            # the configured coordinator's database

--harbor-jobs labels each trial with its Harbor job (e.g. demo-claude-code / demo-codex): lease agents are
named after trials (`<trial>__env`, `<trial>__env.verify`) and say nothing about the harness.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import time

SLOTS = 8   # categorical palette slots in the page


def _rows(db, sql, *args):
    return [dict(r) for r in db.execute(sql, args)]


def load(db_path: str, harbor_jobs: str | None = None, user: str | None = None,
         t_from: float | None = None, t_to: float | None = None, max_points: int = 1500) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    pool = {r["uuid"]: r["idx"] for r in _rows(db, "SELECT uuid, idx FROM pool")}
    leases = _rows(db, "SELECT * FROM leases ORDER BY id")
    if user:
        leases = [l for l in leases if l["user"] == user]
    for l in leases:
        l["gpu_uuids"] = json.loads(l["gpu_uuids"] or "[]")
    jcols = {r[1] for r in db.execute("PRAGMA table_info(jobs)")}
    jobs = _rows(db, "SELECT id, lease_id, agent, argv, state, exit_code, created, ended"
                     + (", started" if "started" in jcols else "") + " FROM jobs ORDER BY id")
    lease_ids = {l["id"] for l in leases}
    jobs = [j for j in jobs if j["lease_id"] in lease_ids]
    times = [t for l in leases for t in (l["created"], l["granted"], l["ended"]) if t]
    now = time.time()
    t0 = t_from if t_from is not None else (min(times) if times else now)
    t1 = t_to if t_to is not None else max([t for t in times if t] + [t for l in leases if l["state"] == "granted"
                                                                         for t in [now]] or [now])
    t0 -= 0.01 * (t1 - t0) if t_from is None else 0
    t1 += 0.01 * (t1 - t0) if t_to is None else 0

    # utilization per pool GPU, bucketed to at most max_points points (mean of each bucket)
    util = {}
    span = max(t1 - t0, 1.0)
    bucket = max(span / max_points, 0.0)
    for u in pool:
        pts = _rows(db, "SELECT t, util FROM gpu_samples WHERE uuid=? AND t>=? AND t<=? ORDER BY t", u, t0, t1)
        out, cur, acc = [], None, []
        for p in pts:
            if p["util"] is None:
                continue
            b = int((p["t"] - t0) / bucket) if bucket else p["t"]
            if cur is not None and b != cur:
                out.append([round(t0 + (cur + 0.5) * bucket - t0, 1) if bucket else round(cur - t0, 1),
                            round(sum(acc) / len(acc), 1)])
                acc = []
            cur = b
            acc.append(p["util"])
        if acc:
            out.append([round(t0 + (cur + 0.5) * bucket - t0, 1) if bucket else round(cur - t0, 1),
                        round(sum(acc) / len(acc), 1)])
        util[u] = out
    db.close()

    # Harbor labels: trial dir name -> job name
    trial_job = {}
    if harbor_jobs and os.path.isdir(harbor_jobs):
        for job in sorted(os.listdir(harbor_jobs)):
            jd = os.path.join(harbor_jobs, job)
            if os.path.isdir(jd):
                for trial in os.listdir(jd):
                    if os.path.isdir(os.path.join(jd, trial)):
                        trial_job[trial] = job.split("--")[0]   # demo-codex--tasks: same harness as demo-codex

    def entity(agent: str) -> tuple[str, bool]:
        """lease agent -> (trial/agent key, is verifier)"""
        verify = agent.endswith(".verify")
        base = agent[: -len(".verify")] if verify else agent
        return (base[: -len("__env")] if base.endswith("__env") else base), verify

    agents = {}
    for l in leases:
        key, _ = entity(l["agent"])
        if key not in agents:
            name, _, suffix = key.partition("__")
            job = trial_job.get(key)
            agents[key] = {"key": key, "user": l["user"], "label": name + (f" ({suffix})" if suffix else ""),
                           "job": job, "first": l["created"]}
    order = sorted(agents.values(), key=lambda a: (a["job"] or "", a["first"]))
    # color: one categorical slot per agent (8 slots, never cycled). Past 8 agents, color by Harbor job when
    # that gives 2-8 groups; otherwise slots repeat (the agent lanes and tooltips still name every agent).
    jobs_seen = sorted({a["job"] for a in order if a["job"]})
    color_by = "agent" if len(order) <= SLOTS else ("job" if 1 < len(jobs_seen) <= SLOTS else "repeat")
    for i, a in enumerate(order):
        a["slot"] = jobs_seen.index(a["job"]) if color_by == "job" else i % SLOTS
        a.pop("first")

    def rel(t):
        return None if t is None else round(t - t0, 2)

    out_leases = []
    for l in leases:
        key, verify = entity(l["agent"])
        out_leases.append({
            "id": l["id"], "agent": key, "verify": verify, "purpose": l.get("purpose") or "",
            "gpus": [pool[u] for u in l["gpu_uuids"] if u in pool], "state": l["state"],
            "requested": rel(l["created"]), "granted": rel(l["granted"]), "ended": rel(l["ended"]),
            "end_reason": l.get("end_reason") or "", "hours": l["hours"]})
    lease_raw = {l["id"]: l for l in leases}
    out_jobs = []
    for j in jobs:
        start = j.get("started") or (j["created"] if j["state"] != "queued" else None)
        # a job can only run inside its lease: clip to [granted, ended] (a job cancelled while its lease was
        # still queued never ran, though older databases backfilled `started` from `created`)
        l = lease_raw[j["lease_id"]]
        if l["granted"] is None:
            start = None
        elif start is not None:
            start = max(start, l["granted"])
            if l["ended"] is not None and j["ended"] is not None:
                j["ended"] = min(j["ended"], l["ended"])
        try:
            argv = " ".join(json.loads(j["argv"]))
        except Exception:
            argv = str(j["argv"])
        out_jobs.append({"id": j["id"], "lease": j["lease_id"], "start": rel(start), "end": rel(j["ended"]),
                         "state": j["state"], "exit_code": j["exit_code"], "argv": argv[:300]})
    return {"t0": t0, "span": round(t1 - t0, 2), "color_by": color_by, "color_groups": jobs_seen, "now_rel": rel(now) if t_to is None else None,
            "gpus": [{"uuid": u, "idx": i, "util": util.get(u, []),
                      "label": f"GPU {i}" if u.startswith("GPU-") else u}   # rented slots by name: runpod:0
                     for u, i in sorted(pool.items(), key=lambda kv: kv[1])],
            "agents": order, "leases": out_leases, "jobs": out_jobs, "db": os.path.abspath(db_path),
            "made": time.strftime("%Y-%m-%d %H:%M:%S %Z")}


def render(data: dict, title: str = "GPU sharing timeline") -> str:
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("db", help="the coordinator's SQLite database (coord.db)")
    ap.add_argument("-o", "--out", default="timeline.html")
    ap.add_argument("--harbor-jobs", help="Harbor jobs dir: label trials with their job name")
    ap.add_argument("--user", help="only this user's leases")
    ap.add_argument("--from", dest="t_from", type=float, help="window start (unix seconds)")
    ap.add_argument("--to", dest="t_to", type=float, help="window end (unix seconds)")
    ap.add_argument("--title", default="GPU sharing timeline")
    ap.add_argument("--json", help="also write the extracted data as JSON")
    a = ap.parse_args(argv)
    d = load(a.db, a.harbor_jobs, a.user, a.t_from, a.t_to)
    with open(a.out, "w") as f:
        f.write(render(d, a.title))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(d, f, indent=1)
    print(f"{a.out}: {len(d['gpus'])} GPUs, {len(d['agents'])} agents, {len(d['leases'])} leases, "
          f"{len(d['jobs'])} jobs over {d['span'] / 60:.1f} min")


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.10); --wait: #b9b8b0; --util: #6f6e69;
  --s0: #2a78d6; --s1: #eb6834; --s2: #1baf7a; --s3: #eda100; --s4: #e87ba4; --s5: #008300; --s6: #6250d6; --s7: #e34948;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10); --wait: #55544f; --util: #a8a79f;
    --s0: #3987e5; --s1: #d95926; --s2: #199e70; --s3: #c98500; --s4: #d55181; --s5: #008300; --s6: #9085e9; --s7: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10); --wait: #55544f; --util: #a8a79f;
  --s0: #3987e5; --s1: #d95926; --s2: #199e70; --s3: #c98500; --s4: #d55181; --s5: #008300; --s6: #9085e9; --s7: #e66767;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1400px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
h2 { font-size: 15px; font-weight: 600; margin: 28px 0 8px; }
.sub { color: var(--ink2); margin: 0 0 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin: 16px 0; }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 10px 12px; }
.tile .l { color: var(--ink2); font-size: 12px; }
.tile .v { font-size: 20px; font-weight: 600; }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 12px; overflow: hidden; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 0 0 10px; color: var(--ink2); font-size: 12px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.toolbar { display: flex; gap: 8px; align-items: center; color: var(--ink2); font-size: 12px; margin-bottom: 6px; }
button { font: inherit; font-size: 12px; color: var(--ink); background: var(--surface); border: 1px solid var(--axis); border-radius: 6px; padding: 3px 10px; cursor: pointer; }
svg text { font: 11px system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--ink2); }
svg .lane-label { fill: var(--ink); font-size: 12px; }
svg .tick { fill: var(--muted); }
#tip { position: fixed; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--ring);
       box-shadow: 0 4px 16px rgba(0,0,0,.12); border-radius: 8px; padding: 8px 10px; font-size: 12px; max-width: 380px;
       display: none; z-index: 10; }
#tip b { font-weight: 600; }
#tip .k { color: var(--ink2); }
.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink2); font-weight: 600; }
td.num, th.num { text-align: right; }
details summary { cursor: pointer; color: var(--ink2); margin: 24px 0 8px; }
.foot { color: var(--muted); font-size: 12px; margin-top: 24px; }
</style>
</head>
<body>
<main>
<h1>__TITLE__</h1>
<p class="sub" id="sub"></p>
<div class="tiles" id="tiles"></div>

<h2>Who held each GPU</h2>
<div class="card">
  <div class="legend" id="legend"></div>
  <div class="toolbar"><span id="zoominfo">Drag across the chart to zoom.</span><button id="reset" hidden>Reset zoom</button></div>
  <div id="chart"></div>
</div>

<details>
<summary>Every lease (table)</summary>
<div class="card tablewrap"><table id="table"></table></div>
</details>
<p class="foot" id="foot"></p>
</main>
<div id="tip"></div>
<script>
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const SLOTS = 8;
const color = a => `var(--s${a.slot})`;
const byAgent = Object.fromEntries(D.agents.map(a => [a.key, a]));
const leaseById = Object.fromEntries(D.leases.map(l => [l.id, l]));
const end = v => v == null ? (D.now_rel ?? D.span) : v;
const fmtDur = s => { if (s == null) return "–"; s = Math.max(0, s);
  if (s < 60) return s.toFixed(s < 10 ? 1 : 0) + " s"; if (s < 3600) return (s / 60).toFixed(1) + " min";
  return Math.floor(s / 3600) + " h " + String(Math.round(s % 3600 / 60)).padStart(2, "0") + " min"; };
const clock = r => r == null ? "–" : new Date((D.t0 + r) * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
const name = a => (a.job ? a.job.replace(/^demo-/, "") + " · " : "") + a.label;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

// ---- summary
const held = D.leases.filter(l => l.granted != null);
const union = iv => { let tot = 0, cs = null, ce = null;
  for (const [s, e] of iv.slice().sort((a, b) => a[0] - b[0])) {
    if (ce == null || s > ce) { if (ce != null) tot += ce - cs; cs = s; ce = e; } else ce = Math.max(ce, e); }
  return ce == null ? tot : tot + ce - cs; };
// per GPU, the union of lease (job) intervals: jobs of one lease may overlap and must not count twice
const sumHeld = D.gpus.reduce((s, g) => s + union(held.filter(l => l.gpus.includes(g.idx)).map(l => [l.granted, end(l.ended)])), 0);
const sumJob = D.gpus.reduce((s, g) => s + union(D.jobs.filter(j => j.start != null && leaseById[j.lease].gpus.includes(g.idx))
  .map(j => [j.start, end(j.end)])), 0);
const waits = held.map(l => l.granted - l.requested);
const utilPts = D.gpus.flatMap(g => g.util.map(p => p[1]));
const capacity = D.span * D.gpus.length;
const tiles = [
  ["Window", fmtDur(D.span)], ["GPUs in the pool", D.gpus.length], ["Agents", D.agents.length], ["Leases", D.leases.length],
  ["GPU time leased", (100 * sumHeld / capacity).toFixed(0) + "% of pool"],
  ["GPU time running jobs", (100 * Math.min(sumJob, capacity) / capacity).toFixed(0) + "% of pool"],
  ["Mean utilization", utilPts.length ? (utilPts.reduce((a, b) => a + b, 0) / utilPts.length).toFixed(0) + "%" : "–"],
  ["Queue wait, median", waits.length ? fmtDur(waits.sort((a, b) => a - b)[Math.floor(waits.length / 2)]) : "–"],
];
document.getElementById("tiles").innerHTML = tiles.map(([l, v]) => `<div class="tile"><div class="l">${l}</div><div class="v">${v}</div></div>`).join("");
document.getElementById("sub").textContent = `From ${new Date(D.t0 * 1000).toLocaleString()} · ${D.gpus.length} GPU(s) shared by ${D.agents.length} agent(s)`;
document.getElementById("foot").textContent = `Source: ${D.db} · made ${D.made}. Utilization is NVML's: the share of time a kernel ran, not how much of the GPU it used.`;

// ---- legend
const lg = D.color_by === "job"
  ? D.color_groups.map((g, i) => `<span><i class="sw" style="background:var(--s${i})"></i>${esc(g)} (${D.agents.filter(a => a.job === g).length} agents)</span>`)
  : D.agents.map(a => `<span><i class="sw" style="background:${color(a)}"></i>${esc(name(a))}</span>`);
if (D.color_by === "repeat") lg.push(`<span>Colors repeat past 8 agents: the lanes below and the tooltips name each agent.</span>`);
lg.push(`<span><i class="sw" style="background:var(--s0);opacity:.35"></i>leased, no job running</span>`,
        `<span><i class="sw" style="background:var(--s0)"></i>job running</span>`,
        `<span><svg width="12" height="12"><rect width="12" height="12" rx="3" fill="url(#hatch-0)"/></svg>verifier lease</span>`,
        `<span><i class="sw" style="background:var(--wait);height:4px"></i>waiting for a lease</span>`);
document.getElementById("legend").innerHTML = lg.join("");

// ---- chart
let view = [0, D.span];
const tip = document.getElementById("tip");
function el(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }

function niceStep(span, px) {
  const target = span / Math.max(2, px / 110);
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600];
  return steps.find(s => s >= target) || 21600;
}
const tickLabel = s => s < 3600 ? (s % 60 ? s + "s" : (s / 60) + "m") : Math.floor(s / 3600) + "h" + (s % 3600 ? String(Math.round(s % 3600 / 60)).padStart(2, "0") : "");

function draw() {
  const host = document.getElementById("chart");
  host.innerHTML = "";
  const W = host.clientWidth, LBL = Math.min(260, Math.max(140, W * 0.22)), R = 12;
  const plotW = Math.max(100, W - LBL - R);
  const LANE = 26, UTIL = 34, GAP = 10, AX = 24;
  const rows = [];
  D.gpus.forEach(g => { rows.push({kind: "gpu", g, h: LANE}); rows.push({kind: "util", g, h: UTIL}); });
  rows.push({kind: "head", text: "Per agent", h: 26});
  D.agents.forEach(a => rows.push({kind: "agent", a, h: LANE}));
  let y = AX; rows.forEach(r => { r.y = y; y += r.h + (r.kind === "util" || r.kind === "agent" ? GAP : 2); });
  const H = y + 4;
  const svg = el("svg", {width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "GPU sharing timeline"}, host);
  const defs = el("defs", {}, svg);
  for (let i = 0; i < SLOTS; i++) {
    const p = el("pattern", {id: `hatch-${i}`, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"}, defs);
    el("rect", {width: 6, height: 6, fill: `var(--s${i})`, "fill-opacity": .25}, p);
    el("rect", {width: 3, height: 6, fill: `var(--s${i})`}, p);
  }
  const x = t => LBL + (t - view[0]) / (view[1] - view[0]) * plotW;
  const clipId = "clip"; const cp = el("clipPath", {id: clipId}, defs); el("rect", {x: LBL, y: 0, width: plotW, height: H}, cp);

  // grid + axis
  const step = niceStep(view[1] - view[0], plotW);
  for (let t = Math.ceil(view[0] / step) * step; t <= view[1]; t += step) {
    el("line", {x1: x(t), x2: x(t), y1: AX - 4, y2: H, stroke: "var(--grid)", "stroke-width": 1}, svg);
    const tx = el("text", {x: x(t), y: AX - 8, "text-anchor": "middle", class: "tick"}, svg); tx.textContent = tickLabel(t);
  }
  const g = el("g", {"clip-path": `url(#${clipId})`}, svg);
  const bar = (x0, x1, yy, h, attrs, info) => {
    const a = Math.max(x(x0), LBL - 2), b = Math.min(x(x1), LBL + plotW + 2);
    if (b < LBL || a > LBL + plotW) return;
    const w = Math.max(1.5, b - a - (b - a > 4 ? 2 : 0));   // 2px surface gap between touching segments
    const r = el("rect", Object.assign({x: a + (b - a > 4 ? 1 : 0), y: yy, width: w, height: h, rx: Math.min(4, w / 2)}, attrs), g);
    if (info) { r.addEventListener("mousemove", e => showTip(e, info)); r.addEventListener("mouseleave", hideTip); r.style.cursor = "default"; }
  };

  rows.forEach(r => {
    if (r.kind === "gpu") {
      const t = el("text", {x: 4, y: r.y + r.h / 2 + 4, class: "lane-label"}, svg); t.textContent = r.g.label || `GPU ${r.g.idx}`;
      el("line", {x1: LBL, x2: LBL + plotW, y1: r.y + r.h, y2: r.y + r.h, stroke: "var(--axis)", "stroke-width": 1}, svg);
      D.leases.filter(l => l.granted != null && l.gpus.includes(r.g.idx)).forEach(l => {
        const a = byAgent[l.agent];
        bar(l.granted, end(l.ended), r.y + 2, r.h - 4, l.verify ? {fill: `url(#hatch-${a.slot})`} : {fill: color(a), "fill-opacity": .35}, () => leaseTip(l));
        if (!l.verify) D.jobs.filter(j => j.lease === l.id && j.start != null).forEach(j =>
          bar(j.start, end(j.end), r.y + 2, r.h - 4, {fill: color(a)}, () => jobTip(j, l)));
      });
    } else if (r.kind === "util") {
      const t = el("text", {x: 4, y: r.y + r.h / 2 + 4}, svg); t.textContent = "utilization";
      el("line", {x1: LBL, x2: LBL + plotW, y1: r.y + r.h, y2: r.y + r.h, stroke: "var(--axis)", "stroke-width": 1}, svg);
      const yv = v => r.y + r.h - v / 100 * (r.h - 2);
      const pts = r.g.util.filter(p => p[0] >= view[0] - 60 && p[0] <= view[1] + 60);
      if (pts.length) {
        const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${yv(p[1]).toFixed(1)}`).join("");
        el("path", {d: line + `L${x(pts[pts.length - 1][0]).toFixed(1)},${r.y + r.h}L${x(pts[0][0]).toFixed(1)},${r.y + r.h}Z`, fill: "var(--util)", "fill-opacity": .14}, g);
        el("path", {d: line, fill: "none", stroke: "var(--util)", "stroke-width": 1.5, "stroke-linejoin": "round"}, g);
      }
      const lab = el("text", {x: LBL - 6, y: r.y + 8, "text-anchor": "end", class: "tick"}, svg); lab.textContent = "100%";
      const hit = el("rect", {x: LBL, y: r.y, width: plotW, height: r.h, fill: "transparent"}, svg);
      hit.addEventListener("mousemove", e => {
        const t = view[0] + (e.offsetX - LBL) / plotW * (view[1] - view[0]);
        let best = null; for (const p of r.g.util) if (!best || Math.abs(p[0] - t) < Math.abs(best[0] - t)) best = p;
        if (best) showTip(e, () => `<b>${esc(r.g.label || "GPU " + r.g.idx)}</b> · ${clock(best[0])} (+${fmtDur(best[0])})<br><span class="k">utilization</span> ${best[1]}%`);
      });
      hit.addEventListener("mouseleave", hideTip);
    } else if (r.kind === "head") {
      const t = el("text", {x: 4, y: r.y + 17, class: "lane-label", "font-weight": 600}, svg); t.textContent = r.text;
    } else if (r.kind === "agent") {
      const a = r.a;
      el("rect", {x: 4, y: r.y + r.h / 2 - 5, width: 10, height: 10, rx: 3, fill: color(a)}, svg);
      const t = el("text", {x: 20, y: r.y + r.h / 2 + 4, class: "lane-label"}, svg);
      let s = name(a); t.textContent = s;
      while (t.getComputedTextLength() > LBL - 26 && s.length > 4) { s = s.slice(0, -2); t.textContent = s + "…"; }
      const tt = el("title", {}, t); tt.textContent = name(a);
      el("line", {x1: LBL, x2: LBL + plotW, y1: r.y + r.h, y2: r.y + r.h, stroke: "var(--grid)", "stroke-width": 1}, svg);
      D.leases.filter(l => l.agent === a.key).forEach(l => {
        const wEnd = l.granted ?? end(l.ended);
        if (wEnd - l.requested > 0) bar(l.requested, wEnd, r.y + r.h / 2 - 2, 4, {fill: "var(--wait)"}, () => leaseTip(l));
        if (l.granted == null) return;
        bar(l.granted, end(l.ended), r.y + 2, r.h - 4, l.verify ? {fill: `url(#hatch-${a.slot})`} : {fill: color(a), "fill-opacity": .35}, () => leaseTip(l));
        if (!l.verify) D.jobs.filter(j => j.lease === l.id && j.start != null).forEach(j =>
          bar(j.start, end(j.end), r.y + 2, r.h - 4, {fill: color(a)}, () => jobTip(j, l)));
      });
    }
  });

  // drag to zoom
  let drag = null; const sel = el("rect", {y: AX - 4, height: H - AX + 4, fill: "var(--ink)", "fill-opacity": .06, visibility: "hidden"}, svg);
  svg.addEventListener("mousedown", e => { if (e.offsetX < LBL) return; drag = e.offsetX; sel.setAttribute("x", drag); sel.setAttribute("width", 0); sel.setAttribute("visibility", "visible"); e.preventDefault(); });
  svg.addEventListener("mousemove", e => { if (drag == null) return; const a = Math.min(drag, e.offsetX), b = Math.max(drag, e.offsetX); sel.setAttribute("x", a); sel.setAttribute("width", b - a); });
  window.onmouseup = e => { if (drag == null) return; const r = svg.getBoundingClientRect(); const xe = e.clientX - r.left;
    const a = Math.max(LBL, Math.min(drag, xe)), b = Math.min(LBL + plotW, Math.max(drag, xe)); drag = null; sel.setAttribute("visibility", "hidden");
    if (b - a > 6) { const t = px => view[0] + (px - LBL) / plotW * (view[1] - view[0]); view = [t(a), t(b)]; draw(); } };
  svg.addEventListener("dblclick", resetZoom);
  const zoomed = view[0] > 0 || view[1] < D.span;
  document.getElementById("reset").hidden = !zoomed;
  document.getElementById("zoominfo").textContent = zoomed ? `Showing +${fmtDur(view[0])} to +${fmtDur(view[1])}.` : "Drag across the chart to zoom; double-click to reset.";
}
function resetZoom() { view = [0, D.span]; draw(); }
document.getElementById("reset").onclick = resetZoom;

function leaseTip(l) {
  const a = byAgent[l.agent];
  return `<b>${esc(name(a))}</b>${l.verify ? " · verifier" : ""}<br>` +
    `<span class="k">lease</span> L${l.id} · GPU ${l.gpus.join(", ") || "–"} · ${esc(l.purpose)}<br>` +
    `<span class="k">requested</span> ${clock(l.requested)} · <span class="k">waited</span> ${fmtDur(l.granted != null ? l.granted - l.requested : null)}<br>` +
    `<span class="k">held</span> ${clock(l.granted)} – ${l.ended != null ? clock(l.ended) : "now"} (${fmtDur(l.granted != null ? end(l.ended) - l.granted : null)})<br>` +
    `<span class="k">ended</span> ${esc(l.end_reason || l.state)}`;
}
function jobTip(j, l) {
  return leaseTip(l) + `<br><span class="k">job</span> J${j.id}: ${esc(j.argv)}<br>` +
    `<span class="k">ran</span> ${clock(j.start)} – ${j.end != null ? clock(j.end) : "now"} (${fmtDur(end(j.end) - j.start)})` +
    (j.exit_code != null ? ` · exit ${j.exit_code}` : "");
}
function showTip(e, f) { tip.innerHTML = f(); tip.style.display = "block";
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - w - 8) + "px"; tip.style.top = Math.min(e.clientY + 14, innerHeight - h - 8) + "px"; }
function hideTip() { tip.style.display = "none"; }

// ---- table
const rowsT = D.leases.map(l => {
  const a = byAgent[l.agent]; const js = D.jobs.filter(j => j.lease === l.id && j.start != null);
  const jt = js.reduce((s, j) => s + end(j.end) - j.start, 0);
  return `<tr><td>L${l.id}</td><td><i class="sw" style="background:${color(a)}"></i> ${esc(name(a))}${l.verify ? " · verifier" : ""}</td>` +
    `<td>${l.gpus.join(", ")}</td><td>${clock(l.requested)}</td><td class="num">${fmtDur(l.granted != null ? l.granted - l.requested : null)}</td>` +
    `<td class="num">${fmtDur(l.granted != null ? end(l.ended) - l.granted : null)}</td><td class="num">${js.length}</td><td class="num">${fmtDur(jt)}</td>` +
    `<td>${esc(l.purpose)}</td><td>${esc(l.end_reason || l.state)}</td></tr>`;
}).join("");
document.getElementById("table").innerHTML = `<thead><tr><th>lease</th><th>agent</th><th>GPU</th><th>requested</th><th class="num">waited</th>` +
  `<th class="num">held</th><th class="num">jobs</th><th class="num">job time</th><th>purpose</th><th>ended</th></tr></thead><tbody>${rowsT}</tbody>`;

draw();
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(draw, 150); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
