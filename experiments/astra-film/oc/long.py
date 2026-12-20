#!/usr/bin/env python3
"""long.py: a long film (e.g. 30 minutes) made by OpenCode agents, in three phases:

  1. plan     one showrunner sandbox writes the screenplay with dialogue, cuts it into 30-60 s segments
              (segments.json), and makes the bible (voices, look, sound, place plates) and the cast sheets
  2. segments up to --parallel segment sandboxes at a time, one per segment, each a full film-oc.sh run of its own
              (own OpenCode session, own critic, own gpulake identity; H3 takes through the shared H3 router, at most
              FILM_H3_MAX_PENDING queued per segment). A segment that continues the one before (continues_from) starts
              when that one is done, from its last frames and sound.
  3. edit     one editor sandbox cuts the segments together, scores and mixes; it may ask for remakes (film redo),
              which this orchestrator runs in parallel and drops into the edit.

  long.py start BRIEF -n NAME [--minutes 30] [--parallel 4] [--plan-hours 3] [--seg-hours 2] [--edit-hours 4]
                [--model PROVIDER/MODEL] [--critic-model ...] [--min-score 7]
  long.py status NAME          one screen of where everything is
  long.py resume NAME          start the orchestrator again (after a crash or a host restart); state is kept
  long.py stop NAME            stop the orchestrator and every sandbox of the show (work is kept)

State and results: ~/astra-oc/shows/NAME/ (state.json, orchestrator.log, plan/, seed/, segments/, final/).
Runs: ~/astra-oc/runs/NAME-plan, NAME-s01..., NAME-edit (a segment's run dir is cleaned after its film is harvested).
"""
import argparse, glob, json, os, re, shutil, signal, subprocess, sys, time

OC = os.path.dirname(os.path.abspath(__file__))
LAUNCH = os.path.join(OC, "film-oc.sh")
RUNS = os.path.join(OC, "runs")
SHOWS = os.path.join(OC, "shows")
SEG_DISK_GB = 8


LAUNCH_TRIES = 4          # launches of one segment before it counts as failed
LAUNCH_RETRY_S = 300

def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Show:
    def __init__(self, name):
        self.name = name
        self.dir = os.path.join(SHOWS, name)
        self.sp = os.path.join(self.dir, "state.json")
        self.st = json.load(open(self.sp)) if os.path.exists(self.sp) else {}

    def save(self):
        tmp = self.sp + ".tmp"
        json.dump(self.st, open(tmp, "w"), indent=1)
        os.replace(tmp, self.sp)

    def log(self, msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(os.path.join(self.dir, "orchestrator.log"), "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- sandboxes
def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def cont_state(run):
    r = sh(["docker", "inspect", "-f", "{{.State.Running}} {{.State.ExitCode}}", f"film-{run}"])
    if r.returncode:
        return None, None
    a, b = r.stdout.split()
    return a == "true", int(b)


def run_result(run):
    """complete | gave up | error:<msg> | None (still going)"""
    logs = sorted(glob.glob(os.path.join(RUNS, run, "logs", "agent*.jsonl")), key=os.path.getmtime)
    if not logs:
        return None
    txt = open(logs[-1], errors="replace").read()
    if '"gate":"complete"' in txt:
        return "complete"
    if '"gate":"gave up"' in txt:
        return "gave up"
    ex = logs[-1][:-len(".jsonl")] + ".exit"
    if os.path.exists(ex):
        errs = re.findall(r'"error":"([^"]*)"', txt)
        return "error:" + (errs[-1] if errs else open(ex).read().strip())
    return None


def docker_uptime():
    ts = sh(["systemctl", "show", "docker", "--property=ActiveEnterTimestamp", "--value"]).stdout.strip()
    r = sh(["date", "-d", ts, "+%s"])
    return time.time() - int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else 1e9


def launch(show, run, story, secs, hours, addons, env, extra_args=()):
    e = dict(os.environ, **{k: str(v) for k, v in env.items()})
    args = ["bash", LAUNCH, story, "-n", run, "-s", str(secs), "-H", str(hours), "-L", "none",
            "-m", show.st["model"], "-C", show.st["critic_model"], *extra_args]
    for x in addons:
        args += ["-x", x]
    lf = os.path.join(show.dir, "launch.log")
    with open(lf, "a") as f:
        f.write(f"{now()} {' '.join(args)}\n")
        p = subprocess.run(args, env=e, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=900)
    return p.returncode == 0


def resume(show, run, note):
    e = dict(os.environ, FILM_NOTE=note)
    with open(os.path.join(show.dir, "launch.log"), "a") as f:
        f.write(f"{now()} resume {run}\n")
        p = subprocess.run(["bash", LAUNCH, "-n", run, "-c"], env=e, stdout=f, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, timeout=900)
    return p.returncode == 0


def watch_run(show, rec):
    """rec: a dict with 'run', 'resumes'. Returns the run's result, resuming it after a Docker kill."""
    res = run_result(rec["run"])
    if res:
        return res
    running, code = cont_state(rec["run"])
    if running is None:
        return "error:sandbox missing"
    if not running:
        if os.path.exists(os.path.join(RUNS, rec["run"], "logs", "DISK_GUARD")):
            return None                              # host.py resumes it when the disk frees up
        if code == 137 and rec.get("resumes", 0) < 5:
            if docker_uptime() < 600:
                return None
            rec["resumes"] = rec.get("resumes", 0) + 1
            show.log(f"{rec['run']}: sandbox was killed (Docker restart?): resume {rec['resumes']}")
            resume(show, rec["run"], "The host's Docker daemon was restarted and killed your sandbox and any running "
                   "job; files being written at that moment may be incomplete, so check them before use.")
            return None
        return f"error:sandbox exited with {code}"
    return None


def in_cont(run, script, timeout=1800):
    return sh(["docker", "exec", f"film-{run}", "bash", "-c", "export PATH=/harness/bin:$PATH; " + script], timeout=timeout)


def remove_run(show, run, keep_logs=True):
    sh(["docker", "rm", "-f", f"film-{run}"])
    rd = os.path.join(RUNS, run)
    if keep_logs:
        shutil.rmtree(os.path.join(rd, "work"), ignore_errors=True)
        shutil.rmtree(os.path.join(rd, "oc", "data"), ignore_errors=True)
    else:
        shutil.rmtree(rd, ignore_errors=True)
    snap = os.path.join(OC, "snapshots", run)
    if os.path.isdir(snap):
        sh(["chmod", "-R", "u+w", snap])
        shutil.rmtree(snap, ignore_errors=True)


# ---------------------------------------------------------------- plan
PLAN_PROMPT = ("You are the showrunner of a long film ({minutes:g} minutes, {secs} s). Your playbook is AGENTS.md (in "
               "your instructions, also at /harness/AGENTS.md): read its last sections first ('The show' overrides the "
               "filmmaking workflow, the H3 sections tell you how the crews will shoot). The brief is /work/story.md. "
               "Deliver the screenplay{dlg}, segments.json, the bible{refs}, the cast sheets and notes.md as the show "
               "section asks. You have {hours:g} hours. Look at images with your read tool. Work autonomously until film "
               "gate --check reports it complete; do not ask questions. Never run heavy compute on the sandbox CPUs (AGENTS.md, hard rule): it goes to GPUs.")

SEG_PROMPT = ("You are a filmmaker on a long film made by several crews in parallel. Your playbook is AGENTS.md (in your "
              "instructions, also at /harness/AGENTS.md): its last section, 'One segment of a long film', overrides the "
              "rest where they differ. Your segment's brief is /work/story.md, its lines are in /work/script.json, the "
              "film's cast sheets are in /work/cast and its bible in /work/bible. Make /work/film.mp4 ({secs} s) and "
              "/work/notes.md. You have {hours:g} hours: a first complete film.mp4 by about 40% of that, then improve "
              "it. Look at images with your read tool. Work autonomously until film gate --check reports it complete; "
              "do not ask questions. Never run heavy compute on the sandbox CPUs (AGENTS.md, hard rule): it goes to GPUs.")

EDIT_PROMPT = ("You are the editor, composer and mixer of a long film ({minutes:g} minutes) made in {n} segments by "
               "separate crews. Your playbook is AGENTS.md: its last section, 'The edit', overrides the rest. The "
               "segments are in /work/segments, the plan in /work/segments.json, the screenplay in /work/screenplay.md, "
               "the brief in /work/story.md, the bible in /work/bible. Deliver /work/edit.json, /work/film.mp4 and "
               "/work/notes.md. You have {hours:g} hours: a rough cut in the first 20% of it. Work autonomously until "
               "film gate --check reports it complete; do not ask questions. Never run heavy compute on the sandbox CPUs (AGENTS.md, hard rule): it goes to GPUs.")


def start_plan(show):
    st = show.st
    run = f"{show.name}-plan"
    env = {"FILM_MODE": "plan", "FILM_DIALOGUE": "1" if st.get("dialogue") else "0", "FILM_H3_MAX_PENDING": "4",
           "FILM_EXTRA_ENV": "FILM_SEG_MIN=30 FILM_SEG_MAX=60",
           "FILM_PROMPT": PLAN_PROMPT.format(minutes=st["seconds"] / 60, secs=st["seconds"], hours=st["plan_hours"],
                                             dlg=" with dialogue" if st.get("dialogue") else " (no dialogue)",
                                             refs=" (with a reference voice for every speaking character)"
                                             if st.get("dialogue") else "")}
    ok = launch(show, run, st["brief"], st["seconds"], st["plan_hours"], ["h3", "show"], env,
                ["-q", str(st["min_score"]), "-S", str(st["min_score"]), "-w", "30", "-D", "20"])
    st["plan"] = {"run": run, "started": time.time(), "resumes": 0}
    show.log(f"plan: {'started' if ok else 'FAILED to start'} {run}")
    return ok


def harvest_plan(show):
    run = show.st["plan"]["run"]
    w = os.path.join(RUNS, run, "work")
    pd = os.path.join(show.dir, "plan")
    shutil.rmtree(pd, ignore_errors=True)
    os.makedirs(pd)
    for f in ("segments.json", "screenplay.md", "story.md", "notes.md"):
        if os.path.exists(os.path.join(w, f)):
            shutil.copy(os.path.join(w, f), pd)
    for d in ("bible", "cast"):
        if os.path.isdir(os.path.join(w, d)):
            shutil.copytree(os.path.join(w, d), os.path.join(pd, d))
    if os.path.isdir(os.path.join(w, "refs")):
        shutil.copytree(os.path.join(w, "refs"), os.path.join(pd, "bible", "refs"), dirs_exist_ok=True)
    S = json.load(open(os.path.join(pd, "segments.json")))
    show.st["segs"] = {s["id"]: {"status": "pending", "tries": 0} for s in S["segments"]}
    show.st["order"] = [s["id"] for s in S["segments"]]
    show.log(f"plan: harvested {len(S['segments'])} segments, {sum(float(s['seconds']) for s in S['segments']):.0f} s")


# ---------------------------------------------------------------- segments
def seg_brief(show, S, i, redo_why=None, prev_review=None):
    segs = S["segments"]
    s = segs[i]
    prev = segs[i - 1] if i > 0 else None
    nxt = segs[i + 1] if i + 1 < len(segs) else None
    brief = open(os.path.join(show.dir, "plan", "story.md")).read()
    L = [f"# {S.get('title', 'The film')}: segment {s['id']} of {len(segs)} ({s['seconds']} s)", "",
         "## The film (the brief every crew got)", brief.strip(), "",
         "## Where your segment sits",
         f"- Act {s.get('act')}, scene {s.get('scene')}; place `{s.get('place')}`, {s.get('time', '')}.",
         f"- Before it ({prev['id']}): {prev.get('summary')} It ends: {prev.get('end_state')}" if prev else
         "- It opens the film.",
         f"- After it ({nxt['id']}): {nxt.get('summary')} It starts: {nxt.get('start_state')}" if nxt else
         "- It ends the film.",
         f"- It {'continues directly from ' + s['continues_from'] + ' (see /work/handoff/)' if s.get('continues_from') else 'starts a new scene or follows a cut'}; "
         f"the editor joins it with: {s.get('transition_in') or 'cut'}.", "",
         "## Your segment", s.get("summary", ""), "", "Beats:", *[f"- {b}" for b in s.get("beats", [])], "",
         f"Cast: {', '.join(s.get('cast', []))} (cast sheets in /work/cast/<id>, voices in /work/bible/voices.md"
         + (", reference voices in /work/bible/voices/<id>.wav: every line is checked against them, film voice check)."
            if show.st.get("dialogue") else ")."),
         f"Start state (first frame): {s.get('start_state')}", f"End state (last frame): {s.get('end_state')}",
         f"Sound: {s.get('sound') or 'see bible/sound.md'}", f"VFX: {'yes' if s.get('vfx') else 'no'}"]
    if s.get("notes"):
        L += [f"Notes from the showrunner: {s['notes']}"]
    L += ["", "## Dialogue (exactly as it must be heard; also in /work/script.json)"]
    L += [f"- {l['speaker'].upper()}{' (off-screen)' if l.get('offscreen') else ''}: {l['text']}" for l in s.get("lines", [])] or ["- (none)"]
    L += ["", "The full screenplay is in /work/bible/screenplay.md for context; make only your segment."]
    if redo_why:
        L += ["", "## This is a remake", "The editor asked for this segment to be made again:", redo_why]
        if prev_review:
            L += ["", "What the critics said about the previous version:", prev_review]
    return "\n".join(L) + "\n"


def seg_ready(show, S, i):
    s = S["segments"][i]
    if time.time() < show.st["segs"][s["id"]].get("retry_after", 0):
        return False
    cf = s.get("continues_from")
    return not cf or show.st["segs"].get(cf, {}).get("status") in ("done", "failed")


def make_seed(show, S, i, run, redo_why=None, prev_review=None):
    s = S["segments"][i]
    pd = os.path.join(show.dir, "plan")
    seed = os.path.join(show.dir, "seed", run)
    shutil.rmtree(seed, ignore_errors=True)
    os.makedirs(seed)
    shutil.copytree(os.path.join(pd, "cast"), os.path.join(seed, "cast"))
    shutil.copytree(os.path.join(pd, "bible"), os.path.join(seed, "bible"))
    shutil.copy(os.path.join(pd, "screenplay.md"), os.path.join(seed, "bible", "screenplay.md"))
    json.dump({"segment": s["id"], "cast": s.get("cast", []), "lines": s.get("lines", [])}, open(os.path.join(seed, "script.json"), "w"), indent=1)
    cf = s.get("continues_from")
    hd = os.path.join(show.dir, "segments", "handoff", cf) if cf else None
    if hd and os.path.isdir(hd):
        shutil.copytree(hd, os.path.join(seed, "handoff"))
    sv = os.path.join(show.dir, "salvage", s["id"])
    brief = seg_brief(show, S, i, redo_why, prev_review)
    if os.path.isdir(sv) and not redo_why:
        shutil.copytree(sv, os.path.join(seed, "prev_try"))
        brief += ("\n\nAn earlier try of this segment ran out of time before it delivered a film. Its takes (voice-fixed "
                  "ones end in _v), prompts and notes are in /work/prev_try: review them and reuse the good ones instead of "
                  "re-making them. It failed because its final ffmpeg encode ran under `timeout 100` and was killed after one "
                  "frame: on this sandbox's 2 CPUs a 40 s 1080p x264 encode takes minutes. Cut a complete film.mp4 early "
                  "(-preset veryfast, no timeout), check its duration with film probe, then improve it.")
    story = os.path.join(seed, "story.md")
    open(story, "w").write(brief)
    return seed, story


def start_seg(show, S, i, redo=None):
    st = show.st
    s = S["segments"][i]
    rec = st["segs"][s["id"]] if not redo else redo
    rec["tries"] = rec.get("tries", 0) + 1
    run = f"{show.name}-{s['id']}" + (f"r{redo['n']}" if redo else "") + (f"t{rec['tries']}" if rec["tries"] > 1 and not redo else "")
    seed, story = make_seed(show, S, i, run, redo and redo.get("why"), redo and redo.get("prev_review"))
    m = str(st["min_score"])
    env = {"FILM_MODE": "segment", "FILM_DIALOGUE": "1" if st.get("dialogue") else "0", "FILM_H3_MAX_PENDING": str(st["h3_pending"]),
           "FILM_SEED_DIR": seed, "FILM_PROMPT": SEG_PROMPT.format(secs=s["seconds"], hours=st["seg_hours"])}
    ok = launch(show, run, story, s["seconds"], st["seg_hours"], ["h3", "photoreal", "segment"], env,
                ["-q", m, "-S", m, "-M", m, "-P", m, "-O", m, "-V", m if s.get("vfx") else "0", "-w", "20", "-r", "6",
                 "-D", str(SEG_DISK_GB)])
    shutil.rmtree(seed, ignore_errors=True)
    if ok:
        rec.update({"status": "running", "run": run, "started": time.time(), "resumes": 0})
        show.log(f"{s['id']}: started {run}" + (f" (remake {redo['n']})" if redo else ""))
        return
    # a failed launch (scheduler busy, Docker hiccup) is not a failed segment: clean up and retry later
    rec["tries"] -= 1
    rec["launch_fails"] = rec.get("launch_fails", 0) + 1
    remove_run(show, run, keep_logs=False)
    if rec["launch_fails"] < LAUNCH_TRIES:
        rec.update({"status": "pending", "retry_after": time.time() + LAUNCH_RETRY_S})
        show.log(f"{s['id']}: could not start {run} (launch failure {rec['launch_fails']}); retrying in {LAUNCH_RETRY_S} s")
    else:
        rec.update({"status": "failed", "run": run})
        show.log(f"{s['id']}: FAILED to start {run} {rec['launch_fails']} times; giving up")
    return ok


def salvage(show, sid, w):
    """keep a failed try's takes, prompts and notes for the next try (in its seed as /work/prev_try)"""
    d = os.path.join(show.dir, "salvage", sid)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for sub in ("takes", "prompts"):
        if os.path.isdir(os.path.join(w, sub)):
            shutil.copytree(os.path.join(w, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("parts"))
    for f in ("notes.md", "script.json"):
        if os.path.exists(os.path.join(w, f)):
            shutil.copy(os.path.join(w, f), d)


def harvest_seg(show, S, i, rec, result, dest_dir):
    """copy the segment's film, handoff frames and a summary out of its sandbox; then remove the sandbox"""
    s = S["segments"][i]
    run = rec["run"]
    w = os.path.join(RUNS, run, "work")
    film = os.path.join(w, "film.mp4")
    sid = s["id"]
    if not os.path.exists(film):
        show.log(f"{sid}: {run} ended ({result}) without film.mp4")
        salvage(show, sid, w)
        return False
    pr = in_cont(run, "film probe /work/film.mp4", timeout=120).stdout
    try:
        dur = float(json.loads(pr)["duration"])
    except Exception:
        dur = 0.0
    if dur < 0.5 * s["seconds"]:
        show.log(f"{sid}: {run} ended ({result}) with a {dur:.2f} s film.mp4 (needs {s['seconds']} s): not a delivery")
        salvage(show, sid, w)
        return False
    in_cont(run, "cd /work && mkdir -p .handoff && D=$(film probe film.mp4 | python3 -c 'import json,sys;print(json.load(sys.stdin)[\"duration\"])') "
                 "&& film h3 tail film.mp4 --at $D --out .handoff/prev_tail.mp4 >/dev/null 2>&1; "
                 "ffmpeg -v error -y -sseof -0.1 -i film.mp4 -frames:v 1 -update 1 .handoff/prev_last.png; "
                 "H=$(sha256sum film.mp4 | cut -c1-8); [ -f review/speechmatch-$H.json ] || film speech film.mp4 > /dev/null 2>&1; "
                 "[ -f review/identity-$H.json ] || film identity film.mp4 > /dev/null 2>&1; true")
    gate = in_cont(run, "film gate --check", timeout=600).stdout
    try:
        g = json.loads(gate)
    except Exception:
        g = {}
    import hashlib
    h = hashlib.sha256(open(film, "rb").read()).hexdigest()
    sp_ = os.path.join(w, "review", f"speechmatch-{h[:8]}.json")
    speech = json.load(open(sp_)) if os.path.exists(sp_) else {}
    idp = os.path.join(w, "review", f"identity-{h[:8]}.json")
    ident = json.load(open(idp)) if os.path.exists(idp) else {}
    vfx = None
    for f in glob.glob(os.path.join(w, "review", f"critic-{h[:8]}-*.json")):
        try:
            r = json.load(open(f))
            if r.get("focus") == "vfx" and r.get("status") == "done":
                vfx = r.get("scores")
        except Exception:
            pass
    os.makedirs(dest_dir, exist_ok=True)
    shutil.copy(film, os.path.join(dest_dir, f"{sid}.mp4"))
    if os.path.exists(os.path.join(w, "notes.md")):
        shutil.copy(os.path.join(w, "notes.md"), os.path.join(dest_dir, f"{sid}.notes.md"))
    m = speech.get("match") or {}
    meta = {"id": sid, "run": run, "result": result, "seconds": s["seconds"], "summary": s.get("summary"),
            "scores": {"film": g.get("critic"), "motion": g.get("motion_critic"), "vfx": vfx},
            "open_problems": g.get("problems"),
            "identity": {"per_cast": ident.get("per_cast"), "unknown": ident.get("unknown"),
                         "large_faces": ident.get("large_faces"), "ok": ident.get("ok")},
            "speech": {"found": m.get("found"), "total": m.get("total"), "text": speech.get("text"),
                       "missing": [l["text"] for l in m.get("lines", []) if not l.get("found")]},
            "hours": round((time.time() - rec["started"]) / 3600, 2)}
    json.dump(meta, open(os.path.join(dest_dir, f"{sid}.json"), "w"), indent=1, ensure_ascii=False)
    hd = os.path.join(show.dir, "segments", "handoff", sid)
    shutil.rmtree(hd, ignore_errors=True)
    os.makedirs(hd)
    for f in ("prev_tail.mp4", "prev_last.png"):
        if os.path.exists(os.path.join(w, ".handoff", f)):
            shutil.copy(os.path.join(w, ".handoff", f), hd)
    open(os.path.join(hd, "prev_end.md"), "w").write(
        f"End of {sid}: {s.get('end_state')}\nIts last lines: " +
        " / ".join(f"{l['speaker']}: {l['text']}" for l in s.get("lines", [])[-2:]) + "\n")
    # keep the run's logs and critic reviews; drop its sandbox and work files (the disk is shared)
    rv = os.path.join(RUNS, run, "reviews")
    os.makedirs(rv, exist_ok=True)
    for f in glob.glob(os.path.join(w, "review", "*.json")):
        shutil.copy(f, rv)
    remove_run(show, run)
    f = (meta["scores"]["film"] or {}).get("overall")
    show.log(f"{sid}: harvested ({result}, film critic {f}, lines {m.get('found')}/{m.get('total')}, {meta['hours']} h)")
    return True


# ---------------------------------------------------------------- edit
def start_edit(show, S):
    st = show.st
    run = f"{show.name}-edit"
    seed = os.path.join(show.dir, "seed", run)
    shutil.rmtree(seed, ignore_errors=True)
    os.makedirs(seed)
    pd = os.path.join(show.dir, "plan")
    shutil.copytree(os.path.join(show.dir, "segments"), os.path.join(seed, "segments"),
                    ignore=shutil.ignore_patterns("handoff"))
    for f in ("segments.json", "screenplay.md"):
        shutil.copy(os.path.join(pd, f), seed)
    for d in ("bible", "cast"):
        shutil.copytree(os.path.join(pd, d), os.path.join(seed, d))
    env = {"FILM_MODE": "edit", "FILM_DIALOGUE": "1" if st.get("dialogue") else "0", "FILM_SEED_DIR": seed, "FILM_MAX_REDOS": str(st["max_redos"]),
           "FILM_PROMPT": EDIT_PROMPT.format(minutes=st["seconds"] / 60, n=len(S["segments"]), hours=st["edit_hours"])}
    ok = launch(show, run, os.path.join(pd, "story.md"), st["seconds"], st["edit_hours"], ["edit"], env,
                ["-q", str(st["min_score"]), "-w", "30", "-D", "60"])
    shutil.rmtree(seed, ignore_errors=True)
    st["edit"] = {"run": run, "started": time.time(), "resumes": 0}
    show.log(f"edit: {'started' if ok else 'FAILED to start'} {run}")
    return ok


def check_redos(show, S):
    st = show.st
    run = st["edit"]["run"]
    rdir = os.path.join(RUNS, run, "work", ".film", "redo")
    ids = [s["id"] for s in S["segments"]]
    for f in sorted(glob.glob(os.path.join(rdir, "*.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        key = os.path.basename(f)
        rr = st.setdefault("redos", {}).setdefault(key, {"id": r["id"], "n": len(st["redos"]), "why": r.get("why")})
        if r.get("status") == "requested" and "run" not in rr:
            if time.time() < rr.get("retry_after", 0):
                continue
            if sum(1 for x in st["redos"].values() if x.get("status") == "running") + running_segs(st) >= st["parallel"]:
                continue
            i = ids.index(r["id"])
            prev = os.path.join(RUNS, run, "work", "segments", f"{r['id']}.json")
            pm = json.load(open(prev)) if os.path.exists(prev) else {}
            rr["prev_review"] = json.dumps(pm.get("scores"), ensure_ascii=False) + "\nOpen problems: " + \
                "; ".join((pm.get("open_problems") or [])[:6])
            rr["status"] = "running"
            start_seg(show, S, i, redo=rr)
            if rr["status"] == "pending":            # launch failed; retried after retry_after
                rr.pop("run", None)
                rr["status"] = "requested"
                continue
            if rr["status"] == "failed":
                r["status"] = "failed"
                json.dump(r, open(f, "w"), indent=1)
                continue
            r["status"] = "running"
            r["run"] = rr["run"]
            json.dump(r, open(f, "w"), indent=1)
        elif rr.get("status") == "running":
            res = watch_run(show, rr)
            if res:
                i = ids.index(r["id"])
                dest = os.path.join(RUNS, run, "work", "segments")
                old = os.path.join(dest, f"{r['id']}.mp4")
                if os.path.exists(old):
                    shutil.move(old, os.path.join(dest, f"{r['id']}.before-redo{rr['n']}.mp4"))
                ok = harvest_seg(show, S, i, rr, res, dest)
                if not ok and os.path.exists(os.path.join(dest, f"{r['id']}.before-redo{rr['n']}.mp4")):
                    shutil.move(os.path.join(dest, f"{r['id']}.before-redo{rr['n']}.mp4"), old)
                rr["status"] = r["status"] = "done" if ok else "failed"
                r["result"] = res
                json.dump(r, open(f, "w"), indent=1)
                show.log(f"redo {r['id']}: {r['status']} ({res})")


def pause_edit_clock(show, dt):
    """the editor waits for remakes it asked for: move its deadline (inner-oc.sh follows .film/start live)"""
    st = show.st
    cap = st["edit_hours"] * 3600                # never more than one extra edit budget in all
    add = min(dt, cap - st["edit"].get("paused_s", 0))
    if add <= 0:
        return
    sf = os.path.join(RUNS, st["edit"]["run"], "work", ".film", "start")
    try:
        t = float(open(sf).read())
    except Exception:
        return
    open(sf, "w").write(f"{t + add:.0f}")
    st["edit"]["paused_s"] = st["edit"].get("paused_s", 0) + add


def running_segs(st):
    return sum(1 for r in st.get("segs", {}).values() if r.get("status") == "running")


# ---------------------------------------------------------------- the loop
def tick(show):
    st = show.st
    ph = st["phase"]
    if ph == "plan":
        if "plan" not in st:
            if not start_plan(show):
                st["phase"] = "failed"
            return
        res = watch_run(show, st["plan"])
        if not res:
            return
        chk = in_cont(st["plan"]["run"], "film show check", timeout=300).stdout
        try:
            ok = json.loads(chk).get("ok")
        except Exception:
            ok = False
        show.log(f"plan: {res}; show check {'ok' if ok else 'FAILED: ' + chk[:600]}")
        if not ok:
            st["phase"] = "failed"
            return
        harvest_plan(show)
        sh(["docker", "stop", f"film-{st['plan']['run']}"])
        st["phase"] = "segments"
        return
    S = json.load(open(os.path.join(show.dir, "plan", "segments.json")))
    if ph == "segments":
        segs = st["segs"]
        for i, s in enumerate(S["segments"]):
            rec = segs[s["id"]]
            if rec["status"] != "running":
                continue
            res = watch_run(show, rec)
            if not res:
                continue
            ok = harvest_seg(show, S, i, rec, res, os.path.join(show.dir, "segments"))
            if ok:
                rec["status"] = "done"
            elif rec["tries"] < 2:
                show.log(f"{s['id']}: no film ({res}); trying once more")
                remove_run(show, rec["run"])
                rec["status"] = "pending"
            else:
                rec["status"] = "failed"
                remove_run(show, rec["run"])
            rec["result"] = res
            show.save()
        for i, s in enumerate(S["segments"]):
            if running_segs(st) >= st["parallel"]:
                break
            if segs[s["id"]]["status"] == "pending" and seg_ready(show, S, i):
                start_seg(show, S, i)
                show.save()
        if all(r["status"] in ("done", "failed") for r in segs.values()):
            show.log(f"segments: {sum(r['status'] == 'done' for r in segs.values())} done, "
                     f"{sum(r['status'] == 'failed' for r in segs.values())} failed")
            st["phase"] = "edit"
        return
    if ph == "edit":
        if "edit" not in st:
            if not start_edit(show, S):
                st["phase"] = "failed"
            return
        check_redos(show, S)
        t = time.time()
        if any(x.get("status") == "running" for x in st.get("redos", {}).values()):
            pause_edit_clock(show, t - st["edit"].get("last_tick", t))
        st["edit"]["last_tick"] = t
        res = watch_run(show, st["edit"])
        if not res:
            return
        w = os.path.join(RUNS, st["edit"]["run"], "work")
        fd = os.path.join(show.dir, "final")
        os.makedirs(fd, exist_ok=True)
        for f in ("film.mp4", "notes.md", "edit.json"):
            if os.path.exists(os.path.join(w, f)):
                shutil.copy(os.path.join(w, f), fd)
        show.log(f"edit: {res}; final cut in {fd}")
        sh(["docker", "stop", f"film-{st['edit']['run']}"])
        st["phase"] = "done"


def loop(name):
    show = Show(name)
    open(os.path.join(show.dir, "orchestrator.pid"), "w").write(str(os.getpid()))
    show.log(f"orchestrator up (pid {os.getpid()}), phase {show.st['phase']}")
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    while not stop["now"] and show.st["phase"] not in ("done", "failed", "stopped"):
        try:
            tick(show)
        except Exception as e:
            import traceback
            show.log(f"tick error: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        show.save()
        for _ in range(30):
            if stop["now"]:
                break
            time.sleep(1)
    show.log(f"orchestrator exits, phase {show.st['phase']}")


def daemon(name):
    show = Show(name)
    lf = open(os.path.join(show.dir, "orchestrator.out"), "a")
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "_loop", name], stdout=lf, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)


def status(name):
    show = Show(name)
    st = show.st
    print(f"{name}: phase {st.get('phase')}, {st.get('seconds')} s, parallel {st.get('parallel')}, model {st.get('model')}")
    pid = open(os.path.join(show.dir, "orchestrator.pid")).read().strip() if os.path.exists(os.path.join(show.dir, "orchestrator.pid")) else ""
    alive = pid and os.path.exists(f"/proc/{pid}")
    print(f"orchestrator: {'running pid ' + pid if alive else 'not running'}")
    for k in ("plan", "edit"):
        if k in st:
            print(f"{k}: {st[k]['run']} started {time.strftime('%m-%d %H:%M', time.localtime(st[k]['started']))} -> {run_result(st[k]['run']) or 'running'}")
    segs = st.get("segs", {})
    if segs:
        from collections import Counter
        print("segments:", dict(Counter(r["status"] for r in segs.values())))
        for sid in st.get("order", []):
            r = segs[sid]
            if r["status"] in ("running", "failed"):
                print(f"  {sid}: {r['status']} {r.get('run', '')} {r.get('result', '')}")
        done = sorted(glob.glob(os.path.join(show.dir, "segments", "*.json")))
        sc = []
        for f in done:
            m = json.load(open(f))
            sc.append(f"{m['id']}:{((m.get('scores') or {}).get('film') or {}).get('overall')}"
                      f"/{(m.get('speech') or {}).get('found')}of{(m.get('speech') or {}).get('total')}")
        if sc:
            print("done (film critic / lines):", " ".join(sc))
    for k, r in (st.get("redos") or {}).items():
        print(f"redo {r['id']}: {r.get('status')} {r.get('run', '')}")
    print("--- last log lines")
    lp = os.path.join(show.dir, "orchestrator.log")
    if os.path.exists(lp):
        print("".join(open(lp).readlines()[-8:]), end="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("start"); s.add_argument("brief"); s.add_argument("-n", "--name", required=True)
    s.add_argument("--minutes", type=float, default=30); s.add_argument("--parallel", type=int, default=4)
    s.add_argument("--plan-hours", type=float, default=3); s.add_argument("--seg-hours", type=float, default=2)
    s.add_argument("--edit-hours", type=float, default=4); s.add_argument("--min-score", type=float, default=7)
    s.add_argument("--h3-pending", type=int, default=3); s.add_argument("--max-redos", type=int, default=6)
    s.add_argument("--dialogue", action="store_true", help="characters speak (lip-synced H3 dialogue); default: no conversations")
    s.add_argument("--model", default="openrouter/deepseek/deepseek-v4.1-flash-1214"); s.add_argument("--critic-model")
    for c in ("status", "resume", "stop", "_loop"):
        x = sp.add_parser(c); x.add_argument("name")
    a = ap.parse_args()
    if a.cmd == "start":
        show = Show(a.name)
        if os.path.exists(show.sp):
            sys.exit(f"show {a.name} exists: use resume")
        os.makedirs(show.dir, exist_ok=True)
        brief = os.path.join(show.dir, "brief.md")
        shutil.copy(a.brief, brief)
        show.st = {"phase": "plan", "brief": brief, "seconds": int(round(a.minutes * 60)), "parallel": a.parallel,
                   "plan_hours": a.plan_hours, "seg_hours": a.seg_hours, "edit_hours": a.edit_hours,
                   "min_score": a.min_score, "h3_pending": a.h3_pending, "max_redos": a.max_redos,
                   "model": a.model, "critic_model": a.critic_model or a.model, "dialogue": a.dialogue, "created": now()}
        show.save()
        daemon(a.name)
        print(f"show {a.name}: orchestrator started; long.py status {a.name}")
    elif a.cmd == "resume":
        show = Show(a.name)
        if show.st.get("phase") == "stopped":
            show.st["phase"] = show.st.get("phase_before_stop", "plan")
            show.save()
        daemon(a.name)
        print(f"show {a.name}: orchestrator resumed")
    elif a.cmd == "status":
        status(a.name)
    elif a.cmd == "stop":
        show = Show(a.name)
        pp = os.path.join(show.dir, "orchestrator.pid")
        if os.path.exists(pp):
            try:
                os.kill(int(open(pp).read()), signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(2)
        show = Show(a.name)
        show.st["phase_before_stop"] = show.st.get("phase")
        show.st["phase"] = "stopped"
        show.save()
        runs = [show.st.get(k, {}).get("run") for k in ("plan", "edit")] + \
               [r.get("run") for r in show.st.get("segs", {}).values() if r.get("status") == "running"] + \
               [r.get("run") for r in (show.st.get("redos") or {}).values() if r.get("status") == "running"]
        for r in filter(None, runs):
            sh(["docker", "stop", f"film-{r}"])
            print("stopped", r)
    elif a.cmd == "_loop":
        loop(a.name)


if __name__ == "__main__":
    main()
