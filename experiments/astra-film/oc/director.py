#!/usr/bin/env python3
"""director.py: a film made by ONE director agent that plans it, runs a crew per segment, steers the crews and edits
the result (the director-led harness, phase 1: compute stays on the H3 router and astra-media; see DESIGN-director.md).

  director.py start BRIEF -n NAME [--minutes 3] [--dialogue] [--hours 8] [--crew-hours 1.5] [--model PROVIDER/MODEL]
                    [--critic-model ...] [--min-score 7] [--seed-dir DIR]
  director.py status NAME          the board: director, crews, accepted segments, spend
  director.py stop NAME            stop the supervisor, the director and every crew (work is kept)
  director.py resume NAME          start the supervisor again (state is kept; stopped sandboxes are resumed)

--seed-dir: start from an existing plan (e.g. a finished long.py plan's work dir): the director then begins with the
screenplay, segments.json, bible and cast already in /work.

The supervisor is not an LLM: it carries out the director's requests (film crew start|send|stop|extend), keeps the board
(/work/show/board.json in the director's sandbox), wakes the director with events (/work/show/inbox.jsonl) and relays
the crews' questions. Every crew is a full film-oc.sh sandbox (FILM_MODE=segment) with the director's /work at /show
(read-only) and all crews at /crews (read-only); the director sees all crews at /crews.

Layout: ~/astra-oc/shows/NAME/{state.json, supervisor.log, director/ (its run dir; work/ = the show), crews/RUN/,
seed/, final/}.
"""
import argparse, glob, json, os, re, shutil, signal, subprocess, sys, time

OC = os.path.dirname(os.path.abspath(__file__))
LAUNCH = os.path.join(OC, "film-oc.sh")
SHOWS = os.path.join(OC, "shows")
TICK_S = 15
ESCALATE_S = 900          # an unread director message is delivered by interrupting the crew after this long
BOARD_REFRESH_S = 300     # crew film lengths and spend are refreshed this often


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


class Show:
    def __init__(self, name):
        self.name = name
        self.dir = os.path.join(SHOWS, name)
        self.sp = os.path.join(self.dir, "state.json")
        self.st = json.load(open(self.sp)) if os.path.exists(self.sp) else {}

    @property
    def dwork(self):
        return os.path.join(self.dir, "director", "work")

    @property
    def showdir(self):
        return os.path.join(self.dwork, "show")

    def crew_dir(self, run):
        return os.path.join(self.dir, "crews", run)

    def save(self):
        tmp = self.sp + ".tmp"
        json.dump(self.st, open(tmp, "w"), indent=1)
        os.replace(tmp, self.sp)

    def log(self, msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(os.path.join(self.dir, "supervisor.log"), "a") as f:
            f.write(line + "\n")

    def event(self, kind, text, seg=None, run=None):
        os.makedirs(self.showdir, exist_ok=True)
        with open(os.path.join(self.showdir, "inbox.jsonl"), "a") as f:
            f.write(json.dumps({"at": time.time(), "kind": kind, "seg": seg, "run": run, "text": text},
                               ensure_ascii=False) + "\n")
        self.log(f"event {seg or ''} {kind}: {text[:200]}")


# ---------------------------------------------------------------- sandboxes
def cont_state(run):
    r = sh(["docker", "inspect", "-f", "{{.State.Running}} {{.State.ExitCode}}", f"film-{run}"])
    if r.returncode:
        return None, None
    a, b = r.stdout.split()
    return a == "true", int(b)


def run_result(rundir):
    """complete | gave up | error:<msg> | None (still going), from the newest agent log of a run dir"""
    logs = sorted(glob.glob(os.path.join(rundir, "logs", "agent*.jsonl")), key=os.path.getmtime)
    if not logs:
        return None
    ex = logs[-1][:-len(".jsonl")] + ".exit"
    if not os.path.exists(ex):
        return None
    txt = open(logs[-1], errors="replace").read()
    if '"gate":"complete"' in txt:
        return "complete"
    if '"gate":"gave up"' in txt:
        return "gave up"
    errs = re.findall(r'"error":"([^"]*)"', txt)
    return "error:" + (errs[-1] if errs else open(ex).read().strip())


def in_cont(run, script, timeout=600):
    return sh(["docker", "exec", f"film-{run}", "bash", "-c", "export PATH=/harness/bin:$PATH; " + script], timeout=timeout)


def launch(show, run, rundir, story, secs, hours, addons, env, extra_args=()):
    e = dict(os.environ, **{k: str(v) for k, v in env.items()}, FILM_RUN_DIR=rundir)
    args = ["bash", LAUNCH, story, "-n", run, "-s", str(secs), "-H", str(hours), "-L", "none",
            "-m", show.st["model"], "-C", show.st["critic_model"], *extra_args]
    for x in addons:
        args += ["-x", x]
    with open(os.path.join(show.dir, "launch.log"), "a") as f:
        f.write(f"{now()} {' '.join(args)}\n")
        p = subprocess.run(args, env=e, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=900)
    return p.returncode == 0


def resume_run(show, run, rundir, note):
    e = dict(os.environ, FILM_NOTE=note, FILM_RUN_DIR=rundir)
    with open(os.path.join(show.dir, "launch.log"), "a") as f:
        f.write(f"{now()} resume {run}\n")
        p = subprocess.run(["bash", LAUNCH, "-n", run, "-c"], env=e, stdout=f, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, timeout=900)
    return p.returncode == 0


def spend(rundir):
    usd, tok = 0.0, 0
    for f in glob.glob(os.path.join(rundir, "logs", "agent*.jsonl")):
        for l in open(f, errors="replace"):
            if '"step_finish"' not in l:
                continue
            try:
                p = json.loads(l).get("part") or {}
            except Exception:
                continue
            usd += p.get("cost") or 0
            t = p.get("tokens") or {}
            tok += (t.get("input") or 0) + (t.get("output") or 0) + (t.get("reasoning") or 0) + \
                   ((t.get("cache") or {}).get("read") or 0)
    return round(usd, 3), tok


# ---------------------------------------------------------------- prompts
DIRECTOR_PROMPT = (
    "You are the director of a film ({minutes:g} minutes, {secs} s){dlg}. You are responsible for the whole film: the "
    "plan, the crews that shoot its segments, how they fit together, and the final edit. Your playbook is AGENTS.md "
    "(in your instructions, also at /harness/AGENTS.md): read its last section, 'The director', first; it says how "
    "the show and edit sections above it apply to you. The brief is /work/story.md. You have {hours:g} hours in all. "
    "Look at images with your read tool. Work autonomously until film gate --check reports the film complete; do not "
    "ask questions. Never run heavy compute on the sandbox CPUs (AGENTS.md, hard rule): it goes to GPUs.")

CREW_PROMPT = (
    "You are a filmmaker in a crew of a film directed by another agent, the director. Your playbook is AGENTS.md (in "
    "your instructions, also at /harness/AGENTS.md): its last two sections, 'One segment of a long film' and 'Working "
    "for the director', override the rest where they differ. Your segment's brief is /work/story.md, its lines are in "
    "/work/script.json, the film's cast sheets are in /work/cast and its bible in /work/bible. Make /work/film.mp4 "
    "({secs} s) and /work/notes.md. You have {hours:g} hours: a first complete film.mp4 by about 40% of that, then "
    "improve it. Look at images with your read tool. Work autonomously until film gate --check reports it complete. "
    "Never run heavy compute on the sandbox CPUs (AGENTS.md, hard rule): it goes to GPUs.")


def crew_brief(show, S, i, note="", handoff=False, from_run=None):
    segs = S["segments"]
    s = segs[i]
    prev = segs[i - 1] if i > 0 else None
    nxt = segs[i + 1] if i + 1 < len(segs) else None
    brief = open(os.path.join(show.dwork, "story.md")).read()
    a_in = s.get("anchor_in")
    a_out = nxt.get("anchor_in") if nxt and nxt.get("continues_from") == s["id"] else None
    L = [f"# {S.get('title', 'The film')}: segment {s['id']} of {len(segs)} ({s['seconds']} s)", "",
         "## The film (the brief every crew got)", brief.strip(), "",
         "## Where your segment sits",
         f"- Act {s.get('act')}, scene {s.get('scene')}; place `{s.get('place')}`, {s.get('time', '')}.",
         f"- Before it ({prev['id']}): {prev.get('summary')} It ends: {prev.get('end_state')}" if prev else "- It opens the film.",
         f"- After it ({nxt['id']}): {nxt.get('summary')} It starts: {nxt.get('start_state')}" if nxt else "- It ends the film.",
         f"- The director joins it to the one before with: {s.get('transition_in') or 'cut'}.", ""]
    if a_in:
        L += [f"**First frame (anchor):** your segment continues {s.get('continues_from')} without a jump. Both crews "
              f"work at the same time, joined by the anchor frame `/work/anchors/{os.path.basename(a_in)}` (spec next "
              f"to it as .md if there is one). Your FIRST shot starts from it: FL2VA `--first` with it, same people in "
              f"the same places, same light. Check: `film anchor check /work/film.mp4 --frame /work/anchors/"
              f"{os.path.basename(a_in)} --start`.", ""]
    elif handoff:
        L += ["**Handoff:** your segment continues directly from the one before, which is finished: /work/handoff/ "
              "has its last frames and sound (see 'Handoff' in your playbook).", ""]
    if a_out:
        L += [f"**Last frame (anchor):** the next segment ({nxt['id']}) continues from yours and starts from the anchor "
              f"`/work/anchors/{os.path.basename(a_out)}` while you work. Your LAST shot must end on it: make it with "
              f"FL2VA `--last /work/anchors/{os.path.basename(a_out)}` (and a `--first` that fits your previous shot), "
              f"so the last frame of /work/film.mp4 is that picture. Check: `film anchor check /work/film.mp4 --frame "
              f"/work/anchors/{os.path.basename(a_out)} --end`.", ""]
    L += ["## Your segment", s.get("summary", ""), "", "Beats:", *[f"- {b}" for b in s.get("beats", [])], "",
          f"Cast: {', '.join(s.get('cast', []))} (cast sheets in /work/cast/<id>, voices in /work/bible/voices.md"
          + (", reference voices in /work/bible/voices/<id>.wav: every line is checked against them, film voice check)."
             if show.st.get("dialogue") else ")."),
          f"Start state (first frame): {s.get('start_state')}", f"End state (last frame): {s.get('end_state')}",
          f"Sound: {s.get('sound') or 'see bible/sound.md'}", f"VFX: {'yes' if s.get('vfx') else 'no'}"]
    if s.get("notes"):
        L += [f"Notes from the director's plan: {s['notes']}"]
    if os.path.isdir(os.path.join(show.dwork, "sets")):
        L += ["", "Locked sets: /work/sets/<place>/ has the director's plates (start your first frames from them) and "
              "rules.md (what must and must not be seen there); every take is held to them."]
    L += ["", "## Dialogue (exactly as it must be heard; also in /work/script.json)"]
    L += [f"- {l['speaker'].upper()}{' (off-screen)' if l.get('offscreen') else ''}: {l['text']}" for l in s.get("lines", [])] or ["- (none)"]
    L += ["", "The full screenplay is in /work/bible/screenplay.md for context; make only your segment."]
    if from_run:
        L += ["", "## Earlier work on this segment",
              f"An earlier crew ({from_run}) worked on this segment. Its takes (voice-fixed ones end in _v), prompts and "
              f"notes are in /work/prev_try, its whole work dir at /crews/{from_run}/work (read-only): review them and "
              f"reuse the good takes instead of re-making them."]
    if note:
        L += ["", "## From the director", note.strip()]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- the director
def start_director(show, seed_dir=None):
    st = show.st
    run = f"{show.name}-dir"
    rundir = os.path.join(show.dir, "director")
    os.makedirs(os.path.join(show.dir, "crews"), exist_ok=True)
    env = {"FILM_MODE": "director", "FILM_DIALOGUE": "1" if st.get("dialogue") else "0", "FILM_H3_MAX_PENDING": "4",
           "FILM_EXTRA_ENV": f"FILM_SEG_MIN=30 FILM_SEG_MAX=60 FILM_CREW_HOURS={st['crew_hours']}",
           "FILM_EXTRA_MOUNTS": f"-v {os.path.join(show.dir, 'crews')}:/crews:ro",
           "FILM_PROMPT": DIRECTOR_PROMPT.format(minutes=st["seconds"] / 60, secs=st["seconds"], hours=st["hours"],
                                                 dlg=" with dialogue" if st.get("dialogue") else " without dialogue")}
    if seed_dir:
        env["FILM_SEED_DIR"] = seed_dir
    ok = launch(show, run, rundir, st["brief"], st["seconds"], st["hours"], ["h3", "show", "edit", "director"], env,
                ["-q", str(st["min_score"]), "-S", str(st["min_score"]), "-w", "30", "-D", "30", "-r", "400"])
    st["director"] = {"run": run, "dir": rundir, "started": time.time(), "resumes": 0}
    show.log(f"director: {'started' if ok else 'FAILED to start'} {run}")
    return ok


# ---------------------------------------------------------------- crews
def _segs(show):
    return json.load(open(os.path.join(show.dwork, "segments.json")))


def _new_run(show, sid):
    n = sum(1 for c in show.st["crews"].values() if c["id"] == sid)
    return f"{show.name}-{sid}" + ("" if n == 0 else chr(ord("a") + n))


def start_crew(show, req):
    S = _segs(show)
    ids = [s["id"] for s in S["segments"]]
    sid = req["seg"]
    if sid not in ids:
        return {"ok": False, "error": f"no segment {sid}"}
    if any(c["id"] == sid and c["state"] in ("starting", "running") for c in show.st["crews"].values()):
        return {"ok": False, "error": f"a crew is already working on {sid}"}
    i = ids.index(sid)
    s = S["segments"][i]
    run = _new_run(show, sid)
    rundir = show.crew_dir(run)
    seed = os.path.join(show.dir, "seed", run)
    shutil.rmtree(seed, ignore_errors=True)
    os.makedirs(seed)
    w = show.dwork
    shutil.copytree(os.path.join(w, "cast"), os.path.join(seed, "cast"))
    shutil.copytree(os.path.join(w, "bible"), os.path.join(seed, "bible"))
    if os.path.exists(os.path.join(w, "screenplay.md")):
        shutil.copy(os.path.join(w, "screenplay.md"), os.path.join(seed, "bible", "screenplay.md"))
    if os.path.isdir(os.path.join(w, "refs")):
        shutil.copytree(os.path.join(w, "refs"), os.path.join(seed, "bible", "refs"), dirs_exist_ok=True)
    for d in ("sets", "anchors"):
        if os.path.isdir(os.path.join(w, d)):
            shutil.copytree(os.path.join(w, d), os.path.join(seed, d))
    json.dump({"segment": sid, "cast": s.get("cast", []), "lines": s.get("lines", [])},
              open(os.path.join(seed, "script.json"), "w"), indent=1)
    if req.get("handoff") and os.path.isdir(os.path.join(w, req["handoff"])):
        shutil.copytree(os.path.join(w, req["handoff"]), os.path.join(seed, "handoff"))
    fr = req.get("from_run")
    if fr and os.path.isdir(os.path.join(show.crew_dir(fr), "work")):
        fw = os.path.join(show.crew_dir(fr), "work")
        os.makedirs(os.path.join(seed, "prev_try"))
        for sub in ("takes", "prompts"):
            if os.path.isdir(os.path.join(fw, sub)):
                shutil.copytree(os.path.join(fw, sub), os.path.join(seed, "prev_try", sub),
                                ignore=shutil.ignore_patterns("parts"))
        for f in ("notes.md",):
            if os.path.exists(os.path.join(fw, f)):
                shutil.copy(os.path.join(fw, f), os.path.join(seed, "prev_try"))
    story = os.path.join(seed, "story.md")
    open(story, "w").write(crew_brief(show, S, i, req.get("note", ""), bool(req.get("handoff")), fr))
    hours = float(req.get("hours") or show.st["crew_hours"])
    m = str(show.st["min_score"])
    env = {"FILM_MODE": "segment", "FILM_DIALOGUE": "1" if show.st.get("dialogue") else "0", "FILM_H3_MAX_PENDING": "3",
           "FILM_SEED_DIR": seed, "FILM_PROMPT": CREW_PROMPT.format(secs=s["seconds"], hours=hours),
           "FILM_EXTRA_MOUNTS": f"-v {show.dwork}:/show:ro -v {os.path.join(show.dir, 'crews')}:/crews:ro"}
    show.st["crews"][run] = {"id": sid, "run": run, "dir": rundir, "state": "starting", "hours": hours,
                             "requested": time.time(), "from_run": fr}
    show.save()
    ok = launch(show, run, rundir, story, s["seconds"], hours, ["h3", "photoreal", "segment", "crew"], env,
                ["-q", m, "-S", m, "-M", m, "-P", m, "-O", m, "-V", m if s.get("vfx") else "0", "-w", "20", "-r", "6",
                 "-D", "8"])
    shutil.rmtree(seed, ignore_errors=True)
    c = show.st["crews"][run]
    if not ok:
        c["state"] = "failed"
        c["result"] = "error:launch failed"
        show.log(f"{sid}: FAILED to start {run}")
        return {"ok": False, "run": run, "error": "the sandbox did not start (see launch.log); try again in a few minutes"}
    c.update(state="running", started=time.time(), resumes=0)
    show.log(f"{sid}: started {run} ({hours:g} h)" + (f" from {fr}" if fr else ""))
    return {"ok": True, "run": run, "hours": hours,
            "note": f"{run} is working; you will be woken when it finishes or asks something"}


def _start_file(c):
    return os.path.join(c["dir"], "work", ".film", "start")


def deadline(c):
    try:
        return float(open(_start_file(c)).read()) + c["hours"] * 3600
    except Exception:
        return None


def send_crew(show, req):
    run = req["run"]
    c = show.st["crews"].get(run)
    if not c:
        return {"ok": False, "error": f"no crew {run}"}
    inbox = os.path.join(c["dir"], "work", ".film", "inbox.jsonl")
    os.makedirs(os.path.dirname(inbox), exist_ok=True)
    with open(inbox, "a") as f:
        f.write(json.dumps({"at": time.time(), "text": req["text"]}, ensure_ascii=False) + "\n")
    if c["state"] in ("ended", "stopped", "failed"):
        more = float(req.get("hours") or 0.5)
        sf = _start_file(c)
        start = time.time() - c["hours"] * 3600 + more * 3600
        open(sf, "w").write(str(int(start)))
        try:
            os.remove(os.path.join(c["dir"], "work", ".film", "delivered"))
        except FileNotFoundError:
            pass
        ok = resume_run(show, run, c["dir"], "The director sent you a message (it comes first below) and gave you "
                        f"{more:g} more hours.")
        if ok:
            c.update(state="running", result=None, resumed_at=time.time(), gate=None, warned80=False)
            show.log(f"{c['id']}: resumed {run} for a message ({more:g} h)")
            return {"ok": True, "delivered": "resumed the finished crew with your message", "hours": more}
        return {"ok": False, "error": "could not resume the crew (see launch.log)"}
    if req.get("now"):
        interrupt(c)
        return {"ok": True, "delivered": "interrupted the crew's current step; it reads your message now"}
    c["msg_pending_since"] = c.get("msg_pending_since") or time.time()
    return {"ok": True, "delivered": "queued: the crew sees it after its next film command (within minutes; if it is "
            "not read in 15 minutes, its current step is interrupted)"}


def interrupt(c):
    open(os.path.join(c["dir"], "work", ".film", "msg-interrupt"), "w").close()
    in_cont(c["run"], "kill -INT $(cat /work/.film/agent.pid) 2>/dev/null; true", timeout=60)
    c.pop("msg_pending_since", None)


def unread(c):
    inbox = os.path.join(c["dir"], "work", ".film", "inbox.jsonl")
    try:
        n = sum(1 for l in open(inbox) if l.strip())
    except FileNotFoundError:
        return 0
    try:
        r = int(open(inbox + ".read").read().strip() or 0)
    except Exception:
        r = 0
    return n - r


def extend_crew(show, req):
    c = show.st["crews"].get(req["run"])
    if not c or c["state"] not in ("starting", "running"):
        return {"ok": False, "error": "no such running crew"}
    sf = _start_file(c)
    start = float(open(sf).read()) + float(req["hours"]) * 3600
    open(sf, "w").write(str(int(start)))
    c["warned80"] = False
    return {"ok": True, "deadline": time.strftime("%H:%M", time.localtime(deadline(c)))}


def stop_crew(show, req):
    c = show.st["crews"].get(req["run"])
    if not c:
        return {"ok": False, "error": "no such crew"}
    sh(["docker", "stop", "-t", "20", f"film-{c['run']}"])
    c["state"] = "stopped"
    c["result"] = c.get("result") or "stopped by the director"
    c["ended"] = time.time()
    finish_crew(show, c, check=False)
    return {"ok": True, "stopped": c["run"], "note": "its files stay in /crews/" + c["run"] + "/work; film segment "
            "accept can take its current film.mp4"}


def finish_crew(show, c, check=True):
    """after a crew's agent loop ends: run its gate on the current film, note length and problems"""
    w = os.path.join(c["dir"], "work")
    film = os.path.join(w, "film.mp4")
    g = {}
    if check and os.path.exists(film):
        r = in_cont(c["run"], "cd /work && H=$(sha256sum film.mp4 | cut -c1-16); "
                    "[ -f review/speechmatch-${H:0:8}.json ] || film speech film.mp4 > /dev/null 2>&1; "
                    "G=$(film gate --check 2>/dev/null); echo \"$H\"; echo \"$G\"", timeout=900)
        lines = r.stdout.split("\n", 1)
        try:
            g = json.loads(lines[1])
            g = {"complete": g.get("complete"), "problems": g.get("problems"), "film_sha": lines[0].strip()}
        except Exception:
            g = {"complete": False, "problems": ["the gate could not be run: " + (r.stderr or r.stdout)[-200:]]}
    c["gate"] = g or c.get("gate")
    refresh_crew(c, force=True)


def refresh_crew(c, force=False):
    if not force and time.time() - c.get("refreshed", 0) < BOARD_REFRESH_S:
        return
    c["refreshed"] = time.time()
    w = os.path.join(c["dir"], "work")
    c["takes"] = len(glob.glob(os.path.join(w, "takes", "*.mp4")))
    c["llm_usd"], c["tokens"] = spend(c["dir"])
    if os.path.exists(os.path.join(w, "film.mp4")) and cont_state(c["run"])[0]:
        r = in_cont(c["run"], "film probe /work/film.mp4", timeout=120)
        try:
            c["film_s"] = round(float(json.loads(r.stdout)["duration"]), 2)
        except Exception:
            pass


def relay_outbox(show, c):
    ob = os.path.join(c["dir"], "work", ".film", "outbox.jsonl")
    if not os.path.exists(ob):
        return
    recs = [json.loads(l) for l in open(ob) if l.strip()]
    n = c.get("outbox_seen", 0)
    for r in recs[n:]:
        show.event("question" if r.get("kind") == "ask" else "note", r.get("text", ""), c["id"], c["run"])
    c["outbox_seen"] = len(recs)


def write_board(show):
    b = {"updated": time.time(), "director": show.st.get("director", {}).get("run"), "crews": {}, "segments": {}}
    for run, c in show.st["crews"].items():
        dl = deadline(c)
        b["crews"][run] = {k: c.get(k) for k in ("id", "run", "state", "result", "started", "hours", "film_s", "takes",
                                                 "gate", "llm_usd", "tokens", "from_run")}
        b["crews"][run]["deadline"] = dl
        b["crews"][run]["elapsed_h"] = round((time.time() - c["started"]) / 3600, 2) if c.get("started") else None
        b["crews"][run]["unread"] = unread(c)
    try:
        for s in _segs(show)["segments"]:
            b["segments"][s["id"]] = {"crews": [r for r, c in show.st["crews"].items() if c["id"] == s["id"]],
                                      "accepted": os.path.exists(os.path.join(show.dwork, "segments", s["id"] + ".mp4"))}
    except Exception:
        pass
    os.makedirs(show.showdir, exist_ok=True)
    tmp = os.path.join(show.showdir, ".board.json")
    json.dump(b, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(show.showdir, "board.json"))


def handle_requests(show):
    rq = os.path.join(show.showdir, "requests")
    rs = os.path.join(show.showdir, "responses")
    os.makedirs(rs, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(rq, "*.json"))):
        rid = os.path.basename(f)[:-5]
        if os.path.exists(os.path.join(rs, rid + ".json")):
            continue
        try:
            req = json.load(open(f))
        except Exception:
            continue
        k = req.get("kind")
        try:
            res = {"start": start_crew, "send": send_crew, "stop": stop_crew, "extend": extend_crew}[k](show, req)
        except Exception as e:
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        show.log(f"request {k} {req.get('seg') or req.get('run')}: {json.dumps(res)[:240]}")
        show.save()
        tmp = os.path.join(rs, f".{rid}.json")
        json.dump(res, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(rs, rid + ".json"))


def watch_crews(show):
    for run, c in show.st["crews"].items():
        if c["state"] != "running":
            continue
        relay_outbox(show, c)
        refresh_crew(c)
        res = run_result(c["dir"])
        if killed(run, res) and c.get("resumes", 0) < 5:
            c["resumes"] = c.get("resumes", 0) + 1
            show.log(f"{run}: sandbox was killed: resume {c['resumes']}")
            resume_run(show, run, c["dir"], "Your sandbox was killed (a Docker restart, nothing you did); "
                       "files being written then may be incomplete: check them before use.")
            continue
        if res is None:
            running, code = cont_state(run)
            if running is False:
                res = f"error:sandbox exited with {code}"
            elif running is None:
                res = "error:sandbox missing"
        if res is None:
            dl = deadline(c)
            if dl and not c.get("warned80") and time.time() > dl - 0.2 * c["hours"] * 3600:
                c["warned80"] = True
                show.event("time", f"{run} has used 80% of its {c['hours']:g} h (deadline "
                           f"{time.strftime('%H:%M', time.localtime(dl))}); film {c.get('film_s')} s so far, "
                           f"{c.get('takes')} takes", c["id"], run)
            if c.get("msg_pending_since") and unread(c) and time.time() - c["msg_pending_since"] > ESCALATE_S:
                show.log(f"{run}: message unread for {ESCALATE_S // 60} min: interrupting")
                interrupt(c)
            elif c.get("msg_pending_since") and not unread(c):
                c.pop("msg_pending_since", None)
            continue
        c["state"] = "ended"
        c["result"] = res
        c["ended"] = time.time()
        finish_crew(show, c)
        relay_outbox(show, c)
        g = c.get("gate") or {}
        hrs = (c["ended"] - c["started"]) / 3600
        show.event("finished", f"{run} finished ({res}) after {hrs:.2f} h: film.mp4 {c.get('film_s')} s, "
                   f"{c.get('takes')} takes, crew gate {'complete' if g.get('complete') else 'NOT complete: ' + '; '.join((g.get('problems') or [])[:4])[:600]}. "
                   f"Watch /crews/{run}/work/film.mp4, then film segment accept {c['id']} (or send it back / start "
                   f"another crew)", c["id"], run)


def killed(run, res):
    """the sandbox was killed under the agent (Docker restart, OOM): resume it rather than count it as finished"""
    if res and not res.startswith("error"):
        return False
    running, code = cont_state(run)
    return running is False and code in (137, 143)


def watch_director(show):
    d = show.st["director"]
    res = run_result(d["dir"])
    if killed(d["run"], res):
        if d.get("resumes", 0) < 5:
            d["resumes"] = d.get("resumes", 0) + 1
            show.log(f"director sandbox was killed: resume {d['resumes']}")
            resume_run(show, d["run"], d["dir"], "Your sandbox was killed (a Docker restart, nothing you did); your "
                       "crews kept working. Check film crew status and film director events.")
            return None
    return res


def finish_show(show, res):
    fd = os.path.join(show.dir, "final")
    os.makedirs(fd, exist_ok=True)
    for f in ("film.mp4", "edit.json", "notes.md"):
        p = os.path.join(show.dwork, f)
        if os.path.exists(p):
            shutil.copy(p, fd)
    for run, c in show.st["crews"].items():
        if c["state"] in ("starting", "running"):
            sh(["docker", "stop", "-t", "20", f"film-{run}"])
            c["state"] = "stopped"
    show.st["phase"] = "done"
    show.st["result"] = res
    show.log(f"director finished ({res}); final cut in {fd}")


def tick(show):
    if show.st.get("phase") != "running":
        return
    handle_requests(show)
    watch_crews(show)
    write_board(show)
    res = watch_director(show)
    if res:
        finish_show(show, res)


def loop(name):
    show = Show(name)
    open(os.path.join(show.dir, "supervisor.pid"), "w").write(str(os.getpid()))
    show.log(f"supervisor up (pid {os.getpid()})")
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    while not stop["now"] and show.st.get("phase") == "running":
        try:
            tick(show)
        except Exception as e:
            import traceback
            show.log(f"tick error: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        show.save()
        for _ in range(TICK_S):
            if stop["now"]:
                break
            time.sleep(1)
    show.log(f"supervisor exits, phase {show.st.get('phase')}")


def daemon(name):
    show = Show(name)
    lf = open(os.path.join(show.dir, "supervisor.out"), "a")
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "_loop", name], stdout=lf, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)


def status(name):
    show = Show(name)
    st = show.st
    pid = open(os.path.join(show.dir, "supervisor.pid")).read().strip() if os.path.exists(os.path.join(show.dir, "supervisor.pid")) else "?"
    alive = pid.isdigit() and os.path.exists(f"/proc/{pid}")
    print(f"{name}: phase {st.get('phase')}, {st.get('seconds')} s, model {st.get('model')}; supervisor "
          f"{'running pid ' + pid if alive else 'not running'}")
    d = st.get("director") or {}
    du, dt = spend(d.get("dir", "")) if d else (0, 0)
    print(f"director: {d.get('run')} started {time.strftime('%m-%d %H:%M', time.localtime(d.get('started', 0)))}, "
          f"${du} ({dt / 1e6:.1f} M tokens)")
    tot = du
    for run, c in sorted(st.get("crews", {}).items(), key=lambda kv: kv[1].get("requested", 0)):
        g = c.get("gate") or {}
        tot += c.get("llm_usd") or 0
        print(f"  {c['id']} {run}: {c['state']}{' / ' + c['result'] if c.get('result') else ''}, film {c.get('film_s')} s, "
              f"{c.get('takes')} takes, gate {'complete' if g.get('complete') else ('open' if g else '-')}, "
              f"${c.get('llm_usd')}")
    acc = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(show.dwork, "segments", "*.mp4")))
    print(f"accepted: {', '.join(acc) or 'none'}; LLM spend so far ${tot:.2f}")
    lp = os.path.join(show.dir, "supervisor.log")
    if os.path.exists(lp):
        print("--- last log lines")
        print("".join(open(lp).readlines()[-8:]), end="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("start"); s.add_argument("brief"); s.add_argument("-n", "--name", required=True)
    s.add_argument("--minutes", type=float, default=3); s.add_argument("--dialogue", action="store_true")
    s.add_argument("--hours", type=float, default=8); s.add_argument("--crew-hours", type=float, default=1.5)
    s.add_argument("--model", default="openrouter/deepseek/deepseek-v4.1-flash-1214"); s.add_argument("--critic-model")
    s.add_argument("--min-score", type=int, default=7); s.add_argument("--seed-dir")
    for c in ("status", "stop", "resume", "_loop"):
        x = sp.add_parser(c); x.add_argument("name")
    a = ap.parse_args()
    if a.cmd == "start":
        show = Show(a.name)
        if os.path.exists(show.dir):
            sys.exit(f"show {a.name} exists")
        os.makedirs(show.dir)
        shutil.copy(a.brief, os.path.join(show.dir, "brief.md"))
        show.st = {"name": a.name, "brief": os.path.join(show.dir, "brief.md"), "seconds": int(a.minutes * 60),
                   "dialogue": a.dialogue, "hours": a.hours, "crew_hours": a.crew_hours, "model": a.model,
                   "critic_model": a.critic_model or a.model, "min_score": a.min_score, "created": now(),
                   "phase": "running", "crews": {}}
        show.save()
        if not start_director(show, a.seed_dir):
            show.st["phase"] = "failed"
            show.save()
            sys.exit("the director's sandbox did not start: see launch.log")
        show.save()
        daemon(a.name)
        print(f"show {a.name}: director started, supervisor running; status: director.py status {a.name}")
    elif a.cmd == "status":
        status(a.name)
    elif a.cmd == "resume":
        show = Show(a.name)
        if show.st.get("phase") == "stopped":
            show.st["phase"] = "running"
            d = show.st["director"]
            if run_result(d["dir"]) != "complete" and not cont_state(d["run"])[0]:
                resume_run(show, d["run"], d["dir"], "The show was paused by the operator and is running again. "
                           "Check film crew status and film director events.")
            for run, c in show.st["crews"].items():
                if c["state"] == "paused":
                    if resume_run(show, run, c["dir"], "The show was paused by the operator (nothing you did) and "
                                  "runs again. Check what is in /work and which jobs finished, then continue."):
                        c["state"] = "running"
            show.save()
        daemon(a.name)
        print(f"show {a.name}: supervisor resumed")
    elif a.cmd == "stop":
        show = Show(a.name)
        pp = os.path.join(show.dir, "supervisor.pid")
        if os.path.exists(pp):
            try:
                os.kill(int(open(pp).read()), signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(3)
        show = Show(a.name)
        show.st["phase"] = "stopped"
        d = show.st.get("director") or {}
        if d:
            sh(["docker", "stop", "-t", "20", f"film-{d['run']}"])
            print("stopped", d["run"])
        for run, c in show.st["crews"].items():
            if c["state"] in ("starting", "running"):
                sh(["docker", "stop", "-t", "20", f"film-{run}"])
                c["state"] = "paused"
                print("stopped", run)
        show.save()
    elif a.cmd == "_loop":
        loop(a.name)


if __name__ == "__main__":
    main()
