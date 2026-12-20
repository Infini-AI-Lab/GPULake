"""Director shows: the director's crew commands, messages between the director and its crews, segment acceptance,
anchor checks and the director-mode gate.

The director runs in its own sandbox (FILM_MODE=director, /work = the show). Each crew runs in its own sandbox
(FILM_MODE=segment, /work = its segment) with the director's /work mounted read-only at /show and all crews' run dirs
at /crews. The host supervisor (~/astra-oc/director.py) carries requests out (start, send, stop, extend), writes
/work/show/board.json and appends events to /work/show/inbox.jsonl; messages for a crew go to its
/work/.film/inbox.jsonl, and a crew's questions to its /work/.film/outbox.jsonl.
"""
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time

SHOW = "/work/show"
CREWS = "/crews"
MODE = os.environ.get("FILM_MODE", "film")


# ---------------------------------------------------------------- small helpers
def _jl(path):
    out = []
    try:
        for l in open(path):
            l = l.strip()
            if l:
                try:
                    out.append(json.loads(l))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return out


def _append(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _unread(path):
    """records of a .jsonl mailbox not yet marked read (the count read is kept next to it)"""
    recs = _jl(path)
    try:
        n = int(open(path + ".read").read().strip() or 0)
    except Exception:
        n = 0
    return recs[n:], len(recs)


def _mark_read(path, n):
    with open(path + ".read", "w") as f:
        f.write(str(n))


def board():
    try:
        return json.load(open(os.path.join(SHOW, "board.json")))
    except Exception:
        return {"crews": {}, "segments": {}}


def _segments():
    try:
        return json.load(open("/work/segments.json")).get("segments", [])
    except Exception:
        return []


def _seg(sid):
    return next((s for s in _segments() if s.get("id") == sid), None)


def _hm(ts):
    return time.strftime("%H:%M", time.localtime(ts)) if ts else "--:--"


# ---------------------------------------------------------------- notices printed after every film command
def notice():
    """Crews: unread director messages are shown after every film command until `film inbox` marks them read.
    Director: a one-line count of unread events."""
    try:
        if MODE == "segment":
            new, _ = _unread("/work/.film/inbox.jsonl")
            if new:
                txt = "\n".join(f"[{_hm(m.get('at'))}] {m.get('text')}" for m in new)
                print(f"\n=== {len(new)} MESSAGE(S) FROM THE DIRECTOR (act on them, then run `film inbox` to mark them "
                      f"read) ===\n{txt}\n===", file=sys.stderr)
        elif MODE == "director":
            new, _ = _unread(os.path.join(SHOW, "inbox.jsonl"))
            if new:
                heads = "; ".join(f"{e.get('seg') or ''} {e.get('kind')}" for e in new[-5:])
                print(f"\n=== {len(new)} new event(s) from your crews ({heads}): read them with `film director events` "
                      f"===", file=sys.stderr)
    except Exception:
        pass


# ---------------------------------------------------------------- crew side
def cmd_inbox(a, H):
    path = "/work/.film/inbox.jsonl"
    new, n = _unread(path)
    if a.take:                        # the agent loop hands unread messages to the next turn
        if new:
            print("Messages from the director (they come before anything else below):\n" +
                  "\n".join(f"- [{_hm(m.get('at'))}] {m.get('text')}" for m in new))
        _mark_read(path, n)
        return
    _mark_read(path, n)
    H["out"]({"unread": [{"at": _hm(m.get("at")), "text": m.get("text")} for m in new],
              "all": len(_jl(path)),
              "note": "messages from the director; they are now marked read. Ask with film ask director \"...\""})


def cmd_ask(a, H):
    if MODE != "segment":
        H["die"]("film ask/note are for crews (segment mode)")
    if a.to != "director":
        H["die"]("you can only write to the director (film ask director \"...\")")
    if len(a.text.strip()) < 10:
        H["die"]("say what you need in a sentence")
    _append("/work/.film/outbox.jsonl", {"at": time.time(), "kind": a.kind, "text": a.text.strip()})
    H["out"]({"sent": a.kind, "note": "the director gets it within a minute; answers come as director messages after "
              "your film commands. Do not wait idle: carry on with your best judgement meanwhile."})


# ---------------------------------------------------------------- director side: requests to the supervisor
def _request(kind, payload, wait_s, H):
    os.makedirs(os.path.join(SHOW, "requests"), exist_ok=True)
    os.makedirs(os.path.join(SHOW, "responses"), exist_ok=True)
    rid = time.strftime("%Y%m%d-%H%M%S") + f"-{random.randrange(10**6):06d}"
    tmp = os.path.join(SHOW, "requests", f".{rid}.json")
    json.dump({"id": rid, "kind": kind, "at": time.time(), **payload}, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(SHOW, "requests", f"{rid}.json"))
    resp = os.path.join(SHOW, "responses", f"{rid}.json")
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if os.path.exists(resp):
            r = H["_load_json"](resp, {})
            if r:
                return r
        time.sleep(3)
    return {"status": "queued", "request": rid, "note": "the supervisor has not answered yet; film crew status shows "
            "when it is done"}


def _plan_problems(H):
    probs = []
    st = os.path.join("/work", ".film", "start")
    elapsed = (time.time() - float(open(st).read())) / 3600 if os.path.exists(st) else 0.0
    H["_gate_plan"](probs, elapsed, float(os.environ.get("FILM_HOURS", "8")), float(os.environ.get("FILM_MIN_SCORE", "7")))
    return [p for p in probs if not p.startswith("notes.md")]


def _running(b, sid):
    return [r for r, c in b.get("crews", {}).items() if c.get("id") == sid and c.get("state") in ("starting", "running")]


def _make_handoff(prev, sid, H):
    """the accepted predecessor's last frames and sound, for a crew that continues its scene"""
    src = f"/work/segments/{prev}.mp4"
    d = os.path.join(SHOW, "handoff", sid)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    dur = H["probe"](src)["duration"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.1", "-i", src, "-frames:v", "1", "-update", "1",
                    os.path.join(d, "prev_last.png")], capture_output=True)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.realpath(__file__)), "film"), "h3", "tail", src, "--at", str(dur), "--out", os.path.join(d, "prev_tail.mp4")],
                   capture_output=True, text=True, timeout=900)
    s = _seg(prev) or {}
    with open(os.path.join(d, "prev_end.md"), "w") as f:
        f.write(f"End of {prev}: {s.get('end_state')}\nIts last lines: " +
                " / ".join(f"{l['speaker']}: {l['text']}" for l in s.get("lines", [])[-2:]) + "\n")
    return d


def cmd_crew(a, H):
    if MODE != "director":
        H["die"]("film crew is the director's command")
    b = board()
    if a.crewcmd == "status":
        return H["out"](_status(b, a.id))
    if a.crewcmd == "start":
        s = _seg(a.id)
        if not s:
            H["die"](f"no segment {a.id} in /work/segments.json")
        probs = _plan_problems(H)
        if probs:
            H["die"]("the plan is not ready for crews yet (every crew copies it, so it must pass first): " + " | ".join(probs))
        if _running(b, a.id):
            H["die"](f"a crew is already working on {a.id} ({', '.join(_running(b, a.id))}): film crew stop it first, "
                     f"or send it a message")
        if a.from_run and not os.path.isdir(os.path.join(CREWS, a.from_run, "work")):
            H["die"](f"no crew run {a.from_run} in /crews")
        handoff = None
        anchor_in = s.get("anchor_in")
        if anchor_in and not os.path.exists(os.path.join("/work", anchor_in)):
            H["die"](f"{a.id}'s anchor_in {anchor_in} does not exist")
        nxt = next((x for x in _segments() if x.get("continues_from") == a.id and x.get("anchor_in")), None)
        if nxt and not os.path.exists(os.path.join("/work", nxt["anchor_in"])):
            H["die"](f"{nxt['id']} continues from {a.id} through the anchor {nxt['anchor_in']}, which does not exist yet")
        if os.environ.get("FILM_PLATE_GATE") == "1":
            for an in filter(None, [anchor_in, nxt and nxt.get("anchor_in")]):
                ap = os.path.join("/work", an)
                rec = H["_reviews"](ap, "plate")
                if rec is None or str(rec.get("verdict", "")).lower() != "pass":
                    H["die"](f"the anchor {an} has {'no plate review' if rec is None else 'failed its plate review'}: "
                             f"crews may only start takes from reviewed pictures, so review it first (film critic {ap} "
                             f"--focus plate --note \"the join frame between two segments: ...\") and fix it until it passes")
        cf = s.get("continues_from")
        if cf and not anchor_in:
            if not os.path.exists(f"/work/segments/{cf}.mp4"):
                H["die"](f"{a.id} continues from {cf} with no anchor: either make an anchor frame for the joint "
                         f"(/work/anchors/{cf}-{a.id}.png, set \"anchor_in\" in segments.json; then both crews can work "
                         f"at once) or accept {cf} first (then this crew starts from {cf}'s real last frames)")
            handoff = os.path.relpath(_make_handoff(cf, a.id, H), "/work")
        hours = a.hours or float(os.environ.get("FILM_CREW_HOURS", "1.5"))
        r = _request("start", {"seg": a.id, "hours": hours, "note": a.note or "", "from_run": a.from_run,
                               "handoff": handoff}, 600, H)
        return H["out"](r)
    if a.crewcmd == "send":
        tgt = a.target
        runs = [r for r, c in b.get("crews", {}).items() if r == tgt or c.get("id") == tgt]
        if not runs:
            H["die"](f"no crew {tgt} (film crew status lists them)")
        run = max(runs, key=lambda r: b["crews"][r].get("started") or 0)
        if len(a.text.strip()) < 10:
            H["die"]("say it in a sentence or more")
        return H["out"](_request("send", {"run": run, "text": a.text.strip(), "now": a.now, "hours": a.hours}, 120, H))
    if a.crewcmd in ("stop", "extend"):
        runs = [r for r, c in b.get("crews", {}).items() if (r == a.target or c.get("id") == a.target)
                and c.get("state") in ("starting", "running")]
        if not runs:
            H["die"](f"no running crew {a.target}")
        if a.crewcmd == "extend" and not a.hours:
            H["die"]("give --hours")
        return H["out"](_request(a.crewcmd, {"run": runs[-1], "hours": getattr(a, "hours", None)}, 180, H))


def _status(b, sid=None):
    rows = []
    for r, c in sorted(b.get("crews", {}).items(), key=lambda kv: (kv[1].get("id"), kv[1].get("started") or 0)):
        if sid and c.get("id") != sid and r != sid:
            continue
        g = c.get("gate") or {}
        rows.append({"crew": r, "segment": c.get("id"), "state": c.get("state"), "result": c.get("result"),
                     "started": _hm(c.get("started")), "deadline": _hm(c.get("deadline")),
                     "elapsed_h": c.get("elapsed_h"), "film_s": c.get("film_s"), "takes": c.get("takes"),
                     "gate_complete": g.get("complete"), "open_problems": (g.get("problems") or [])[:6],
                     "unread_messages": c.get("unread"), "llm_usd": c.get("llm_usd")})
    acc = sorted(os.path.basename(p)[:-4] for p in glob.glob("/work/segments/*.mp4"))
    segs = [s.get("id") for s in _segments()]
    return {"crews": rows, "accepted": acc, "not_accepted": [s for s in segs if s not in acc],
            "updated": _hm(b.get("updated")),
            "note": "a finished crew's film is /crews/RUN/work/film.mp4; watch it (film sheets, film strip) and accept "
                    "it with film segment accept ID"}


# ---------------------------------------------------------------- director side: accepting a segment
def cmd_segment(a, H):
    if MODE != "director":
        H["die"]("film segment accept is the director's command")
    s = _seg(a.id)
    if not s:
        H["die"](f"no segment {a.id} in /work/segments.json")
    b = board()
    runs = [r for r, c in b.get("crews", {}).items() if c.get("id") == a.id]
    if a.run:
        if a.run not in runs:
            H["die"](f"{a.run} is not a crew of {a.id} ({', '.join(runs) or 'none'})")
        run = a.run
    else:
        ended = [r for r in runs if b["crews"][r].get("state") in ("ended", "stopped")]
        if not ended:
            H["die"](f"no finished crew for {a.id} yet ({', '.join(runs) or 'none started'}); stop one first if you "
                     f"want its current cut")
        run = max(ended, key=lambda r: b["crews"][r].get("started") or 0)
    c = b["crews"][run]
    if c.get("state") not in ("ended", "stopped"):
        H["die"](f"{run} is still working: wait for it, or film crew stop {a.id} to take its current cut")
    video = os.path.join(CREWS, run, "work", "film.mp4")
    if not os.path.exists(video):
        H["die"](f"{run} has no film.mp4")
    i = H["probe"](video)
    want = float(s.get("seconds") or 0)
    hard = []
    if abs(i["duration"] - want) > 0.3:
        hard.append(f"it is {i['duration']:.2f} s; the segment is {want:g} s (within 0.3 s)")
    if (i["width"], i["height"]) != (1920, 1080) or abs(i["fps"] - 24) > 0.01 or not i["audio"]:
        hard.append("it must be 1920x1080, 24 fps, with sound")
    if hard:
        H["die"](f"cannot accept {run}: " + "; ".join(hard) + ". Send the crew back (film crew send) or start another")
    digest = H["sha"](video)
    g = c.get("gate") or {}
    gate_ok = bool(g.get("complete")) and g.get("film_sha") == digest[:16]
    if not gate_ok and (not a.flaws or len(a.flaws) < 30):
        H["die"](f"{run}'s film did not pass its crew gate ({'; '.join((g.get('problems') or ['no gate result for this file'])[:5])}). "
                 f"Accept it anyway only with --flaws \"what is wrong and how the edit will handle it\" (30+ characters), "
                 f"or send the crew back / start another crew")
    os.makedirs("/work/segments", exist_ok=True)
    shutil.copy(video, f"/work/segments/{a.id}.mp4")
    nt = os.path.join(CREWS, run, "work", "notes.md")
    if os.path.exists(nt):
        shutil.copy(nt, f"/work/segments/{a.id}.notes.md")
    rv = os.path.join(CREWS, run, "work", "review")
    scores = {}
    for f in glob.glob(os.path.join(rv, f"critic-{digest[:8]}-*.json")):
        r = H["_load_json"](f, {})
        if r.get("status") == "done":
            scores[r.get("focus", "film")] = r.get("scores")
    sp = H["_load_json"](os.path.join(rv, f"speechmatch-{digest[:8]}.json"), {}) or {}
    m = sp.get("match") or {}
    meta = {"id": a.id, "run": run, "seconds": want, "summary": s.get("summary"), "result": c.get("result"),
            "gate_complete": gate_ok, "flaws": a.flaws, "scores": scores,
            "speech": {"found": m.get("found"), "total": m.get("total"), "text": sp.get("text"),
                       "missing": [l["text"] for l in m.get("lines", []) if not l.get("found")]},
            "accepted_at": time.time()}
    json.dump(meta, open(f"/work/segments/{a.id}.json", "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(SHOW, "decisions.md"), "a") as f:
        f.write(f"- {time.strftime('%H:%M')} accepted {a.id} from {run}" + (f" with flaws: {a.flaws}" if a.flaws else "") + "\n")
    H["out"]({"accepted": a.id, "from": run, "gate_complete": gate_ok, "file": f"/work/segments/{a.id}.mp4",
              "scores": scores, "speech": meta["speech"]})


# ---------------------------------------------------------------- director side: events
def _digest(evs):
    return "\n".join(f"- [{_hm(e.get('at'))}] {e.get('seg') or ''} {e.get('kind')}: {e.get('text')}" for e in evs)


def cmd_director(a, H):
    if MODE != "director":
        H["die"]("film director is the director's command")
    path = os.path.join(SHOW, "inbox.jsonl")
    if a.dircmd == "events":
        new, n = _unread(path)
        _mark_read(path, n)
        evs = _jl(path)[-a.last:] if a.all else new
        return H["out"]({"events": evs, "status": _status(board())})
    # wait: return at once when there is news or nothing is running; else sleep until news or the timeout
    t0 = time.time()
    while True:
        new, n = _unread(path)
        if new:
            _mark_read(path, n)
            print("Events from your crews since your last turn:\n" + _digest(new) + "\n\nCrews now:\n" +
                  _status_lines(board()))
            return
        b = board()
        busy = any(c.get("state") in ("starting", "running") for c in b.get("crews", {}).values())
        pending = [f for f in glob.glob(os.path.join(SHOW, "requests", "*.json"))
                   if not os.path.exists(os.path.join(SHOW, "responses", os.path.basename(f)))]
        if not busy and not pending:
            return
        if time.time() - t0 > a.timeout:
            print(f"No crew events in the last {a.timeout // 60} minutes (heartbeat). Crews now:\n" + _status_lines(b))
            return
        time.sleep(10)


def _status_lines(b):
    st = _status(b)
    L = [f"- {r['crew']} ({r['segment']}): {r['state']}{' / ' + r['result'] if r['result'] else ''}, "
         f"{r['elapsed_h']} h, film {r['film_s']} s, {r['takes']} takes"
         + (", gate complete" if r['gate_complete'] else (f", open: {'; '.join(r['open_problems'][:2])[:300]}" if r['open_problems'] else ""))
         for r in st["crews"]]
    L.append(f"Accepted: {', '.join(st['accepted']) or 'none'}; not accepted: {', '.join(st['not_accepted']) or 'none'}")
    return "\n".join(L)


# ---------------------------------------------------------------- anchors
def cmd_anchor(a, H):
    import numpy as np
    from PIL import Image
    v = a.video
    H["probe"](v)
    tmp = f"/tmp/anchor-{os.getpid()}.png"
    cmd = (["ffmpeg", "-v", "error", "-y", "-sseof", "-0.1", "-i", v] if a.end else ["ffmpeg", "-v", "error", "-y", "-i", v])
    subprocess.run(cmd + ["-frames:v", "1", "-update", "1", tmp], capture_output=True)
    if not os.path.exists(tmp):
        H["die"]("could not read a frame from the video")

    def load(p):
        im = Image.open(p).convert("RGB").resize((160, 90), Image.BILINEAR)
        return np.asarray(im).astype(np.float32) / 255.0
    A, B = load(tmp), load(a.frame)
    ga, gb = A.mean(2), B.mean(2)
    ga, gb = ga - ga.mean(), gb - gb.mean()
    corr = float((ga * gb).sum() / (np.sqrt((ga ** 2).sum() * (gb ** 2).sum()) + 1e-6))
    hist = 0.0
    for ch in range(3):
        ha, _ = np.histogram(A[..., ch], bins=16, range=(0, 1))
        hb, _ = np.histogram(B[..., ch], bins=16, range=(0, 1))
        hist += np.minimum(ha / ha.sum(), hb / hb.sum()).sum() / 3
    os.makedirs("/work/review", exist_ok=True)
    side = f"/work/review/anchor-{os.path.basename(v)}-{'end' if a.end else 'start'}.jpg"
    w = Image.new("RGB", (1280, 360))
    w.paste(Image.open(tmp).convert("RGB").resize((640, 360)), (0, 0))
    w.paste(Image.open(a.frame).convert("RGB").resize((640, 360)), (640, 0))
    w.save(side, quality=88)
    os.remove(tmp)
    verdict = "matches" if corr >= 0.6 and hist >= 0.6 else "close" if corr >= 0.35 and hist >= 0.45 else "does not match"
    H["out"]({"video": v, "which": "last frame" if a.end else "first frame", "anchor": a.frame,
              "layout_corr": round(corr, 3), "colour_overlap": round(hist, 3), "verdict": verdict,
              "side_by_side": side, "note": "look at the side-by-side (left: the video, right: the anchor): same people "
              "in the same places, same light. The numbers only catch gross misses."})


# ---------------------------------------------------------------- the director's gate
def gate_director(probs, elapsed, hours, need, H):
    b = board()
    if not b.get("crews"):
        H["_gate_plan"](probs, elapsed, hours, need)
        if probs:
            return {"phase": "plan"}
    segs = [s.get("id") for s in _segments()]
    E = H["_load_json"]("/work/edit.json", {}) or {}
    dropped = {d.get("id") for d in E.get("dropped", []) if isinstance(d, dict) and len(str(d.get("why", ""))) > 20}
    acc = {os.path.basename(p)[:-4] for p in glob.glob("/work/segments/*.mp4")}
    missing = [s for s in segs if s not in acc and s not in dropped]
    running = [f"{r} ({c.get('id')})" for r, c in b.get("crews", {}).items() if c.get("state") in ("starting", "running")]
    if running:
        probs.append(f"crews still working: {', '.join(running)}. You are woken when one finishes or asks something")
    if missing:
        idle = [s for s in missing if not _running(b, s)]
        probs.append(f"segments not accepted yet: {', '.join(missing)}"
                     + (f" ({', '.join(idle)} have no crew working: start one with film crew start ID, or accept a "
                        f"finished crew's film with film segment accept ID)" if idle else ""))
        return {"crews": _status(b)}
    extra = H["_gate_edit"](probs, elapsed, hours, need) or {}
    return {**extra, "crews": _status(b)}
