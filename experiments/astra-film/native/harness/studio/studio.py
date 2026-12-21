#!/usr/bin/env python3
"""studio - the v2 film harness: one timeline, a locked look book, small shot tasks, a render queue.

The daemon (`studio daemon`) is the scheduler: it submits renders, post-processes takes (voice fix, line and face
checks), starts short agent tasks (fresh OpenCode sessions) when their inputs are ready, rebuilds the cut, and wakes
the director. Agents use the other commands. Design: ~/astra-oc/DESIGN-studio.md.

Workspace (/work):
  story.md screenplay.md lines.json timeline.json state.json board.md decisions.md events.jsonl
  cast/<id>/ (front,three_quarter,profile,full_body .png)  bible/voices/<id>.wav  bible/refs/
  book/look.md  book/sets/<set>/rules.md  book/sets/<set>/refs/  book/sets/<set>/plates/<angle>.png  book/sets/<set>/cand/
  shots/<id>/key/  shots/<id>/takes/  shots/<id>/pick.json  shots/<id>/prompt*.txt
  cut/film.mp4 cut/edit.json cut/storyboard*.jpg  final/
"""
import argparse
import base64
import concurrent.futures as cf
import contextlib
import difflib
import fcntl
import glob
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def _no_thp():
    """Opt this process and everything it starts (ffmpeg, critics, agents) out of transparent huge pages. On the shared
    host (THP=always, memory fragmented, swap full) page faults of big frame buffers stalled in kernel compaction: a
    1080p encode of 72 frames took >50 s of sys time vs 5.9 s with THP off (2026-12-18). prctl PR_SET_THP_DISABLE=41
    is inherited across fork and exec."""
    try:
        import ctypes
        ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
    except Exception:
        pass


_no_thp()

WORK = os.environ.get("STUDIO_WORK", "/work")
HARN = os.environ.get("STUDIO_HARNESS", "/harness")
FILM = [sys.executable, os.path.join(HARN, "bin", "film")]
FILM_EDIT = os.path.join(HARN, "bin", "film_edit.py")
H3 = os.environ.get("FILM_H3_URL", "")
FAKE = os.environ.get("STUDIO_FAKE", "0") == "1"              # fake renders + post (tests)
FAKE_AGENT = os.environ.get("STUDIO_FAKE_AGENT", "0") == "1"  # scripted agents instead of OpenCode (tests)
MODEL = os.environ.get("FILM_MODEL", "")
VARIANT = os.environ.get("FILM_VARIANT", "")
HOURS = float(os.environ.get("STUDIO_HOURS", "5"))
TARGET = float(os.environ.get("STUDIO_TARGET_S", "180"))
MAX_TASKS = int(os.environ.get("STUDIO_MAX_TASKS", "3"))   # each agent session costs ~1 CPU core (image payloads)
MAX_INFLIGHT = int(os.environ.get("STUDIO_MAX_INFLIGHT", "8"))
TAKES = int(os.environ.get("STUDIO_TAKES", "3"))
TASK_MIN = float(os.environ.get("STUDIO_TASK_MIN", "15"))
# set tasks wait for Blender GPU jobs and 3 critics per check; plate tasks run 3-critic reviews (~4 min each)
TASK_MIN_KIND = {"set": float(os.environ.get("STUDIO_SET_MIN", "45")), "plate": float(os.environ.get("STUDIO_PLATE_MIN", "30"))}
TURN_MIN = float(os.environ.get("STUDIO_TURN_MIN", "25"))
HEARTBEAT_MIN = float(os.environ.get("STUDIO_HEARTBEAT_MIN", "30"))
MAX_ROUNDS = int(os.environ.get("STUDIO_MAX_ROUNDS", "3"))
ROLES = os.environ.get("STUDIO_ROLES", "/home/agent/.studio")  # <role>/opencode/{opencode.json,AGENTS.md}
FPS = 24
STAGES = ["development", "book", "storyboard", "shoot", "review", "done"]
SHOT_MIN, SHOT_MAX = 4.0, 10.0     # a shot is one H3 take: >= 5 s rendered with the handle, <= 11 s
CUT_MIN = 1.2                      # an internal camera shot (cut) inside a take
WPS_MAX = 2.6                      # spoken words per second a shot can hold
HANDLE = 1.0                       # extra seconds rendered per take
H3_MIN_S, H3_MAX_S = 5.0, 11.0     # the pool refuses takes outside this

P = lambda *a: os.path.join(WORK, *a)
TL, ST, LINES = P("timeline.json"), P("state.json"), P("lines.json")
LOCK = P(".studio", "lock")


# ---------------------------------------------------------------------------------------------------------- basics
class Fail(Exception):
    pass


def die(msg):
    print(json.dumps({"error": msg}, ensure_ascii=False))
    sys.exit(1)


def out(obj):
    print(json.dumps(obj, indent=1, ensure_ascii=False))


def now():
    return time.time()


def hm(t=None):
    return time.strftime("%H:%M", time.localtime(t or now()))


def rjson(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def jsonl(path):
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try:
                rows.append(json.loads(l))
            except ValueError:
                pass
    return rows


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


@contextlib.contextmanager
def locked():
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    with open(LOCK, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def state():
    return rjson(ST, {}) or {}


@contextlib.contextmanager
def edit_state():
    with locked():
        s = state()
        yield s
        wjson(ST, s)


def event(kind, text, shot=None, director=True):
    """append an event; director=True means the director should see it on its next turn"""
    rec = {"t": round(now(), 1), "kind": kind, "text": text}
    if shot:
        rec["shot"] = shot
    rec["director"] = director
    with open(P("events.jsonl"), "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def decision(text):
    with open(P("decisions.md"), "a") as f:
        f.write(f"- {hm()} {text}\n")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("’", "'"))).strip()


def words(s):
    return len(norm(s).split())


def sh(cmd, timeout=1800, check=False, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                       env=dict(os.environ, **env) if env else None)
    if check and p.returncode:
        raise Fail(f"{cmd[0]} failed: {(p.stderr or p.stdout)[-600:]}")
    return p


def film(*args, timeout=1800, env=None):
    """run a `film` tool; returns its JSON (or {"error": ...})"""
    p = sh(FILM + [str(a) for a in args], timeout=timeout, env=env)
    txt = p.stdout.strip()
    try:
        return json.loads(txt[txt.index("{"):]) if "{" in txt else {"error": (p.stderr or "no output")[-500:]}
    except ValueError:
        return {"error": (txt or p.stderr)[-500:]}


def view(path, width=1024):
    """a small JPEG copy for agents to look at: every image an agent opens is re-sent on each later step"""
    from PIL import Image
    v = os.path.splitext(path)[0] + ".view.jpg"
    if not os.path.exists(v) or os.path.getmtime(v) < os.path.getmtime(path):
        im = Image.open(path).convert("RGB")
        im.thumbnail((width, width))
        im.save(v, quality=82)
    return v


_SHA = {}


def file_sha(path):
    """sha256[:16] of a file, cached by (path, size, mtime): the board and the scan scheduler ask every few seconds"""
    st_ = os.stat(path)
    k = (path, st_.st_size, st_.st_mtime_ns)
    if k not in _SHA:
        _SHA[k] = _file_sha(path)
    return _SHA[k]


def _file_sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def probe(path):
    p = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", path])
    j = json.loads(p.stdout or "{}")
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    return {"duration": float(j.get("format", {}).get("duration", 0) or 0), "width": v.get("width"),
            "height": v.get("height"), "audio": any(s.get("codec_type") == "audio" for s in j.get("streams", []))}


# ------------------------------------------------------------------------------------------------ timeline + lines
def timeline():
    t = rjson(TL)
    if not t:
        raise Fail("no /work/timeline.json yet (the director writes it in development)")
    return t


def save_timeline(t):
    with locked():
        wjson(TL, t)


def shot_of(t, sid):
    for s in t["shots"]:
        if s["id"] == sid:
            return s
    raise Fail(f"no shot {sid} in the timeline")


def master_lines():
    return rjson(LINES, []) or []


def lines_from_screenplay(path):
    """**NAME** on its own line, then (optional parentheticals) and the spoken line"""
    L = open(path).read().split("\n")
    res = []
    for i, l in enumerate(L):
        m = re.fullmatch(r"\*\*([A-Z][A-Z .'-]+)\*\*\s*(?:\(.*\))?", l.strip())
        if not m:
            continue
        j = i + 1
        while j < len(L) and (not L[j].strip() or re.fullmatch(r"\(.*\)", L[j].strip())):
            j += 1
        if j < len(L):
            txt = re.sub(r"^\(.*?\)\s*", "", L[j].strip()).strip().strip('"*')
            if txt:
                res.append({"speaker": m.group(1).strip().lower(), "text": txt})
    return res


def cards(t):
    return float(t.get("title_s", 0) or 0) + float(t.get("end_s", 0) or 0)


def book_sets():
    return sorted(os.path.basename(d) for d in glob.glob(P("book", "sets", "*")) if os.path.isdir(d))


def plate_path(set_, angle):
    return P("book", "sets", set_, "plates", f"{angle}.png")


def cast_ids():
    return sorted(os.path.basename(d) for d in glob.glob(P("cast", "*")) if os.path.exists(os.path.join(d, "front.png")))


def check_timeline(t, need_book=False):
    probs, warn = [], []
    shots = t.get("shots") or []
    if not shots:
        return ["the timeline has no shots"], warn
    ids = [s.get("id") for s in shots]
    if len(set(ids)) != len(ids):
        probs.append("shot ids are not unique")
    total = sum(float(s.get("dur", 0)) for s in shots) + cards(t)
    target = float(t.get("target_s", TARGET))
    if abs(target - TARGET) > 1e-6:
        probs.append(f"target_s is {target}; the film must be {TARGET:.0f} s")
    if abs(total - target) > 0.25:
        probs.append(f"shots + cards = {total:.2f} s, the film must be {target:.0f} s (+-0.25): change durations")
    casts = set(cast_ids())
    sets = set(book_sets())
    for i, s in enumerate(shots):
        d = float(s.get("dur", 0))
        if not SHOT_MIN <= d <= SHOT_MAX:
            probs.append(f"{s['id']}: dur {d} s outside {SHOT_MIN}-{SHOT_MAX} s (split or merge shots)")
        if abs(d * FPS - round(d * FPS)) > 0.01:
            probs.append(f"{s['id']}: dur {d} is not a whole number of frames at 24 fps")
        w = sum(words(l["text"]) for l in s.get("lines", []))
        if d and w / d > WPS_MAX:
            probs.append(f"{s['id']}: {w} words in {d} s ({w / d:.1f} words/s > {WPS_MAX}): longer shot or split the lines")
        for c in s.get("cast", []):
            if c not in casts:
                probs.append(f"{s['id']}: cast '{c}' has no cast sheet in /work/cast")
        for l in s.get("lines", []):
            if l.get("speaker") not in s.get("cast", []) and not l.get("offscreen"):
                probs.append(f"{s['id']}: speaker '{l.get('speaker')}' is not in the shot's cast (add them, or mark the line offscreen: true)")
        cuts = s.get("cuts") or []
        if cuts:
            ats = [float(c.get("at", -1)) for c in cuts]
            if ats[0] != 0.0 or any(b - a < CUT_MIN for a, b in zip(ats, ats[1:])) or ats[-1] > d - CUT_MIN:
                probs.append(f"{s['id']}: cuts must start at 0.0, be at least {CUT_MIN} s apart and leave {CUT_MIN} s after the last")
        for r in s.get("refs") or []:
            if not os.path.exists(r if r.startswith("/") else P(r)):
                probs.append(f"{s['id']}: reference {r} not found")
        if s.get("mode", "fl2va") not in ("fl2va", "ref2va"):
            probs.append(f"{s['id']}: mode must be fl2va or ref2va")
        if s.get("continues"):
            if i == 0 or shots[i - 1]["id"] != s["continues"]:
                probs.append(f"{s['id']}: continues must name the shot right before it")
        if not s.get("set"):
            probs.append(f"{s['id']}: no set")
        elif s["set"] not in sets:
            probs.append(f"{s['id']}: set '{s['set']}' has no /work/book/sets/{s['set']}/rules.md yet")
        if not s.get("plate") and s.get("mode", "fl2va") == "fl2va" and not s.get("continues"):
            probs.append(f"{s['id']}: no plate (the set angle its keyframe is built on)")
        if need_book and s.get("plate") and s.get("set") and not os.path.exists(plate_path(s["set"], s["plate"])):
            probs.append(f"{s['id']}: plate {s['set']}/{s['plate']} is not approved yet")
    # every master line exactly once, in order
    ml = master_lines()
    tl = [(s["id"], l) for s in shots for l in s.get("lines", [])]
    j = 0
    for k, m in enumerate(ml):
        best, bj = 0.0, None
        for jj in range(j, min(len(tl), j + 6)):
            r = difflib.SequenceMatcher(None, norm(m["text"]), norm(tl[jj][1]["text"])).ratio()
            if r > best:
                best, bj = r, jj
        if best >= 0.85:
            if tl[bj][1].get("speaker") != m["speaker"]:
                probs.append(f"line {k + 1} '{m['text'][:40]}' is {m['speaker']}'s, the timeline gives it to {tl[bj][1].get('speaker')}")
            for skipped in tl[j:bj]:
                probs.append(f"{skipped[0]}: line '{skipped[1]['text'][:40]}' is not in the screenplay at this point")
            j = bj + 1
        else:
            probs.append(f"screenplay line {k + 1} ({m['speaker']}: '{m['text'][:50]}') is missing or out of order")
    for extra in tl[j:]:
        probs.append(f"{extra[0]}: line '{extra[1]['text'][:40]}' is not in the screenplay")
    return probs, warn


# -------------------------------------------------------------------------------------------------- render client
def _http(method, url, body=None, timeout=120, raw=False):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Content-Type": "application/json", **({"X-Run": os.environ["FILM_RUN"]} if os.environ.get("FILM_RUN") else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
    except urllib.error.HTTPError as e:
        b = e.read()
        if raw:
            raise Fail(f"render pool error {e.code}: {b[:300]!r}")
        try:
            return json.loads(b or b"{}")
        except ValueError:
            raise Fail(f"render pool error {e.code}: {b[:300]!r}")
    return b if raw else json.loads(b or b"{}")


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def _fake_image(prompt, refs, size, seed, out_path):
    from PIL import Image, ImageDraw
    w, h = (int(x) for x in size.split("x"))
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h), tuple(rnd.randint(40, 160) for _ in range(3)))
    dr = ImageDraw.Draw(im)
    dr.text((20, 20), f"FAKE seed {seed}\n{prompt[:200]}", fill=(255, 255, 255))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    im.save(out_path)


def flux(prompt, refs, size, seed, out_path):
    """FLUX.2-klein image with up to 4 references (synchronous)"""
    if FAKE:
        time.sleep(0.2)
        return _fake_image(prompt, refs, size, seed, out_path)
    w, h = (int(x) for x in size.split("x"))
    body = {"prompt": prompt, "reference_images": [b64(r) for r in refs], "width": w, "height": h, "seed": int(seed)}
    b = _http("POST", f"{H3}/generate", body, timeout=1800, raw=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "wb").write(b)


def flux_many(prompt, refs, size, seeds, out_fmt):
    outs = []
    with cf.ThreadPoolExecutor(len(seeds)) as ex:
        futs = {ex.submit(flux, prompt, refs, size, sd, out_fmt.format(seed=sd)): sd for sd in seeds}
        for f in cf.as_completed(futs):
            f.result()
            outs.append(out_fmt.format(seed=futs[f]))
    return sorted(outs)


def h3_body(job):
    """the H3 request for a queued video job"""
    prompt = open(job["prompt_file"]).read()
    target = {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": float(job["seconds"])}
    if job["mode"] == "fl2va":
        one = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
        if not prompt.lstrip().startswith("For the target video"):
            prompt = one + "\n\n" + prompt
        return {"task": "fl2va", "prompt": prompt, "seed": job["seed"], "target": target,
                "conditions": [{"type": "image", "frame": "first", "image": b64(job["first"])}]}
    refs = [{"type": "image", "image": b64(p)} for p in job["images"]]
    return {"task": "ref2va", "prompt": prompt, "seed": job["seed"], "references": refs, "target": target}


def _fake_video(seconds, out_path, seed):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sh(["ffmpeg", "-v", "error", "-y", "-threads", "1", "-f", "lavfi", "-i", f"testsrc=size=640x360:rate=24:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency={200 + seed % 400}:duration={seconds}:sample_rate=48000",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out_path], check=True)


# ------------------------------------------------------------------------------------------------------- post
def strip(video, out_path, n=8, width=320):
    d = probe(video)["duration"] or 1
    fps = max(n / d, 0.1)
    sh(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", video, "-vf",
        f"fps={fps:.4f},scale={width}:-2,tile={n // 2}x2", "-frames:v", "1", out_path])
    return out_path


def shot_lines_file(shot):
    p = P("shots", shot["id"], "lines.json")
    wjson(p, {"lines": [{"speaker": l["speaker"], "text": l["text"]} for l in shot.get("lines", [])]})
    return p


def post_take(shot, take):
    """deterministic checks of one take; returns the take record"""
    sid, tid = shot["id"], take["take"]
    d = P("shots", sid, "takes")
    raw = os.path.join(d, f"{tid}.mp4")
    rec = dict(take)
    info = probe(raw)
    rec.update(duration=round(info["duration"], 3), problems=[])
    rec["strip"] = strip(raw, os.path.join(d, f"{tid}.strip.jpg"))
    use = raw
    if info["duration"] < float(shot["dur"]) - 0.05:
        rec["problems"].append(f"take is {info['duration']:.2f} s, shorter than the shot ({shot['dur']} s)")
    lines = shot.get("lines", [])
    if FAKE:
        rec.update(file=raw, lines_found=len(lines), lines_total=len(lines), voice_ok=True, identity_ok=True, heard=[])
        return rec
    if lines:
        lf = shot_lines_file(shot)
        speakers = sorted({l["speaker"] for l in lines if os.path.exists(P("bible", "voices", f"{l['speaker']}.wav"))})
        if speakers:
            fixed = os.path.join(d, f"{tid}.fixed.mp4")
            r = film("voice", "fix", raw, "--out", fixed, "--script", lf, timeout=1800)
            if r.get("out") and os.path.exists(fixed):
                use = fixed
            elif "nothing to fix" in str(r.get("note", "")):
                pass
            else:
                rec["problems"].append(f"voice fix failed: {str(r.get('error') or r)[:200]}")
            vc = film("voice", "check", use, "--script", lf, timeout=1200)
            rec["voice_ok"] = bool(vc.get("ok"))
            if not vc.get("ok"):
                rec["problems"].append("voice check: " + "; ".join(str(x) for x in (vc.get("problems") or [])[:3])[:300])
        sp = film("speech", use, "--script", lf, timeout=1200)
        rec["lines_found"], rec["lines_total"] = sp.get("lines_found"), sp.get("lines_total")
        rec["heard"] = [{"speaker": x.get("speaker"), "text": x.get("text"), "heard": x.get("heard"), "found": x.get("found"),
                         "start": x.get("start"), "end": x.get("end")} for x in (sp.get("lines") or [])]
        if sp.get("lines_found") != sp.get("lines_total"):
            miss = [x["text"] for x in rec["heard"] if not x.get("found")]
            rec["problems"].append(f"lines not heard: {miss}")
    if shot.get("cast"):
        idr = film("identity", raw, "--cast", *shot["cast"], timeout=1200)
        rec["identity_ok"] = bool(idr.get("ok"))
        if not idr.get("ok"):
            rec["problems"].append("identity: " + " ".join(idr.get("problems") or [str(idr.get("error"))])[:300])
    rec["file"] = use
    return rec


# ----------------------------------------------------------------------------------------------- board + director
def elapsed_h(s):
    return (now() - s.get("started", now())) / 3600


def stage_times(s):
    """minutes spent per stage so far, e.g. 'development 3 min, book 95 min, storyboard 5 min (now); 1.20 h left'"""
    log = [["development", s.get("started", now())]] + list(s.get("stage_log", []))
    parts = []
    for i, (st_, t0) in enumerate(log):
        if st_ == "done":
            break
        t1 = log[i + 1][1] if i + 1 < len(log) else (s.get("ended") or now())
        parts.append(f"{st_} {(t1 - t0) / 60:.0f} min" + ("" if i + 1 < len(log) else " (now)"))
    left = max(0.0, HOURS - elapsed_h(s))
    return ", ".join(parts) + f"; {left:.2f} h of {HOURS} h left"


def shot_state(s, sid):
    return s.setdefault("shots", {}).setdefault(sid, {"stage": "new", "round": 0, "takes": {}})


def board_text():
    s = state()
    t = rjson(TL) or {"shots": []}
    L = [f"# Board {hm()}  stage {s.get('stage')}  elapsed {elapsed_h(s):.2f} of {HOURS} h  "
         f"LLM ${s.get('ledger', {}).get('usd', 0):.2f}  GPU-min {s.get('ledger', {}).get('gpu_s', 0) / 60:.0f}"]
    L.append("time: " + stage_times(s))
    if s.get("llm_down"):
        d = s["llm_down"]
        L.append(f"LLM PROVIDER DOWN since {hm(d['since'])}: {d['msg'][:160]} (agents paused, retry every "
                 f"{LLM_RETRY_MIN} min)")
    tot = sum(float(x.get("dur", 0)) for x in t["shots"]) + cards(t)
    L.append(f"timeline: {len(t['shots'])} shots, {tot:.2f} s of {t.get('target_s', TARGET)} s; storyboard "
             f"{'approved' if s.get('storyboard_ok') else 'not approved'}")
    jobs = s.get("jobs", {})
    inflight = sum(1 for j in jobs.values() if j["status"] in ("submitted",))
    pend = sum(1 for j in jobs.values() if j["status"] == "pending")
    tasks = s.get("tasks", {})
    run = [f"{k}" for k, v in tasks.items() if v["status"] == "running"]
    L.append(f"renders: {inflight} on the pool, {pend} waiting; tasks running: {', '.join(run) or 'none'}")
    if t.get("shots"):
        L.append("")
        L.append("| shot | dur | set/plate | stage | round | takes ok/all | pick | notes |")
        L.append("|---|---|---|---|---|---|---|---|")
        for x in t["shots"]:
            ss = s.get("shots", {}).get(x["id"], {})
            tk = ss.get("takes", {})
            okn = sum(1 for v in tk.values() if v.get("status") == "checked" and not v.get("problems"))
            pk = rjson(P("shots", x["id"], "pick.json"))
            L.append(f"| {x['id']} | {x['dur']} | {x.get('set')}/{x.get('plate') or '-'} | {ss.get('stage', 'new')} | "
                     f"{ss.get('round', 0)} | {okn}/{len(tk)} | {pk['take'] + (' (flaws)' if pk.get('flaws') else '') if pk else '-'} | "
                     f"{'; '.join(x.get('notes', [])[-1:])[:60]} |")
    sets = book_sets()
    if sets:
        L.append("")
        L.append("book: " + "; ".join(f"{st_}: " + ", ".join(sorted(os.path.basename(p)[:-4] for p in glob.glob(P('book', 'sets', st_, 'plates', '*.png'))))
                                      for st_ in sets))
    of = open_faults()
    if of or faults_db().get("scans"):
        L.append("")
        L.append(f"faults to fix (physics/logic scans, confirmed): {len(of)}" + ("" if not of else ": " + " | ".join(fault_lines(of, 5))))
        un = unconfirmed()
        if un:
            L.append(f"advice (scan findings a second look did not confirm): {len(un)}: " + " | ".join(
                f"{f['id']} {f.get('shot')}: {str(f.get('what'))[:80]}" for f in un[-4:]))
        L.append("scans: " + ", ".join(f"{k} {'current' if v.get('sig') == scan_sig(k) else 'old'}"
                                       f"{'' if v.get('complete') else ' (incomplete)'} {hm(v.get('t'))}"
                                       for k, v in (faults_db().get("scans") or {}).items()))
    c = s.get("cut") or {}
    if c:
        L.append(f"cut: {c.get('file')} {c.get('duration')} s built {hm(c.get('t'))}; lines heard {c.get('lines_found')}/{c.get('lines_total')}")
    return "\n".join(L)


def write_board():
    txt = board_text()
    with open(P("board.md"), "w") as f:
        f.write(txt + "\n")
    return txt


def unread_events(s, mark=False):
    evs = []
    off = s.get("dir_seen", 0)
    try:
        with open(P("events.jsonl")) as f:
            f.seek(off)
            data = f.read()
            end = f.tell()
    except OSError:
        return []
    for l in data.splitlines():
        try:
            e = json.loads(l)
        except ValueError:
            continue
        if e.get("director"):
            evs.append(e)
    if mark:
        s["dir_seen"] = end
    return evs


# -------------------------------------------------------------------------------------------------------- tasks
def task_prompt(kind, target):
    """the inline brief of a task: the role playbook is the session's AGENTS.md; this is the specific job"""
    t = rjson(TL) or {}
    look = open(P("book", "look.md")).read() if os.path.exists(P("book", "look.md")) else ""
    if kind == "director":
        return target
    if kind == "set":
        rules = open(P("book", "sets", target, "rules.md")).read()
        uses = [x for x in t.get("shots", []) if x.get("set") == target]
        angles = sorted({x["plate"] for x in uses if x.get("plate")})
        refs = sorted(glob.glob(P("book", "sets", target, "refs", "*")) + glob.glob(P("refs", "**", "*.jpg"), recursive=True)
                      + glob.glob(P("bible", "refs", "**", "*.jpg"), recursive=True))[:24]
        return (f"TASK set {target}\n\nBuild the 3D blockout of {target} (/work/book/sets/{target}/scene.py) with one camera per "
                f"angle: {angles}, and render it (studio set render {target}). Real photos of the place help (refs below).\n\n## Look\n{look}\n\n## Set rules\n{rules}\n\n"
                "## Shots in this set\n" + "\n".join(f"- {x['id']} ({x['dur']} s) angle {x.get('plate')}: {x.get('camera', '')}; "
                                                       f"{x.get('action', '')}; cast {x.get('cast')}" for x in uses)
                + "\n\n## Reference photos\n" + "\n".join(refs or ["(none yet: search with film refs search)"]))
    if kind == "plate":
        set_, angle = target.split("/")
        rules = open(P("book", "sets", set_, "rules.md")).read()
        uses = [x for x in t.get("shots", []) if x.get("set") == set_ and x.get("plate") == angle]
        refs = sorted(glob.glob(P("book", "sets", set_, "refs", "*")))[:8]
        return (f"TASK plate {set_}/{angle}\n\nMake the approved plate /work/book/sets/{set_}/plates/{angle}.png.\n\n"
                f"## Look (book/look.md)\n{look}\n\n## Set rules (book/sets/{set_}/rules.md)\n{rules}\n\n"
                f"## Shots that will use this plate\n" + "\n".join(f"- {x['id']} ({x['dur']} s): {x.get('camera', '')}; {x.get('action', '')}; cast {x.get('cast')}" for x in uses)
                + f"\n\n## Reference photos you may pass with --ref\n" + "\n".join(refs or ["(none)"])
                + (f"\n\n## This set has a 3D blockout\nRender of this angle: {set_render(set_, angle)} (plan view: "
                   f"{P('book', 'sets', set_, 'render', 'plan.png')}). Prefer `studio set restyle {set_} {angle}` "
                   "(optionally --ref one of the real photos above, for materials): it keeps every angle the same room." if set_cfg(set_).get("blockout") else ""))
    s = state()
    shot = shot_of(t, target)
    ss = s.get("shots", {}).get(target, {})
    sd = P("shots", target)
    set_ = shot.get("set")
    rules = open(P("book", "sets", set_, "rules.md")).read() if set_ and os.path.exists(P("book", "sets", set_, "rules.md")) else ""
    i = [x["id"] for x in t["shots"]].index(target)
    prev = t["shots"][i - 1] if i else None
    nxt = t["shots"][i + 1] if i + 1 < len(t["shots"]) else None
    ctx = (f"## The shot (timeline.json)\n```json\n{json.dumps(shot, indent=1, ensure_ascii=False)}\n```\n"
           f"Before it: {prev['id'] + ': ' + prev.get('action', '') if prev else '(film start)'}\n"
           f"After it: {nxt['id'] + ': ' + nxt.get('action', '') if nxt else '(film end)'}\n\n"
           f"## Look\n{look}\n\n## Set rules ({set_})\n{rules}\n\n"
           f"## Pictures\n- set plate: {plate_path(set_, shot.get('plate')) if shot.get('plate') else '(none)'}\n"
           + (f"- staging (the 3D blockout from this angle with stand-in people: where each person is, their size): "
              f"{P('book', 'sets', set_, 'render', shot['plate'] + '_people.png')}\n"
              if set_ and shot.get("plate") and os.path.exists(P("book", "sets", set_, "render", shot["plate"] + "_people.png")) else "")
           + "".join(f"- cast {c}: /work/cast/{c}/front.png, /work/cast/{c}/full_body.png\n" for c in shot.get("cast", []))
           + (f"- approved keyframe: {sd}/key/key.png\n" if os.path.exists(f"{sd}/key/key.png") else "")
           + (f"- previous shot's approved keyframe: /work/shots/{prev['id']}/key/key.png\n" if prev and os.path.exists(P('shots', prev['id'], 'key', 'key.png')) else ""))
    hist = ss.get("history", [])
    if hist:
        ctx += "\n## History of this shot (latest last)\n" + "\n".join(f"- {h}" for h in hist[-8:])
    if kind == "key":
        return f"TASK keyframe {target}\n\nMake and approve the first frame of shot {target}.\n\n{ctx}"
    if kind == "shoot":
        return f"TASK shoot {target}\n\nWrite the H3 prompt for shot {target} and submit its takes.\n\n{ctx}"
    if kind == "pick":
        takes = [v for v in ss.get("takes", {}).values() if v.get("status") == "checked"]
        tl = "\n".join(f"- {v['take']} (round {v.get('round')}): {v.get('duration')} s, file {v.get('file')}, strip {v.get('strip')}, "
                       f"lines {v.get('lines_found')}/{v.get('lines_total')}, voice {'ok' if v.get('voice_ok', True) else 'BAD'}, "
                       f"faces {'ok' if v.get('identity_ok', True) else 'BAD'}; problems: {v.get('problems') or 'none'}; "
                       f"heard: {[(h.get('heard'), h.get('start'), h.get('end')) for h in v.get('heard', [])]}"
                       for v in takes)
        return (f"TASK pick {target}\n\nChoose the take for shot {target} ({shot['dur']} s), or ask for a retake.\n\n{ctx}\n\n"
                f"## Takes (checked by the machine)\n{tl}\n\nRound {ss.get('round', 1)} of at most {MAX_ROUNDS}.")
    raise Fail(f"unknown task kind {kind}")


STALL_MIN = float(os.environ.get("STUDIO_STALL_MIN", "6"))


def _children(pid):
    kids = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1] == str(pid):
                    kids.append(int(d))
            except (OSError, IndexError):
                pass
    return kids


def _wait_agent(p, log, timeout_s, task_id):
    """wait for an agent session; raise TimeoutExpired at the time limit, or earlier when it hangs: no tool running
    (no child process) and its log has not grown for STALL_MIN minutes (an LLM call that never returns: a director
    turn sat 16+ min on one step in stfull1)"""
    t0 = time.time()
    last_sz, last_t = -1, t0
    while True:
        try:
            return p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        now_ = time.time()
        sz = os.path.getsize(log) if os.path.exists(log) else 0
        if sz != last_sz:
            last_sz, last_t = sz, now_
        if now_ - t0 > timeout_s:
            raise subprocess.TimeoutExpired(p.args, timeout_s)
        if now_ - last_t > STALL_MIN * 60 and not _children(p.pid):
            event("stalled", f"task {task_id}: no output for {STALL_MIN:.0f} min and no tool running: stopped",
                  director=False)
            raise subprocess.TimeoutExpired(p.args, timeout_s)


def run_agent(task_id, kind, prompt, timeout_s):
    """one fresh OpenCode session in its role's config; returns (exit code, cost, tokens)"""
    logd = P(".studio", "logs")
    os.makedirs(logd, exist_ok=True)
    log = os.path.join(logd, f"{task_id}.jsonl")
    if FAKE_AGENT:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "_fake", kind, prompt.split("\n")[0].split()[-1]],
                           capture_output=True, text=True, timeout=timeout_s)
        open(log, "w").write(p.stdout + p.stderr)
        return p.returncode, 0.0, 0
    role = "director" if kind == "director" else kind
    home = P(".studio", "oc", task_id)
    env = dict(os.environ, XDG_CONFIG_HOME=os.path.join(ROLES, role), XDG_DATA_HOME=os.path.join(home, "data"),
               XDG_STATE_HOME=os.path.join(home, "state"), OPENCODE_DISABLE_PROJECT_CONFIG="1", STUDIO_TASK=task_id,
               STUDIO_ROLE=role)
    variant = os.environ.get(f"STUDIO_VARIANT_{role.upper()}", {"set": "medium"}.get(role, VARIANT))
    cmd = ["opencode", "run", "--format", "json", "--dir", WORK] + (["-m", MODEL] if MODEL else []) + \
          (["--variant", variant] if variant else []) + [prompt]
    with open(log, "w") as lf:
        try:
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=WORK,
                                 start_new_session=True)
            with edit_state() as s:
                s.setdefault("tasks", {}).setdefault(task_id, {})["pid"] = p.pid
            rc = _wait_agent(p, log, timeout_s, task_id)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGINT)
            try:
                rc = p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                rc = p.wait()
            rc = rc or 124
        finally:
            # the task is over: nothing it started may outlive it (critics it ran in the background kept running
            # 25+ min after their task was killed, burning CPU and LLM calls nobody would read)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, UnboundLocalError, NameError):
                pass
    cost, tok = 0.0, 0
    for l in open(log, errors="replace"):
        try:
            e = json.loads(l)
        except ValueError:
            continue
        pt = e.get("part") or {}
        if pt.get("type") == "step-finish":
            cost += pt.get("cost") or 0
            tok += (pt.get("tokens") or {}).get("total", 0)
    return rc, cost, tok


# the provider refuses every call (spend limit, no credits, bad key): retrying every tick only burns turns
LLM_FATAL = re.compile(r"Key limit exceeded|[Ii]nsufficient credits|insufficient_quota|exceeded your current quota|"
                       r"No auth credentials|[Ii]nvalid API key|User not found|\"code\":\s*40[123]\b")
LLM_RETRY_MIN = 10


def llm_fatal(task_id):
    """the provider's refusal message if this task's run died on one, else None"""
    try:
        with open(P(".studio", "logs", f"{task_id}.jsonl"), errors="replace") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 200000))
            tail = f.read()
    except OSError:
        return None
    m = LLM_FATAL.search(tail)
    if not m:
        return None
    i = tail.find('message', max(0, m.start() - 300))
    msg = tail[i + 7:i + 400] if 0 <= i < m.start() + 50 else tail[m.start():m.start() + 400]
    msg = re.sub(r"Manage it using \S+|https?://\S+", "", msg.replace('\\"', '"')).strip(' ":\\')
    return re.sub(r"\s+", " ", msg.split('","')[0])[:200]


# ------------------------------------------------------------------------------------------------------- daemon
class Daemon:
    def __init__(self):
        self.pool = cf.ThreadPoolExecutor(MAX_TASKS + 4)
        self.post_pool = cf.ThreadPoolExecutor(2)
        self.futs = {}
        self.stop = False

    # ---- helpers
    def start_task(self, s, kind, target, prompt=None, timeout_min=None):
        timeout_min = timeout_min or TASK_MIN_KIND.get(kind, TASK_MIN)
        n = s.setdefault("task_n", 0) + 1
        s["task_n"] = n
        tid = f"{n:04d}-{kind}-{target.replace('/', '_')}" if kind != "director" else f"{n:04d}-director"
        s.setdefault("tasks", {})[tid] = {"kind": kind, "target": target, "status": "running", "started": now(),
                                          "limit_min": timeout_min}
        pr = prompt if prompt is not None else task_prompt(kind, target)
        self.futs[tid] = self.pool.submit(run_agent, tid, kind, pr, int(timeout_min * 60))
        return tid

    def llm_paused(self, s):
        """the provider refused the last call: start at most one probe task every LLM_RETRY_MIN"""
        d = s.get("llm_down")
        if not d or now() - d.get("tried", d["since"]) >= LLM_RETRY_MIN * 60:
            return False
        return True

    def running(self, s, kind=None, target=None):
        return [k for k, v in s.get("tasks", {}).items() if v["status"] == "running"
                and (kind is None or v["kind"] == kind) and (target is None or v["target"] == target)]

    def harvest_tasks(self, s):
        for tid, f in list(self.futs.items()):
            if not f.done():
                continue
            del self.futs[tid]
            tk = s["tasks"][tid]
            try:
                rc, cost, tok = f.result()
                tk.update(status="done" if rc == 0 else f"exit {rc}", ended=now(), usd=round(cost, 4), tokens=tok)
                why = llm_fatal(tid) if rc != 0 else None
                if why:
                    tk["llm_refused"] = True
                    if not s.get("llm_down"):
                        s["llm_down"] = {"since": now(), "msg": why}
                        event("blocked", f"the LLM provider refuses calls ({why}); agent tasks and director turns are "
                                         f"paused and retried every {LLM_RETRY_MIN} min. A person must fix the key or "
                                         f"credits.", director=False)
                    s["llm_down"]["tried"] = now()
                    if tk["kind"] == "director" and "seen_before" in tk:
                        s["dir_seen"] = tk["seen_before"]      # the turn never ran: its events are still unread
                    else:                                      # nor did this task: give its try back
                        k = tk["kind"]
                        tr = (s.get("plates", {}).get(("set:" if k == "set" else "") + tk["target"], {})
                              if k in ("set", "plate") else shot_state(s, tk["target"]).get("tries", {}))
                        key = "tries" if k in ("set", "plate") else k
                        if tr.get(key, 0) > 0:
                            tr[key] -= 1
                elif rc == 0 and s.get("llm_down"):
                    event("info", f"the LLM provider answers again after "
                                  f"{(now() - s['llm_down']['since']) / 60:.0f} min; agents resume", director=False)
                    s.pop("llm_down", None)
            except Exception as e:
                rc, cost, tok = -1, 0, 0
                tk.update(status=f"error {e}"[:200], ended=now())
            led = s.setdefault("ledger", {})
            led["usd"] = round(led.get("usd", 0) + cost, 4)
            led["tokens"] = led.get("tokens", 0) + tok
            if tk["kind"] == "director":
                s["director_busy"] = False

    # ---- render queue
    def pump_renders(self, s):
        jobs = s.setdefault("jobs", {})
        inflight = [k for k, j in jobs.items() if j["status"] == "submitted"]
        pending = sorted((j.get("priority", 5), j["queued"], k) for k, j in jobs.items() if j["status"] == "pending")
        if (now() - s.get("started", now())) / 3600 >= 0.75 * HOURS:
            # late in the budget: breadth-first, one take of every shot before a second take of any
            # (stfull1: 3 takes x 26 shots queued with 40 min left -> 22 renders done, 6 shots covered)
            have = {}
            for j in jobs.values():
                if j["status"] != "pending" and not str(j["status"]).startswith(("failed", "error")):
                    have[j.get("shot")] = have.get(j.get("shot"), 0) + 1
            rank, seen = {}, {}
            for p in pending:
                sh_ = jobs[p[2]].get("shot")
                rank[p[2]] = have.get(sh_, 0) + seen.get(sh_, 0)
                seen[sh_] = seen.get(sh_, 0) + 1
            pending.sort(key=lambda p: (rank[p[2]], p[0], p[1]))
        for _, _, k in pending[:max(0, MAX_INFLIGHT - len(inflight))]:
            j = jobs[k]
            try:
                if FAKE:
                    j.update(status="submitted", rid=f"fake-{k}", submitted=now())
                    continue
                r = _http("POST", f"{H3}/v1/videos", h3_body(j), timeout=300)
                if not r.get("id"):
                    raise Fail(f"pool did not accept: {str(r)[:200]}")
                j.update(status="submitted", rid=r["id"], submitted=now())
            except Exception as e:
                j["errors"] = j.get("errors", 0) + 1
                if j["errors"] >= 3:
                    j.update(status="failed", error=str(e)[:300])
                    self.take_failed(s, j)
        for k in inflight:
            j = jobs[k]
            try:
                if FAKE:
                    if now() - j["submitted"] < 1:
                        continue
                    _fake_video(j["seconds"], j["out"], j["seed"])
                    st_ = "completed"
                else:
                    sj = _http("GET", f"{H3}/v1/videos/{j['rid']}", timeout=30)
                    st_ = sj.get("status")
                    if sj.get("error"):
                        j["error"] = str(sj.get("error"))[:300]
                    if st_ in ("completed", "succeeded", "done"):
                        b = _http("GET", f"{H3}/v1/videos/{j['rid']}/content", timeout=600, raw=True)
                        os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
                        open(j["out"], "wb").write(b)
                if st_ in ("completed", "succeeded", "done"):
                    j.update(status="done", done=now())
                    led = s.setdefault("ledger", {})
                    led["gpu_s"] = led.get("gpu_s", 0) + (j["done"] - j["submitted"])   # upper bound (queue incl.)
                    self.take_rendered(s, j)
                elif st_ in ("failed", "error", "cancelled"):
                    j.update(status="failed", error=j.get("error") or st_)
                    self.take_failed(s, j)
                    errs = [x.get("error") for x in jobs.values() if x["status"] == "failed"][-3:]
                    if len(errs) == 3 and len(set(errs)) == 1 and s.get("told_render_error") != errs[0]:
                        s["told_render_error"] = errs[0]
                        event("blocked", f"the last 3 renders failed with the same error: {errs[0]}")
            except Exception as e:
                j["poll_errors"] = j.get("poll_errors", 0) + 1
                if j["poll_errors"] > 60:
                    j.update(status="failed", error=str(e)[:300])
                    self.take_failed(s, j)

    def take_rendered(self, s, j):
        ss = shot_state(s, j["shot"])
        tk = ss["takes"][j["take"]]
        tk["status"] = "post"
        t = timeline()
        shot = shot_of(t, j["shot"])
        self.futs_post = getattr(self, "futs_post", {})
        self.futs_post[(j["shot"], j["take"])] = self.post_pool.submit(post_take, shot, dict(tk))

    def take_failed(self, s, j):
        ss = shot_state(s, j["shot"])
        ss["takes"][j["take"]].update(status="failed", problems=[f"render failed: {j.get('error')}"])

    def harvest_post(self, s):
        for key, f in list(getattr(self, "futs_post", {}).items()):
            if not f.done():
                continue
            del self.futs_post[key]
            sid, tid = key
            ss = shot_state(s, sid)
            try:
                rec = f.result()
                rec["status"] = "checked"
            except Exception as e:
                rec = dict(ss["takes"][tid], status="checked", problems=[f"post-processing failed: {str(e)[:200]}"])
            ss["takes"][tid] = rec
            wjson(P("shots", sid, "takes", f"{tid}.json"), rec)

    # ---- stage machinery
    def try_task(self, s, ss, kind, sid):
        """start a shot task; a task that ended without its result is retried once, then the director is told"""
        if self.llm_paused(s):
            return False
        n = ss.get("tries", {}).get(kind, 0)
        if n >= 2:
            if not ss.get("blocked"):
                ss["blocked"] = kind
                event("blocked", f"{sid}: the {kind} task ended twice without its result; the shot waits for you "
                                 f"(studio retake / accept / timeline set)", shot=sid)
            return False
        ss.setdefault("tries", {})[kind] = n + 1
        self.start_task(s, kind, sid)
        return True

    def advance_shots(self, s, t):
        """start the next task of each shot when its inputs are ready"""
        stage = s.get("stage")
        free = MAX_TASKS - len(self.running(s))
        if self.llm_paused(s):
            free = 0
        if stage == "book":
            for set_ in sorted({x["set"] for x in t["shots"] if x.get("set")}):
                if not set_cfg(set_).get("blockout"):
                    continue
                angles = sorted({x["plate"] for x in t["shots"] if x.get("set") == set_ and x.get("plate")})
                if all(os.path.exists(set_render(set_, g)) for g in angles) or self.running(s, "set", set_):
                    continue
                ps = s.setdefault("plates", {}).setdefault("set:" + set_, {"tries": 0})
                if ps["tries"] >= 2 or free <= 0:
                    if ps["tries"] >= 2 and not ps.get("told"):
                        ps["told"] = True
                        event("blocked", f"set {set_}: the blockout still lacks renders of {angles} after 2 tasks")
                    continue
                ps["tries"] += 1
                self.start_task(s, "set", set_)
                free -= 1
            for x in t["shots"]:
                if x.get("plate") and x.get("set"):
                    key = f"{x['set']}/{x['plate']}"
                    if os.path.exists(plate_path(x["set"], x["plate"])) or self.running(s, "plate", key):
                        continue
                    if set_cfg(x["set"]).get("blockout") and not os.path.exists(set_render(x["set"], x["plate"])):
                        continue      # the plate is restyled from the blockout render: wait for it
                    ps = s.setdefault("plates", {}).setdefault(key, {"tries": 0})
                    if ps["tries"] >= 2 or free <= 0:
                        if ps["tries"] >= 2 and not ps.get("told"):
                            ps["told"] = True
                            event("blocked", f"plate {key} still not approved after 2 tasks: make or approve it yourself")
                        continue
                    ps["tries"] += 1
                    self.start_task(s, "plate", key)
                    free -= 1
            # spare slots key the shots whose plate is already approved (stfull1: the exterior plates were done at
            # 2.0 h but keying waited for the tank set until 5.0 h). Shooting still waits for the storyboard.
            for x in sorted(t["shots"], key=lambda x: x.get("priority", 5)):
                if free <= 0:
                    break
                sid = x["id"]
                ss = shot_state(s, sid)
                if (x.get("mode", "fl2va") != "fl2va" or x.get("continues") or ss["stage"] not in ("new", "key")
                        or ss.get("blocked") or self.running(s, target=sid)
                        or os.path.exists(P("shots", sid, "key", "key.png"))
                        or not (x.get("set") and x.get("plate") and os.path.exists(plate_path(x["set"], x["plate"])))):
                    continue
                ss["stage"] = "key"
                free -= self.try_task(s, ss, "key", sid)
            return
        if stage not in ("storyboard", "shoot", "review"):
            return
        for x in sorted(t["shots"], key=lambda x: x.get("priority", 5)):
            if free <= 0:
                break
            sid = x["id"]
            ss = shot_state(s, sid)
            if self.running(s, target=sid) or ss.get("blocked"):
                continue
            sd = P("shots", sid)
            has_key = os.path.exists(f"{sd}/key/key.png")
            needs_key = x.get("mode", "fl2va") == "fl2va" and not x.get("continues")
            st_ = ss["stage"]
            if st_ in ("new", "key"):
                if needs_key and not has_key:
                    ss["stage"] = "key"
                    free -= self.try_task(s, ss, "key", sid)
                    continue
                ss["stage"] = st_ = "keyed"
            if st_ == "keyed":
                if not (s.get("storyboard_ok") and stage in ("shoot", "review")):
                    continue
                if x.get("continues") and not os.path.exists(P("shots", x["continues"], "pick.json")):
                    continue
                ss["stage"] = st_ = "shoot"
                ss["round"] = ss.get("round", 0) + 1
                ss.get("tries", {}).pop("shoot", None)
            if st_ == "shoot":
                if ss.get("submitted_round") == ss.get("round"):
                    ss["stage"] = st_ = "rendering"
                    ss.get("tries", {}).pop("shoot", None)
                else:
                    free -= self.try_task(s, ss, "shoot", sid)
                    continue
            if st_ == "rendering":
                cur = [v for v in ss["takes"].values() if v.get("round") == ss["round"]]
                if cur and all(v.get("status") in ("checked", "failed") for v in cur):
                    if all(v.get("status") == "failed" for v in cur):
                        err = cur[-1].get("problems", ["?"])[0]
                        ss["history"] = ss.get("history", []) + [f"round {ss['round']}: every render failed ({err})"]
                        if ss["round"] >= MAX_ROUNDS:
                            ss["blocked"] = "renders"
                            event("blocked", f"{sid}: every render failed in round {ss['round']} ({err})", shot=sid)
                        else:
                            ss["stage"] = "keyed"
                        continue
                    ss["stage"] = st_ = "pick"
                    ss.get("tries", {}).pop("pick", None)
                else:
                    continue
            if st_ == "pick":
                if os.path.exists(P("shots", sid, "pick.json")):
                    ss["stage"] = "picked"
                    continue
                free -= self.try_task(s, ss, "pick", sid)

    def maybe_cut(self, s, t):
        if s.get("stage") not in ("shoot", "review"):
            return
        picks = {x["id"]: rjson(P("shots", x["id"], "pick.json")) for x in t["shots"]}
        if not all(picks.values()):
            return
        sig = json.dumps([picks[x["id"]] for x in t["shots"]] + [t.get("title_s"), t.get("end_s"), t.get("music")], sort_keys=True)
        c = s.get("cut") or {}
        if c.get("sig") == sig or getattr(self, "futs_cut", None):
            return
        s["cut_building"] = True
        self.futs_cut = self.pool.submit(build_cut, t, picks)
        s["cut_sig_pending"] = sig

    def harvest_cut(self, s):
        f = getattr(self, "futs_cut", None)
        if not f or not f.done():
            return
        self.futs_cut = None
        s["cut_building"] = False
        try:
            c = f.result()
            c["sig"] = s.pop("cut_sig_pending", None)
            s["cut"] = c
            if s.get("stage") == "shoot":
                s["stage"] = "review"
                s["stage_t"] = now()
                s.setdefault("stage_log", []).append(["review", now()])
            event("cut", f"cut built: {c['file']} {c['duration']} s, lines heard {c.get('lines_found')}/{c.get('lines_total')}; "
                         f"storyboard {c.get('storyboard')}")
        except Exception as e:
            s.pop("cut_sig_pending", None)
            s["cut"] = dict(s.get("cut") or {}, error=str(e)[:300])
            event("cut", f"building the cut failed: {str(e)[:300]}")

    def maybe_scan(self, s):
        """v2.6: the stage's scans start whenever what they check changed (physics: plates in book, keyframes in
        storyboard, picked takes in shoot/review, only the changed ones; logic: the whole storyboard once every
        keyframe is in, every new cut). Their confirmed major findings block the stage's gate."""
        self.scans = getattr(self, "scans", {})
        t = None
        for scope in SCAN_STAGE.get(s.get("stage"), []):
            if scope in self.scans or len(self.scans) >= MAX_SCANS:
                continue
            cut = None
            if scope == "cut":
                c = s.get("cut") or {}
                if not c.get("sig") or c.get("error"):
                    continue
                sig, cut = c["sig"], {"sig": c["sig"], "file": c.get("file")}
            else:
                t = t or timeline()
                if scope == "board" and any(x.get("mode", "fl2va") == "fl2va" and not x.get("continues")
                                            and not os.path.exists(P("shots", x["id"], "key", "key.png")) for x in t["shots"]):
                    continue
                sig = scan_sig(scope, t)
                if sig == "[]":
                    continue                      # nothing to check yet
            rec = (faults_db().get("scans") or {}).get(scope) or {}
            if rec.get("sig") == sig and rec.get("complete"):
                continue
            key = f"{scope}:{hashlib.sha1(sig.encode()).hexdigest()[:12]}"
            if s.get("scan_tries", {}).get(key, 0) >= 2:
                continue
            s.setdefault("scan_tries", {})[key] = s.get("scan_tries", {}).get(key, 0) + 1
            self.scans[scope] = self.pool.submit(run_scan, scope, cut)

    def harvest_scan(self, s):
        self.scans = getattr(self, "scans", {})
        for scope, f in list(self.scans.items()):
            if not f.done():
                continue
            del self.scans[scope]
            try:
                rec = f.result()
                maj = open_faults(scope)
                new = set(rec.get("new_ids") or [])
                fresh = [x for x in maj if x["id"] in new]
                older = [x for x in maj if x["id"] not in new]
                cur = rec.get("sig") == ((s.get("cut") or {}).get("sig") if scope == "cut" else scan_sig(scope))
                unc = unconfirmed(scope, new)
                what = f" of {', '.join(rec['checked'])}" if rec.get("checked") else ""
                event("faults", f"{SCANS[scope]['name']} scan{what}{'' if cur else ' (things changed while it ran; the changed ones are checked next)'}: "
                                f"{len(fresh)} new confirmed major physical/cause-and-effect findings to fix"
                      + (": " + " | ".join(fault_lines(fresh, 6)) if fresh else " (none)")
                      + (f"; still open from earlier scans: {len(older)} (" + ", ".join(f"{x['id']} {x.get('shot')}" for x in older[:8]) + ")" if older else "")
                      + (f"; {len(unc)} more not confirmed by a second look (advice): " + " | ".join(
                          f"{x['shot']}: {str(x.get('what'))[:100]}" for x in unc[:4]) if unc else "")
                      + (f"; errors: {rec['errors']}" if rec.get("errors") else ""),
                      director=bool(maj) or not rec.get("complete"))
            except Fail as e:
                if "already running" not in str(e):
                    event("faults", f"{scope} scan failed: {str(e)[:300]}")
            except Exception as e:
                event("faults", f"{scope} scan failed: {str(e)[:300]}")

    def needs_director(self, s):
        """the stage cannot move on without the director"""
        st_ = s.get("stage")
        t = rjson(TL)
        if st_ == "development":
            return "write the timeline, look.md and set rules, then studio advance"
        if not t:
            return None
        if st_ == "book" and not self.running(s, "plate"):
            return "plate tasks are done: look at studio book sheet, fix or approve plates, then studio advance"
        if st_ == "storyboard" and not self.running(s, "key") and not s.get("storyboard_ok"):
            return "keyframe tasks are done: read the storyboard (studio storyboard), send back or approve"
        return None

    def director(self, s, t_ok):
        if s.get("director_busy") or s.get("stage") == "done" or self.llm_paused(s):
            return
        evs = unread_events(s)
        last = s.get("director_last", 0)
        why = None
        if s.get("director_turns", 0) == 0:
            why = "start"
        elif evs:
            # batch: wake when an event is older than 60 s or important
            if any(e["kind"] in ("blocked", "cut", "stage", "budget", "question") for e in evs) or now() - evs[0]["t"] > 60:
                why = "events"
        elif self.needs_director(s) and now() - last > 120:
            why = "your stage is waiting for you: " + self.needs_director(s)
        elif now() - last > HEARTBEAT_MIN * 60:
            why = "heartbeat"
        if not why:
            return
        seen_before = s.get("dir_seen", 0)
        unread_events(s, mark=True)
        s["director_busy"] = True
        s["director_turns"] = s.get("director_turns", 0) + 1
        s["director_last"] = now()
        ev_txt = "\n".join(f"- {hm(e['t'])} [{e['kind']}{' ' + e['shot'] if e.get('shot') else ''}] {e['text']}" for e in evs) or "(none)"
        dec = open(P("decisions.md")).read()[-3000:] if os.path.exists(P("decisions.md")) else "(none yet)"
        prompt = (f"DIRECTOR TURN {s['director_turns']} ({why}) at {hm()}, {elapsed_h(s):.2f} of {HOURS} h used.\n\n"
                  f"## Events since your last turn\n{ev_txt}\n\n## Board\n{board_text()}\n\n"
                  f"## Your recent decisions (decisions.md, tail)\n{dec}\n\n"
                  "Act on this (studio commands), write one line per decision with `studio decide \"...\"`, then end "
                  "your turn. You will be woken again on the next events or in 30 minutes.")
        tid = self.start_task(s, "director", "director", prompt=prompt, timeout_min=TURN_MIN)
        s["tasks"][tid]["seen_before"] = seen_before

    def budget(self, s, t):
        e = elapsed_h(s)
        for mark in (0.5, 0.75, 0.9):
            if e >= HOURS * mark and mark not in s.setdefault("budget_marks", []):
                s["budget_marks"].append(mark)
                event("budget", f"{int(mark * 100)}% of the {HOURS} h used ({s.get('stage')})")
        if e >= HOURS and s.get("stage") != "done":
            self.finish(s, t, "time up")

    def finish(self, s, t, result):
        c = s.get("cut") or {}
        picks = {x["id"]: rjson(P("shots", x["id"], "pick.json")) for x in t.get("shots", [])}
        if t.get("shots") and all(picks.values()):
            sig = json.dumps([picks[x["id"]] for x in t["shots"]] + [t.get("title_s"), t.get("end_s"), t.get("music")], sort_keys=True)
            if c.get("sig") != sig:      # picks changed since the last cut: the film must be the last picks
                f = getattr(self, "futs_cut", None)
                try:
                    if f and s.get("cut_sig_pending") == sig:
                        c = f.result(timeout=1800)
                    else:
                        c = build_cut(t, picks)
                    c["sig"] = sig
                    s["cut"] = c
                    event("cut", "final cut rebuilt from the last picks", director=False)
                except Exception as e:
                    event("cut", f"final cut from the last picks failed ({str(e)[:200]}): keeping the previous cut", director=False)
                self.futs_cut = None
                s["cut_building"] = False
                s.pop("cut_sig_pending", None)
        if c.get("file") and os.path.exists(c["file"]) and file_sha(c["file"]) != c.get("sha"):
            event("cut", "cut/film.mp4 was changed outside the cut builder: rebuilt from the picks", director=False)
            c = {}
        if not c.get("file") or not os.path.exists(c.get("file", "")):
            try:   # emergency cut: missing shots become their keyframe (or black)
                c = build_cut(t, {x["id"]: rjson(P("shots", x["id"], "pick.json")) for x in t.get("shots", [])}, fill=True)
                s["cut"] = c
            except Exception as e:
                event("cut", f"final emergency cut failed: {e}", director=False)
        os.makedirs(P("final"), exist_ok=True)
        for f in (c.get("file"), P("cut", "edit.json"), P("timeline.json"), P("decisions.md"), P("board.md")):
            if f and os.path.exists(f):
                shutil.copy(f, P("final"))
        s["stage"] = "done"
        s["result"] = result
        s["ended"] = now()
        s.setdefault("stage_log", []).append(["done", now()])
        left = open_faults()
        if left:
            decision(f"finished with {len(left)} open physics/logic findings: " + " | ".join(fault_lines(left, 10)))
        event("stage", f"film finished ({result})" + (f"; {len(left)} physics/logic findings still open" if left else ""),
              director=False)

    def tick(self):
        with edit_state() as s:
            s.setdefault("started", now())
            s.setdefault("stage", "development")
            s.setdefault("stage_t", s.get("started", now()))
            self.harvest_tasks(s)
            self.harvest_post(s)
            self.harvest_cut(s)
            self.harvest_scan(s)
            t = rjson(TL)
            if s["stage"] != "done":
                self.pump_renders(s)
                if t:
                    self.advance_shots(s, t)
                    self.maybe_cut(s, t)
                    self.maybe_scan(s)
                self.director(s, bool(t))
                self.budget(s, t or {"shots": []})
                if s.get("finish_requested") and s["stage"] != "done":
                    self.finish(s, t or {"shots": []}, s["finish_requested"])
        write_board()

    def run(self):
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        with edit_state() as s:      # restart: tasks of a previous daemon are gone
            for k, v in s.get("tasks", {}).items():
                if v["status"] == "running":
                    v["status"] = "lost (daemon restart)"
            s["director_busy"] = False
            for sid, ss in s.get("shots", {}).items():
                for tk in ss.get("takes", {}).values():
                    if tk.get("status") == "post":
                        tk["status"] = "rendered"
        # re-run post-processing for takes that were rendered but not checked
        self.futs_post = {}
        for sid, ss in state().get("shots", {}).items():
            for tid, tk in ss.get("takes", {}).items():
                if tk.get("status") == "rendered":
                    self.futs_post[(sid, tid)] = self.post_pool.submit(post_take, shot_of(timeline(), sid), dict(tk))
        while not self.stop:
            try:
                self.tick()
            except Exception as e:
                import traceback
                event("daemon", f"tick error {type(e).__name__}: {e} {traceback.format_exc()[-800:]}", director=False)
            if state().get("stage") == "done" and not self.futs:
                break
            time.sleep(5)


# ------------------------------------------------------------------------------------------------------------ cut
def card(text, sub, out_path):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (1920, 1080), (8, 8, 10))
    dr = ImageDraw.Draw(im)
    def font(sz):
        for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/dejavu/DejaVuSerif.ttf"):
            if os.path.exists(f):
                return ImageFont.truetype(f, sz)
        return ImageFont.load_default()
    for txt, sz, y in ((text, 72, 470), (sub, 36, 580)):
        if txt:
            f = font(sz)
            w = dr.textlength(txt, font=f)
            dr.text(((1920 - w) / 2, y), txt, font=f, fill=(225, 225, 225))
    im.save(out_path)
    return out_path


def still_clip(image, seconds, out_path):
    sh(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-loop", "1", "-i", image, "-f", "lavfi", "-i",
        "anullsrc=r=48000:cl=stereo", "-t", f"{seconds:.3f}", "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=24",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out_path], check=True)
    return out_path


def build_cut(t, picks, fill=False):
    """timeline + picks -> cut/film.mp4 via film_edit (deterministic)"""
    cd = P("cut")
    os.makedirs(cd, exist_ok=True)
    segs = []
    takes = state().get("shots", {})
    for x in t["shots"]:
        pk = picks.get(x["id"])
        if pk:
            # provenance: a shot in the cut is a take the render queue made and the machine checked, nothing else
            tk = takes.get(x["id"], {}).get("takes", {}).get(pk.get("take"), {})
            if tk.get("status") != "checked" or os.path.realpath(pk["file"]) != os.path.realpath(tk.get("file", "")):
                raise Fail(f"{x['id']}: the pick is not a checked take of the render queue ({pk.get('file')})")
            segs.append({"id": x["id"], "file": pk["file"], "in": pk["in"], "out": round(pk["in"] + float(x["dur"]), 4),
                         "transition": x.get("transition", "cut")})
        elif fill:
            # time-up fallback, best first: an unpicked machine-checked take, the keyframe, the plate, black
            ok = [tk for tk in takes.get(x["id"], {}).get("takes", {}).values()
                  if tk.get("status") == "checked" and os.path.exists(tk.get("file", ""))
                  and float(tk.get("duration") or 0) >= float(x["dur"]) - 0.05]
            if ok:
                tk = max(ok, key=lambda k: (bool(k.get("voice_ok", True)), bool(k.get("identity_ok", True)),
                                            -len(k.get("problems") or [])))
                segs.append({"id": x["id"], "file": tk["file"], "in": 0.0, "out": float(x["dur"]), "transition": "cut"})
                continue
            key = P("shots", x["id"], "key", "key.png")
            plate = plate_path(x["set"], x["plate"]) if x.get("set") and x.get("plate") else ""
            img = (key if os.path.exists(key) else plate if plate and os.path.exists(plate)
                   else card("", "", os.path.join(cd, "black.png")))
            f = still_clip(img, float(x["dur"]), os.path.join(cd, f"fill_{x['id']}.mp4"))
            segs.append({"id": x["id"], "file": f, "in": 0.0, "out": float(x["dur"]), "transition": "cut"})
        else:
            raise Fail(f"{x['id']} has no pick")
    edit = {"segments": segs, "crf": 19, "jobs": 2, "fit": "fill"}   # takes are 1344x768: crop 1%, no side bars
    title = t.get("title") or {}
    if t.get("title_s"):
        img = title.get("image") or card(title.get("text", ""), title.get("sub", ""), os.path.join(cd, "title.png"))
        edit["title"] = {"image": img, "seconds": float(t["title_s"]), "fade": 0.7}
    if t.get("end_s"):
        end = t.get("end") or {}
        img = end.get("image") or card(end.get("text", "To be continued..."), end.get("sub", ""), os.path.join(cd, "end.png"))
        edit["credits"] = {"image": img, "seconds": float(t["end_s"]), "fade": 0.7}
    if t.get("music"):
        edit["music"] = t["music"]
    wjson(os.path.join(cd, "edit.json"), edit)
    outp = os.path.join(cd, "film.mp4")
    tmp = os.path.join(cd, "film.new.mp4")
    # `film assemble` encodes on an L40's video engine as a gpulake job (another machine) and only falls back to
    # 2 CPU threads here when no L40 is free. The CPU encode on this shared host took 50 min for 40 s in stpilot2.
    # (fake runs too: a 1080p CPU encode on hopper stalls in kernel page reclaim when the host is short of memory)
    p = sh(FILM + ["assemble", "--edit", os.path.join(cd, "edit.json"), "--out", tmp], timeout=5400)
    if p.returncode or not os.path.exists(tmp):
        raise Fail(f"assemble failed: {(p.stderr or p.stdout)[-600:]}")
    try:
        enc = json.loads(p.stdout[p.stdout.index("{"):]).get("encoder", "")
    except (ValueError, AttributeError):
        enc = ""
    if enc and "CPU" in enc:
        event("cut", f"cut encoded on CPU: {enc[:200]}")
    os.replace(tmp, outp)
    shutil.rmtree(os.path.join(cd, "tmp"), ignore_errors=True)
    rec = {"file": outp, "duration": round(probe(outp)["duration"], 3), "t": now(), "sha": file_sha(outp)}
    if not FAKE and master_lines():
        sp = film("speech", outp, "--script", LINES, timeout=3600)
        rec.update(lines_found=sp.get("lines_found"), lines_total=sp.get("lines_total"),
                   missing=[x.get("text") for x in (sp.get("lines") or []) if not x.get("found")])
    sh([sys.executable, FILM_EDIT, "storyboard", os.path.join(cd, "edit.json"), os.path.join(cd, "board")], timeout=1800)
    rec["storyboard"] = sorted(glob.glob(os.path.join(cd, "board", "*.jpg")))[:6]
    return rec


def _font(sz):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default(sz)


def storyboard_sheet():
    """every shot's keyframe in timeline order, with id, length and first line: one look at the whole film"""
    from PIL import Image, ImageDraw
    t = timeline()
    W, H, cols = 384, 216, 5
    tiles = []
    for x in t["shots"]:
        k = P("shots", x["id"], "key", "key.png")
        if not os.path.exists(k) and x.get("plate") and x.get("set"):
            k = plate_path(x["set"], x["plate"])          # ref2va shots: their plate
        im = Image.open(k).convert("RGB").resize((W, H)) if os.path.exists(k) else Image.new("RGB", (W, H), (30, 30, 30))
        cap = Image.new("RGB", (W, 40), (0, 0, 0))
        dr = ImageDraw.Draw(cap)
        fnt = _font(13)
        ln = (x.get("lines") or [{}])[0]
        dr.text((4, 2), f"{x['id']} {x['dur']}s {x.get('set')}/{x.get('plate') or x.get('mode')}", fill=(255, 255, 0), font=fnt)
        dr.text((4, 20), (f"{ln.get('speaker', '')}: {ln.get('text', '')}" if ln else x.get("action", ""))[:60], fill=(230, 230, 230), font=fnt)
        tile = Image.new("RGB", (W, H + 40))
        tile.paste(im, (0, 0))
        tile.paste(cap, (0, H))
        tiles.append(tile)
    pages, per = [], cols * 4
    for pi in range(0, len(tiles), per):
        chunk = tiles[pi:pi + per]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (W * cols, (H + 40) * rows), (12, 12, 12))
        for i, tl in enumerate(chunk):
            sheet.paste(tl, ((i % cols) * W, (i // cols) * (H + 40)))
        pth = P("cut", f"storyboard_{pi // per + 1}.jpg")
        os.makedirs(P("cut"), exist_ok=True)
        sheet.thumbnail((1600, 1600))
        sheet.save(pth, quality=85)
        pages.append(pth)
    return pages


# ------------------------------------------------------------------------------------------------------ commands
def need_stage(*ok):
    st_ = state().get("stage", "development")
    if st_ not in ok:
        raise Fail(f"this command is for stage {'/'.join(ok)}; the film is in {st_}")


def cmd_init(a):
    """host-side seed -> lines.json from the screenplay (once)"""
    if not os.path.exists(LINES):
        src = a.screenplay or P("screenplay.md")
        ls = lines_from_screenplay(src) if os.path.exists(src) else []
        wjson(LINES, ls)
    os.makedirs(P("book", "sets"), exist_ok=True)
    if not os.path.exists(P("script.json")):      # the film tools' default script (critic transcripts, speech)
        wjson(P("script.json"), {"lines": master_lines()})
    out({"lines": len(master_lines()), "cast": cast_ids()})


def cmd_board(a):
    print(write_board())


def cmd_timeline(a):
    if a.tlcmd == "check":
        t = timeline()
        probs, _ = check_timeline(t, need_book=state().get("stage") not in ("development", "book"))
        out({"ok": not probs, "problems": probs, "shots": len(t["shots"]),
             "seconds": round(sum(float(x["dur"]) for x in t["shots"]) + cards(t), 3)})
    elif a.tlcmd == "show":
        t = timeline()
        out(shot_of(t, a.id) if a.id else t)
    elif a.tlcmd == "set":
        with locked():
            t = timeline()
            x = shot_of(t, a.id)
            for kv in a.kv:
                k, _, v = kv.partition("=")
                try:
                    x[k] = json.loads(v)
                except ValueError:
                    x[k] = v
            wjson(TL, t)
        out({"ok": True, "shot": x})
    elif a.tlcmd == "lines":
        out({"lines": master_lines()})


def cmd_book(a):
    if a.bkcmd == "plate":
        rules = P("book", "sets", a.set, "rules.md")
        if not os.path.exists(rules):
            raise Fail(f"write {rules} first (what the place is and is not)")
        refs = list(a.ref or [])
        if len(refs) > 4:
            raise Fail("at most 4 references")
        prompt = open(a.prompt_file).read()
        seeds = [random.randint(1, 2 ** 31 - 1) for _ in range(a.seeds)]
        outs = flux_many(prompt, refs, a.size, seeds, P("book", "sets", a.set, "cand", f"{a.angle}_{{seed}}.png"))
        out({"candidates": outs, "look_at": [view(o) for o in outs],
             "next": "open the look_at previews with the read tool (not the PNGs); then studio book review SET ANGLE FILE (the PNG)"})
    elif a.bkcmd == "review":
        note = plate_note(a.set, a.angle)
        n = a.n
        cast = a.cast or cand_cast(a.set, a.file)
        env = ground_env(a.set, cast)
        # the set's other approved angles: the critics say how this plate differs from them (advice, not the verdict)
        others = [f for f in sorted(glob.glob(P("book", "sets", a.set, "plates", "*.png")))
                  if os.path.basename(f) != f"{a.angle}.png"][:4]
        oth = ["--others", *others] if others else []
        with cf.ThreadPoolExecutor(min(n, 2)) as ex:
            res = list(ex.map(lambda _: film("critic", a.file, "--focus", "plate", "--note", note, *oth, timeout=1800,
                                             env=env), range(n)))
        verdicts = [str(r.get("verdict", "")).lower() for r in res]
        passes = sum(1 for v in verdicts if v.startswith("pass"))
        rec = {"file": a.file, "passes": passes, "of": n, "pass": passes * 2 > n, "cast_shown": cast,
               "faults": [r.get("faults") or r.get("notes") or r.get("error") for r in res],
               "advice": "the review is advice: fix the major faults you can, then approve; the approval records "
                         "what is left (physics and cause-and-effect are checked again on the keyframes and the cut)"}
        if others:
            sp = sorted(float(r["scores"]["same_place"]) for r in res
                        if isinstance(r.get("scores"), dict) and isinstance(r["scores"].get("same_place"), (int, float)))
            rec["other_angles"] = [os.path.basename(f)[:-4] for f in others]
            rec["same_place"] = sp[len(sp) // 2] if sp else None
            rec["consistency"] = [c for r in res for c in (r.get("consistency") or []) if isinstance(c, dict)][:12]
            rec["consistency_note"] = ("differences from the set's other approved angles (advice: the verdict ignores "
                                       "them; fix them if a viewer would see a different place)")
        wjson(a.file + ".review.json", rec)
        out(rec)
    elif a.bkcmd == "approve":
        rv = rjson(a.file + ".review.json") or {}
        if not rv and not (a.override and len(a.override) >= 20):
            raise Fail("not reviewed: run studio book review first (advice), or --override \"why\" (20+ chars) for a "
                       "picture reviewed elsewhere (e.g. in planning)")
        left = [f"{f.get('what', '')}"[:140] for fl in (rv.get("faults") or []) if isinstance(fl, list)
                for f in fl if isinstance(f, dict) and f.get("severity") == "major"][:6]
        dst = plate_path(a.set, a.angle)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(a.file, dst)
        decision(f"plate {a.set}/{a.angle} = {a.file}" + (f" (override: {a.override})" if a.override else "")
                 + (f"; review passes {rv.get('passes')}/{rv.get('of')}; major faults the critics named: " + " | ".join(left)
                    if rv and left else ""))
        diff = [f"{c.get('angle', '?')}: {c.get('what', '')}"[:160] for c in (rv.get("consistency") or [])][:4]
        if diff:   # the director sees it (consistency is the director's call, not a gate)
            event("plate", f"plate {a.set}/{a.angle} approved; critics see differences from the other angles "
                           f"(same_place {rv.get('same_place')}/10): " + " | ".join(diff))
        else:
            event("plate", f"plate {a.set}/{a.angle} approved" + (f"; major faults the critics named: {' | '.join(left[:3])}"
                                                               if rv and left else ""), director=bool(rv and left))
        out({"ok": True, "plate": dst})
    elif a.bkcmd == "sheet":
        from PIL import Image
        ims = []
        for st_ in book_sets():
            ims += sorted(glob.glob(P("book", "sets", st_, "plates", "*.png")))
        ims += [P("cast", c, "front.png") for c in cast_ids()]
        W, H, cols = 480, 270, 4
        rows = max(1, (len(ims) + cols - 1) // cols)
        sheet = Image.new("RGB", (W * cols, H * rows), (10, 10, 10))
        for i, p_ in enumerate(ims):
            im = Image.open(p_).convert("RGB")
            im.thumbnail((W, H))
            sheet.paste(im, ((i % cols) * W, (i // cols) * H))
        os.makedirs(P("book"), exist_ok=True)
        sheet.thumbnail((1600, 1600))
        sheet.save(P("book", "sheet.jpg"), quality=85)
        out({"sheet": P("book", "sheet.jpg"), "pictures": ims})


def set_cfg(set_):
    return rjson(P("book", "sets", set_, "set.json"), {}) or {}


def set_render(set_, angle):
    return P("book", "sets", set_, "render", f"{angle}.png")


def set_refs(set_):
    """the real photos of a set: book/sets/SET/refs/* (the critics see them as ref_set_SET.jpg)"""
    return sorted(f for f in glob.glob(P("book", "sets", set_, "refs", "*"))
                  if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.endswith(".view.jpg"))


def ref_subjects(paths):
    """reference subjects (folder names under /work/refs or /work/bible/refs) of a list of reference paths"""
    out_ = set()
    for r in paths or []:
        r = r if r.startswith("/") else P(r)
        for root in (P("refs"), P("bible", "refs")):
            if r.startswith(root + "/"):
                out_.add(r[len(root) + 1:].split("/")[0])
    return out_


def ground_env(set_, cast=()):
    """what a plate critic is shown: the set's own photos, the subjects the set lists (set.json "refs") and those its
    shots list, and the cast sheets of the people in the picture only (none for an empty place)"""
    d = P("book", "sets", set_, "refs")
    subj = set(set_cfg(set_).get("refs") or [])
    for x in (rjson(TL) or {}).get("shots", []):
        if x.get("set") == set_:
            subj |= ref_subjects(x.get("refs"))
    env = {"FILM_GROUND_ONLY": ",".join(sorted(subj)), "FILM_GROUND_CAST": ",".join(cast or [])}
    if os.path.isdir(d):
        env["FILM_GROUND_DIRS"] = f"set_{set_}={d}"
    return env


def cand_cast(set_, path):
    """the cast a plate candidate was made with (studio set restyle --cast), from restyles.jsonl"""
    ap = os.path.abspath(path)
    for r in jsonl(P("book", "sets", set_, "restyles.jsonl")):
        if r.get("out") == ap:
            return r.get("cast") or []
    return []


def set_locked(set_):
    """a blockout set is locked when `studio set lock` accepted its current renders (scene.py unchanged since)"""
    c = set_cfg(set_)
    lk = c.get("locked") or {}
    sc = P("book", "sets", set_, "scene.py")
    return bool(lk) and os.path.exists(sc) and lk.get("scene_sha") == file_sha(sc)


def plate_note(set_, angle):
    """what the reviewer judges a plate against: this angle's own description and the NEVER lists, not the whole set"""
    rules = open(P("book", "sets", set_, "rules.md")).read()
    paras = re.split(r"\n(?=\s*[-*] |\n|#)", rules)
    mine = [p_.strip() for p_ in paras if re.search(rf"\b{re.escape(angle)}\b", p_)]
    never = re.search(r"#+\s*NEVER[^\n]*\n(.*?)(?=\n#|\Z)", rules, re.S)
    look = open(P("book", "look.md")).read() if os.path.exists(P("book", "look.md")) else ""
    lnever = re.search(r"#+\s*NEVER[^\n]*\n(.*?)(?=\n#|\Z)", look, re.S)
    return (f"Set plate '{set_}/{angle}': ONE camera angle of this place, the fixed look every shot from this angle is "
            f"built on (people, if any, are placeholders for the cast). Judge it only against this angle's description "
            f"and the NEVER lists, not against other angles of the place.\n"
            f"This angle: {' '.join(mine)[:1500] or '(not described; judge against the place as a whole)'}\n"
            f"NEVER: {(never.group(1).strip() if never else '')[:800]} {(lnever.group(1).strip() if lnever else '')[:500]}")


def cmd_set(a):
    sd = P("book", "sets", a.set)
    if a.stcmd == "render":
        scene = os.path.join(sd, "scene.py")
        if not os.path.exists(scene):
            raise Fail(f"write {scene} first (with /harness/studio/blockout.py)")
        rd = os.path.join(sd, "render")
        if os.path.isdir(rd):
            shutil.rmtree(rd)
        os.makedirs(rd)
        if FAKE:
            for name in re.findall(r"camera\(\s*[\"']([\w-]+)", open(scene).read()) + ["plan"]:
                _fake_image(f"render {a.set}/{name}", [], "1344x768", 1, os.path.join(rd, f"{name}.png"))
            res = {"rc": 0}
        else:
            # GPU jobs see only the workspace: bring the helpers into it
            bd = P(".studio", "blender")
            os.makedirs(bd, exist_ok=True)
            for f in ("blender_set.py", "blockout.py"):
                dst = os.path.join(bd, f)
                if os.path.exists(dst):
                    os.chmod(dst, 0o644)        # copies of the read-only harness snapshot keep its mode
                shutil.copyfile(os.path.join(HARN, "studio", f), dst)
            cmd = ["gpurun", "submit", "-g", "1", "-t", "15m", "--wait-end", "1200", "-p", f"blockout {a.set}", "--",
                   "blender", "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(bd, "blender_set.py"), "--",
                   scene, rd, "--samples", str(a.samples)]
            p = sh(cmd, timeout=1500)
            log = p.stdout + p.stderr
            keep = [l for l in log.splitlines() if not l.startswith("Fra:") and l.strip()]
            res = {"rc": p.returncode, "log": "\n".join(keep)[-1200:]}
        imgs = sorted(glob.glob(os.path.join(rd, "*.png")))
        if not imgs:
            err = open(os.path.join(rd, "error.txt")).read()[-1500:] if os.path.exists(os.path.join(rd, "error.txt")) else ""
            raise Fail(f"no renders: {err or res.get('log', '')}")
        out({"renders": imgs, "look_at": [view(i) for i in imgs if not i.endswith(".view.jpg")], "info": rjson(os.path.join(rd, "render.json")), "job": res,
             "note": "ANGLE_people.png: with the stand-in people (staging, scale); ANGLE.png: the empty set (the plate source)",
             "next": "open plan.png and every angle; fix scene.py and render again until layout, scale and light are right"})
    elif a.stcmd == "check":
        angles = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(sd, "render", "*.png"))
                        if not f.endswith(("plan.png", "_people.png")))
        if not angles:
            raise Fail(f"no renders: studio set render {a.set}")
        if not set_refs(a.set):
            raise Fail(f"no reference photos in {sd}/refs: find real photos of this place first (film refs search, "
                       "web search + studio refs add), copy the best 2-4 into that folder")
        from PIL import Image
        def staged(x):      # the render with the stand-in people: they show the scale
            f = os.path.join(sd, "render", f"{x}_people.png")
            return f if os.path.exists(f) else os.path.join(sd, "render", f"{x}.png")
        ims = [Image.open(staged(x)).convert("RGB") for x in angles[:4]]
        pl = os.path.join(sd, "render", "plan.png")
        if len(ims) < 4 and os.path.exists(pl):
            ims.append(Image.open(pl).convert("RGB"))
        W, H = 960, 540
        sheet = Image.new("RGB", (W * 2, H * ((len(ims) + 1) // 2)), (0, 0, 0))
        for i, im in enumerate(ims):
            im.thumbnail((W, H))
            sheet.paste(im, ((i % 2) * W, (i // 2) * H))
        sp_ = os.path.join(sd, "render", "check_sheet.jpg")
        sheet.save(sp_, quality=90)
        rules = open(os.path.join(sd, "rules.md")).read() if os.path.exists(os.path.join(sd, "rules.md")) else ""
        note = (f"This picture is NOT a plate: it is a contact sheet of a 3D BLOCKOUT of the set '{a.set}' (untextured "
                f"shapes, flat colours, simple stand-in people; that look is expected and is not a fault). Angles: "
                f"{', '.join(angles[:4])}{' + plan view from above' if len(ims) > len(angles[:4]) else ''}. Judge ONLY "
                f"whether its GEOMETRY is the real place of the reference photos (ref_set_{a.set}.jpg first): the "
                f"shape of the walls, ceiling and floor, the size of the space against the people, every big object "
                f"(right kind, right number, right shape and size, right place: e.g. one gun or two, shell length "
                f"against a forearm, seat type), and anything the real place has that is missing. Major = someone who "
                f"knows the real place would say it is a different place or object.\nSet rules:\n{rules[:2500]}")
        n = a.n
        env = ground_env(a.set)
        if FAKE:
            res = [{"verdict": "pass"}] * n
        else:
            with cf.ThreadPoolExecutor(min(n, 2)) as ex:
                res = list(ex.map(lambda _: film("critic", sp_, "--focus", "plate", "--note", note, timeout=1800, env=env),
                                  range(n)))
        verdicts = [str(r.get("verdict", "")).lower() for r in res]
        passes = sum(1 for v in verdicts if v.startswith("pass"))
        rec = {"set": a.set, "scene_sha": file_sha(os.path.join(sd, "scene.py")), "sheet": sp_, "passes": passes, "of": n,
               "pass": passes * 2 > n, "faults": [r.get("faults") or r.get("summary") or r.get("error") for r in res],
               "t": now()}
        wjson(os.path.join(sd, "check.json"), rec)
        out(dict(rec, look_at=view(sp_),
                 next=("studio set lock " + a.set + " --why \"...\"") if rec["pass"] else
                 "fix scene.py against the reference photos (the major faults first), render, check again"))
    elif a.stcmd == "lock":
        sc = os.path.join(sd, "scene.py")
        ck = rjson(os.path.join(sd, "check.json")) or {}
        if ck.get("scene_sha") != file_sha(sc):
            raise Fail(f"no check of the current scene.py: studio set check {a.set}")
        if not ck.get("pass") and not (a.override and len(a.override) >= 40):
            raise Fail("the check did not pass: fix the major faults, or --override \"which faults you accept and why\" (40+ chars)")
        with locked():
            c = set_cfg(a.set)
            c["locked"] = {"scene_sha": file_sha(sc), "t": now(), "why": a.why, "override": a.override or "",
                           "renders": {os.path.basename(f): file_sha(f) for f in glob.glob(os.path.join(sd, "render", "*.png"))}}
            wjson(os.path.join(sd, "set.json"), c)
        decision(f"set {a.set} locked: {a.why}" + (f" (override: {a.override})" if a.override else ""))
        event("set", f"set {a.set} locked: plates can be made", director=False)
        out({"ok": True, "next": "plate tasks restyle each angle (studio set restyle)"})
    elif a.stcmd == "restyle":
        src = set_render(a.set, a.angle)
        if a.cast and os.path.exists(src[:-4] + "_people.png"):
            src = src[:-4] + "_people.png"     # stand-ins become the cast
        if not os.path.exists(src):
            raise Fail(f"no render {src}: studio set render {a.set}")
        outp = os.path.join(sd, "cand", f"{a.angle}_rs{int(now()) % 100000}.png")
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        if FAKE:
            shutil.copy(src, outp)
            res = {"results": [{"out": outp, "edge_f1": 1.0}]}
        else:
            extra = a.extra or ""
            args = ["h3", "restyle", src, "--out", outp, "--seeds", str(a.seeds)] + (["--extra", extra] if extra else [])
            for c in a.cast or []:
                args += ["--cast", c]
            for r in a.ref or []:
                args += ["--ref", r]
            res = film(*args, timeout=1800)
        rsha = file_sha(src)
        for r in res.get("results", []) or []:
            if r.get("out") and os.path.exists(r["out"]):
                r["look_at"] = view(r["out"])
                with open(os.path.join(sd, "restyles.jsonl"), "a") as f:
                    f.write(json.dumps({"out": os.path.abspath(r["out"]), "angle": a.angle, "render_sha": rsha,
                                        "edge_f1": r.get("edge_f1"), "refs": a.ref or [], "cast": a.cast or [],
                                        "t": now()}) + "\n")
        out(dict(res, render_look_at=view(src),
                 next="open the look_at previews next to the render's; studio book review / approve the best PNG (edge_f1 = layout kept)"))


def cmd_refs(a):
    """keep a reference picture found on the web (web search, a page you read): downloads it, records where it came from"""
    from PIL import Image
    import io
    name = a.as_ if a.as_.lower().endswith((".jpg", ".png")) else a.as_ + ".jpg"
    dst = P("refs", name)
    req = urllib.request.Request(a.url, headers={"User-Agent": "film-harness-refs/0.1 (non-commercial research)"})
    b = urllib.request.urlopen(req, timeout=60).read()
    try:
        im = Image.open(io.BytesIO(b)).convert("RGB")
    except Exception:
        raise Fail("that URL is not an image (give the image's own URL, not the page)")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst, quality=92)
    rec = {"file": os.path.relpath(dst, WORK), "url": a.url, "page": a.page or "", "license": a.license or "unknown",
           "title": a.title or "", "note": a.note or "", "source": "web", "t": now()}
    with open(P("refs", "sources.jsonl"), "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out({"kept": dst, "size": im.size, "next": "open it with the read tool; pass it with --ref / list it in a shot's refs"})


def _shot_refs(x, extra=(), only=None):
    """reference pictures for a shot: the set plate, each cast member's front view, the shot's refs and --ref;
    --only replaces the list. At most 4: the tool refuses rather than dropping one silently."""
    if only:
        refs = list(only)
    else:
        refs = []
        if x.get("plate"):
            pp = plate_path(x["set"], x["plate"])
            if not os.path.exists(pp):
                raise Fail(f"plate {x['set']}/{x['plate']} is not approved")
            refs.append(pp)
        for c in x.get("cast", []):
            refs.append(P("cast", c, "front.png"))
        refs += [r if r.startswith("/") else P(r) for r in (x.get("refs") or [])] + list(extra)
    for r in refs:
        if not os.path.exists(r):
            raise Fail(f"reference {r} not found")
    if len(refs) > 4:
        raise Fail(f"{len(refs)} reference pictures, the models take at most 4: {refs}. Choose 4 with --only A --only B ...")
    return refs


def cmd_key(a):
    t = timeline()
    x = shot_of(t, a.id)
    kd = P("shots", a.id, "key")
    if a.kcmd == "make":
        prompt = open(a.prompt_file).read()
        refs = _shot_refs(x, a.ref or [], a.only)
        seeds = [random.randint(1, 2 ** 31 - 1) for _ in range(a.seeds)]
        outs = flux_many(prompt, refs, "1344x768", seeds, os.path.join(kd, "k_{seed}.png"))
        shutil.copy(a.prompt_file, os.path.join(kd, f"prompt_{seeds[0]}.txt"))
        out({"candidates": outs, "look_at": [view(o) for o in outs], "refs": refs,
             "next": "open the look_at previews with the read tool (not the PNGs); then studio key approve ID FILE --why ... (the PNG)"})
    elif a.kcmd == "approve":
        if not os.path.exists(a.file):
            raise Fail(f"{a.file} not found")
        shutil.copy(a.file, os.path.join(kd, "key.png"))
        wjson(os.path.join(kd, "key.json"), {"file": a.file, "why": a.why, "t": now()})
        with edit_state() as s:
            ss = shot_state(s, a.id)
            ss["history"] = ss.get("history", []) + [f"keyframe approved: {a.why}"]
            if ss["stage"] in ("new", "key"):
                ss["stage"] = "keyed"
            ss.get("tries", {}).pop("key", None)
        out({"ok": True, "key": os.path.join(kd, "key.png")})


def cmd_storyboard(a):
    pages = storyboard_sheet()
    t = timeline()
    missing = [x["id"] for x in t["shots"] if x.get("mode", "fl2va") == "fl2va" and not x.get("continues")
               and not os.path.exists(P("shots", x["id"], "key", "key.png"))]
    if a.approve:
        need_stage("storyboard")
        if missing:
            raise Fail(f"shots without an approved keyframe: {missing}")
        scan_gate(["keys", "board"], "storyboard")   # physics of each keyframe + logic of the storyboard
        with edit_state() as s:
            s["storyboard_ok"] = True
            s["stage"] = "shoot"
            s["stage_t"] = now()
            s.setdefault("stage_log", []).append(["shoot", now()])
        decision(f"storyboard approved: {a.approve}")
        event("stage", "storyboard approved: shooting starts", director=False)
    out({"pages": pages, "missing_keys": missing, "approved": bool(a.approve)})


def _first_frame_of_continuation(x):
    pk = rjson(P("shots", x["continues"], "pick.json"))
    if not pk:
        raise Fail(f"{x['continues']} has no pick yet")
    f = P("shots", x["id"], "key", "from_prev.png")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    t_end = pk["in"] + float(shot_of(timeline(), x["continues"])["dur"]) - 1.0 / FPS
    sh(["ffmpeg", "-v", "error", "-y", "-ss", f"{t_end:.3f}", "-i", pk["file"], "-frames:v", "1",
        "-vf", "scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768", f], check=True)
    return f


def cmd_take(a):
    t = timeline()
    x = shot_of(t, a.id)
    if a.tkcmd == "submit":
        need_stage("shoot", "review")
        prompt = open(a.prompt_file).read()
        # hard rule: every line of the shot is in the prompt verbatim, in H3's speech format
        for l in x.get("lines", []):
            if norm(l["text"]) not in norm(prompt):
                raise Fail(f"the prompt must contain the line verbatim inside <d>[English] ...</d>: {l['text']}")
        if x.get("lines") and "<d>" not in prompt:
            raise Fail("dialogue goes inside <d>[English] ...</d> (H3's speech format)")
        mode = x.get("mode", "fl2va")
        secs = min(H3_MAX_S, max(H3_MIN_S, round((float(x["dur"]) + HANDLE) * 2) / 2))
        with edit_state() as s:
            ss = shot_state(s, a.id)
            rnd = ss.get("round", 1) or 1
            pf = P("shots", a.id, f"prompt_r{rnd}.txt")
            os.makedirs(os.path.dirname(pf), exist_ok=True)
            shutil.copy(a.prompt_file, pf)
            if mode == "fl2va":
                first = _first_frame_of_continuation(x) if x.get("continues") else P("shots", a.id, "key", "key.png")
                if not os.path.exists(first):
                    raise Fail("no approved keyframe")
                base = {"mode": "fl2va", "first": first}
            else:
                base = {"mode": "ref2va", "images": _shot_refs(x, a.ref or [], a.only)}
            made = []
            for i in range(a.n):
                n = len(ss["takes"]) + 1
                tid = f"t{n}"
                seed = random.randint(1, 2 ** 31 - 1)
                jid = f"{a.id}-{tid}"
                s.setdefault("jobs", {})[jid] = dict(base, shot=a.id, take=tid, seed=seed, seconds=secs, prompt_file=pf,
                                                     out=P("shots", a.id, "takes", f"{tid}.mp4"), status="pending",
                                                     queued=now(), priority=x.get("priority", 5) + (rnd - 1))
                ss["takes"][tid] = {"take": tid, "round": rnd, "seed": seed, "job": jid, "status": "queued", "prompt": pf}
                made.append(tid)
            ss["submitted_round"] = rnd
            ss["history"] = ss.get("history", []) + [f"round {rnd}: submitted {made} ({mode}, {secs} s){': ' + a.note if a.note else ''}"]
        out({"ok": True, "takes": made, "seconds": secs, "note": "renders run on the pool; a pick task starts when they are checked. End your task now."})
    elif a.tkcmd == "list":
        ss = state().get("shots", {}).get(a.id, {})
        out({"shot": x, "round": ss.get("round"), "takes": ss.get("takes", {})})


def cmd_pick(a):
    t = timeline()
    x = shot_of(t, a.id)
    ss = state().get("shots", {}).get(a.id, {})
    tk = ss.get("takes", {}).get(a.take)
    if not tk or tk.get("status") != "checked":
        raise Fail(f"{a.take} is not a checked take of {a.id}")
    dur = float(x["dur"])
    t_in = float(a.t_in)
    if t_in < 0 or t_in + dur > tk["duration"] + 1e-3:
        raise Fail(f"in {t_in} + dur {dur} exceeds the take ({tk['duration']} s)")
    t_in = round(round(t_in * FPS) / FPS, 4)
    probs = list(tk.get("problems") or [])
    for h in tk.get("heard", []):
        if h.get("found") and h.get("start") is not None and (h["start"] < t_in - 0.05 or h["end"] > t_in + dur + 0.05):
            probs.append(f"line '{h['text'][:40]}' is spoken at {h['start']:.2f}-{h['end']:.2f} s, outside your cut {t_in:.2f}-{t_in + dur:.2f}")
    if probs and not (a.flaws and len(a.flaws) >= 20):
        raise Fail("problems: " + " | ".join(probs) + " -- choose another in-point or take, ask for a retake, or --flaws \"...\" (20+ chars) to accept")
    rec = {"take": a.take, "file": tk["file"], "in": t_in, "dur": dur, "why": a.why, "flaws": a.flaws or "", "t": now()}
    wjson(P("shots", a.id, "pick.json"), rec)
    with edit_state() as s:
        ss = shot_state(s, a.id)
        ss["stage"] = "picked"
        ss["history"] = ss.get("history", []) + [f"picked {a.take} at {t_in}: {a.why}" + (f" (flaws: {a.flaws})" if a.flaws else "")]
    out({"ok": True, "pick": rec})


def cmd_retake(a):
    """a pick task (or the director) asks for another round: optionally a new keyframe"""
    with edit_state() as s:
        ss = shot_state(s, a.id)
        if ss.get("round", 0) >= MAX_ROUNDS and os.environ.get("STUDIO_ROLE") != "director":
            raise Fail(f"{a.id} had {ss['round']} rounds; only the director can ask for more (pick the best with --flaws, or end the task: the director is told)")
        ss["history"] = ss.get("history", []) + [f"retake asked ({'new keyframe' if a.rekey else 'same keyframe'}): {a.note}"]
        if a.rekey:
            k = P("shots", a.id, "key", "key.png")
            if os.path.exists(k):
                os.replace(k, P("shots", a.id, "key", f"key_old_{int(now())}.png"))
            ss["stage"] = "key"
        else:
            ss["stage"] = "keyed"
        ss.pop("tries", None)
        ss.pop("blocked", None)
        if os.path.exists(P("shots", a.id, "pick.json")) and os.environ.get("STUDIO_ROLE") == "director":
            os.replace(P("shots", a.id, "pick.json"), P("shots", a.id, f"pick_old_{int(now())}.json"))
    if os.environ.get("STUDIO_ROLE") == "director":
        decision(f"{a.id}: retake ({'new keyframe' if a.rekey else 'same keyframe'}): {a.note}")
    out({"ok": True, "note": "the shot goes back into the queue; end your task now"})


def cmd_note(a):
    with locked():
        t = timeline()
        x = shot_of(t, a.id)
        x.setdefault("notes", []).append(a.text)
        wjson(TL, t)
    with edit_state() as s:
        ss = shot_state(s, a.id)
        ss["history"] = ss.get("history", []) + [f"director note: {a.text}"]
    out({"ok": True})


def cmd_advance(a):
    """director: finish the current stage (development -> book -> storyboard); the gate must pass"""
    s = state()
    st_ = s.get("stage", "development")
    t = timeline()
    if st_ == "development":
        probs, _ = check_timeline(t)
        if not os.path.exists(P("book", "look.md")):
            probs.append("write /work/book/look.md (period, palette, lens, what never appears)")
        if probs:
            raise Fail("development gate: " + " | ".join(probs[:20]))
        scan_gate("plan", "development gate")     # cause and effect in the shot list, before anything is made
        nxt = "book"
    elif st_ == "book":
        probs, _ = check_timeline(t, need_book=True)
        if probs:
            raise Fail("book gate: " + " | ".join(probs[:20]))
        scan_gate("plates", "book gate")          # physics of every plate the shots use, before keyframes are made
        nxt = "storyboard"
    else:
        raise Fail(f"nothing to advance in {st_}: storyboard -> `studio storyboard --approve`; review -> `studio finish`")
    with edit_state() as s:
        s["stage"] = nxt
        s["stage_t"] = now()
        s.setdefault("stage_log", []).append([nxt, now()])
    decision(f"stage {st_} done -> {nxt}: {a.why}")
    event("stage", f"stage {nxt} started", director=False)
    out({"ok": True, "stage": nxt})


def cmd_accept(a):
    """director: accept a shot's best take with written flaws (when the machine checks or rounds are exhausted)"""
    if len(a.flaws) < 20:
        raise Fail("--flaws must say what is wrong (20+ chars)")
    a.why = a.why or "accepted by the director"
    os.environ["STUDIO_ROLE"] = "director"
    cmd_pick(a)
    decision(f"{a.id}: accepted {a.take} with flaws: {a.flaws}")


def cmd_critic(a):
    c = state().get("cut") or {}
    f = a.file or c.get("file")
    if not f or not os.path.exists(f):
        raise Fail("no cut yet")
    with cf.ThreadPoolExecutor(a.n) as ex:
        res = list(ex.map(lambda _: film("critic", f, "--focus", a.focus, timeout=3600), range(a.n)))
    keys = sorted({k for r in res for k in (r.get("scores") or {})})
    med = {}
    for k in keys:
        v = sorted(r["scores"][k] for r in res if isinstance((r.get("scores") or {}).get(k), (int, float)))
        if v:
            med[k] = v[len(v) // 2]
    rec = {"file": f, "focus": a.focus, "n": a.n, "median": med, "runs": [r.get("scores") for r in res],
           "notes": [str(r.get("verdict") or r.get("notes") or r.get("error"))[:1200] for r in res]}
    wjson(P("cut", "review", f"critic-{a.focus}-{int(now())}.json"), rec)
    out(rec)


# ------------------------------------------------------------------------------------- physics / logic scans
# Two critics whose findings must be fixed (user, 2026-12-19): physics (wrong scale, bodies through each other, extra
# limbs, impossible light/matter, things changing inside a shot) and logic (effects without causes, causes without
# effects, people ignoring what they plainly see, contradictions).
# v2.6 (user, 2026-12-20): physics looks at the plates (book), the keyframes (storyboard) and frames sampled through
# the whole used part of every picked take (shoot, review), each time only at what changed since its last scan (the
# rest is shown as context, for sizes and looks across shots); logic reads the whole shot list / storyboard / cut. A
# major finding blocks only when a second look (the verify critic, same pictures) confirms it; otherwise it is advice.
SCANS = {"plan":   {"critics": [("logic", 2)],   "units": False, "name": "shot-list (cause and effect)"},
         "plates": {"critics": [("physics", 2)], "units": True,  "name": "plate (physics)"},
         "keys":   {"critics": [("physics", 2)], "units": True,  "name": "keyframe (physics)"},
         "board":  {"critics": [("logic", 1)],   "units": False, "name": "storyboard (cause and effect)"},
         "shots":  {"critics": [("physics", 2)], "units": True,  "name": "picked-take (physics, frames through each shot)"},
         "cut":    {"critics": [("logic", 2)],   "units": False, "name": "cut (cause and effect)"}}
SCAN_STAGE = {"book": ["plates"], "storyboard": ["keys", "board"], "shoot": ["shots"], "review": ["shots", "cut"]}
SCAN_PREFIX = {"plan": "N", "plates": "P", "keys": "K", "board": "B", "shots": "S", "cut": "C"}
MAX_SCANS = 2            # scans running at once (each runs 1-2 critics, then a second look)
CONTEXT_MAX = 8
IMAGE_IS = {"plates": "a background plate: the place (set) from one camera angle, before the action is added; people "
                      "in it, if any, are stand-ins that show the scale",
            "keys": "the first frame (keyframe) of the shot: its video starts on this picture",
            "board": "the first frame (keyframe) of the shot"}


def faults_db():
    return rjson(P("faults.json"), {}) or {}


def _scan_item(x):
    return {k: x.get(k) for k in ("id", "dur", "set", "plate", "cast", "action", "camera", "cuts", "lines")}


def scan_image(x):
    k = P("shots", x["id"], "key", "key.png")
    if os.path.exists(k):
        return k
    p_ = plate_path(x["set"], x["plate"]) if x.get("set") and x.get("plate") else ""
    return p_ if p_ and os.path.exists(p_) else ""


def scan_units(scope, t=None):
    """the things a physics scope checks one by one, in film order: {id: item with "ver" (what was checked)}"""
    t = t or timeline()
    u = {}
    if scope == "plates":
        for x in t["shots"]:
            if x.get("set") and x.get("plate"):
                uid, p_ = f"{x['set']}/{x['plate']}", plate_path(x["set"], x["plate"])
                if uid not in u and os.path.exists(p_):
                    u[uid] = {"id": uid, "set": x["set"], "plate": x["plate"], "dur": 0, "image": p_,
                              "image_is": IMAGE_IS["plates"], "ver": file_sha(p_)[:12],
                              "action": "(background plate of the place; the action is added later)"}
    elif scope == "keys":
        for x in t["shots"]:
            k = P("shots", x["id"], "key", "key.png")
            if os.path.exists(k):
                u[x["id"]] = dict(_scan_item(x), image=k, image_is=IMAGE_IS["keys"], ver=file_sha(k)[:12])
    elif scope == "shots":
        for x in t["shots"]:
            pk = rjson(P("shots", x["id"], "pick.json")) or {}
            if pk.get("file") and os.path.exists(pk["file"]):
                u[x["id"]] = dict(_scan_item(x), clip=pk["file"], ver=f"{pk.get('take')}@{pk.get('in')}",
                                  **{"in": pk.get("in", 0)})
    return u


def scan_sig(scope, t=None):
    t = t or timeline()
    if scope == "plan":
        return file_sha(TL) if os.path.exists(TL) else ""
    if SCANS[scope]["units"]:
        return json.dumps(sorted((k, v["ver"]) for k, v in scan_units(scope, t).items()))
    if scope == "board":
        return json.dumps([file_sha(scan_image(x)) if scan_image(x) else "" for x in t["shots"]])
    c = state().get("cut") or {}
    return c.get("sig") or ""


def shot_versions(scope, t):
    """what a finding is about, per shot: the plan text, the keyframe, the pick, the plate. A finding stays open while
    its shot's version is unchanged (a later critic run that misses it does not clear it)"""
    if SCANS[scope]["units"]:
        return {k: v["ver"] for k, v in scan_units(scope, t).items()}
    v = {}
    for x in t["shots"]:
        if scope == "plan":
            v[x["id"]] = hashlib.sha1(json.dumps(x, sort_keys=True).encode()).hexdigest()[:12]
        elif scope == "board":
            im = scan_image(x)
            v[x["id"]] = file_sha(im)[:12] if im else ""
        else:
            pk = rjson(P("shots", x["id"], "pick.json")) or {}
            v[x["id"]] = f"{pk.get('take')}@{pk.get('in')}"
    return v


def _whole_items(scope, t):
    shots, at = [], float(t.get("title_s") or 0)
    for x in t["shots"]:
        y = _scan_item(x)
        y["t0"], y["t1"] = round(at, 3), round(at + float(x["dur"]), 3)
        at += float(x["dur"])
        if scope == "board" and scan_image(x):
            y["image"], y["image_is"] = scan_image(x), IMAGE_IS["board"]
        shots.append(y)
    return shots


def _write_known(scope):
    """what the critics must not report again: the director's dismissals, and claims a second look rejected"""
    db = faults_db()
    lines = [f"- {d.get('shot')}: {d.get('what')} -- ruled not a fault: {d.get('why')}" for d in db.get("dismissed", [])]
    rec = (db.get("scans") or {}).get(scope) or {}
    lines += [f"- {f.get('shot')}: {f.get('what')} -- a second look found it not a fault: {f.get('verified', '')[15:]}"
              for f in rec.get("faults", []) if f.get("unconfirmed")][-15:]
    path = P("review", f"scan_known_{scope}.txt")
    os.makedirs(P("review"), exist_ok=True)
    open(path, "w").write("\n".join(lines))
    return path


def scan_env():
    """the scans see the reference subjects every set lists (set.json "refs") and the sets' own photos, no cast"""
    subj, dirs = set(), []
    for st_ in book_sets():
        subj |= set(set_cfg(st_).get("refs") or [])
        d = P("book", "sets", st_, "refs")
        if os.path.isdir(d):
            dirs.append(f"set_{st_}={d}")
    return {"FILM_GROUND_ONLY": ",".join(sorted(subj)), "FILM_GROUND_CAST": "", "FILM_GROUND_DIRS": ":".join(dirs[:3])}


def verify_majors(scope, faults, shots_f, src, env):
    """the second look: a fresh critic sees the same pictures of only the shots named and confirms or rejects each new
    major finding. Rejected ones become advice (minor, "unconfirmed"); with no verdict the finding stays major."""
    new = [f for f in faults if f.get("severity") == "major" and not f.get("verified")]
    if not new:
        return []
    if FAKE:
        for f in new:
            f["verified"] = "confirmed: (fake)"
        return []
    chunks, paths = [new[i:i + 8] for i in range(0, len(new), 8)], []
    for i, c in enumerate(chunks):
        pth = P("review", f"scan_{scope}_claims_{i}.json")
        wjson(pth, [{k: f.get(k) for k in ("id", "shot", "t", "critic", "kind", "what", "why")} for f in c])
        paths.append(pth)
    with cf.ThreadPoolExecutor(len(paths)) as ex:
        res = list(ex.map(lambda pth: film("critic", src, "--focus", "verify", "--shots", shots_f, "--claims", pth,
                                           timeout=3600, env=env), paths))
    errs = []
    for c, r in zip(chunks, res):
        if r.get("error"):
            errs.append("verify: " + str(r["error"])[:200])
        vd = {str(v.get("id")): v for v in (r.get("verdicts") or []) if isinstance(v, dict)}
        for f in c:
            v = vd.get(str(f["id"]))
            if v is None:
                f["verified"] = "no second look (kept as major)"
                continue
            ok = v.get("confirmed")
            ok = ok if isinstance(ok, bool) else str(ok).strip().lower() in ("true", "yes", "1")
            if ok:
                f["verified"] = "confirmed: " + str(v.get("seen") or v.get("why") or "")[:240]
            else:
                f["severity"], f["unconfirmed"] = "minor", True
                f["verified"] = "not confirmed: " + str(v.get("why") or v.get("seen") or "")[:240]
    return errs


def run_scan(scope, cut=None):
    """one scan of a scope at a time (the scheduler's and a hand-run `studio scan` used to race and overwrite each
    other's record): a second caller is refused"""
    import fcntl
    os.makedirs(P(".studio"), exist_ok=True)
    lf = open(P(".studio", f"scan_{scope}.lock"), "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lf.close()
        raise Fail(f"a {scope} scan is already running (the scheduler starts scans by itself); wait for its 'faults' event")
    try:
        return _run_scan(scope, cut)
    finally:
        fcntl.flock(lf, fcntl.LOCK_UN)
        lf.close()


def _run_scan(scope, cut=None):
    """run the scope's critics (physics scopes: only on what changed), the second look on new major findings, and record
    the result in faults.json; returns the scan record. cut: the daemon passes the cut it just built"""
    t = timeline()
    cfg = SCANS[scope]
    prev = (faults_db().get("scans") or {}).get(scope) or {}
    known = _write_known(scope)
    if cfg["units"]:
        units = scan_units(scope, t)
        sig = json.dumps(sorted((k, v["ver"]) for k, v in units.items()))
        done = {k: v for k, v in (prev.get("scanned") or {}).items() if k in units and units[k]["ver"] == v}
        todo = [k for k in units if k not in done]
        keep = [f for f in prev.get("faults", []) if f.get("shot") in done and f.get("ver") == done[f["shot"]]]
        items = [dict(units[k]) for k in todo] + [dict(units[k], context=True) for k in units if k in done][:CONTEXT_MAX]
    else:
        sig = cut["sig"] if cut else scan_sig(scope, t)
        done, todo, keep, items = {}, None, [], _whole_items(scope, t)
    rec = {"scope": scope, "sig": sig, "t": now(), "runs": [], "errors": [], "checked": todo, "new_ids": []}
    if cfg["units"] and not todo:
        rec.update(faults=keep, scanned=done, complete=True)
    else:
        shots_f = P("review", f"scan_{scope}_shots.json")
        wjson(shots_f, {"scope": scope, "shots": items})
        src = ((cut or state().get("cut") or {}).get("file") or P("cut", "film.mp4")) if scope == "cut" else shots_f
        jobs = [f for f, n in cfg["critics"] for _ in range(n)]
        env = scan_env()
        if FAKE:
            res = [{"faults": [], "scores": {}} for _ in jobs]
        else:
            with cf.ThreadPoolExecutor(len(jobs)) as ex:     # LLM-bound: all at once
                res = list(ex.map(lambda f: film("critic", src, "--focus", f, "--shots", shots_f, "--known", known,
                                                 timeout=3600, env=env), jobs))
        vers = shot_versions(scope, t)
        faults, n, stamp = [], 0, int(now()) % 100000
        for f, r in zip(jobs, res):
            for x in r.get("faults") or []:
                if not isinstance(x, dict):
                    continue
                shot = str(x.get("shot"))
                if todo is not None and shot not in todo:
                    if shot in done:
                        continue                      # about a context picture: already checked
                    if len(todo) == 1:
                        shot = todo[0]
                n += 1
                faults.append({"id": f"{SCAN_PREFIX[scope]}{stamp}-{n}", "scope": scope, "critic": f, "shot": shot,
                               "t": x.get("t"), "kind": x.get("kind"), "what": x.get("what"), "why": x.get("why", ""),
                               "severity": x.get("severity"), "fix": x.get("fix"), "ver": vers.get(shot, "")})
        errs = [f"{f}: {str(r.get('error'))[:200]}" for f, r in zip(jobs, res) if r.get("error")]
        errs += verify_majors(scope, faults, shots_f, src, env)
        if todo is None:
            # carry over: a confirmed major of the earlier scan whose shot is unchanged stays open (unless dismissed)
            gone = {d["id"] for d in faults_db().get("dismissed", [])}
            have = {(f.get("shot"), str(f.get("what"))) for f in faults}
            for f in prev.get("faults", []):
                if (f.get("severity") == "major" and f["id"] not in gone and f.get("shot") in vers and f.get("ver")
                        and f.get("ver") == vers.get(f.get("shot")) and (f.get("shot"), str(f.get("what"))) not in have):
                    faults.append(dict(f, carried=True))
        ok_kinds = {f for f, r in zip(jobs, res) if not r.get("error")}
        complete = all(f in ok_kinds for f, _ in cfg["critics"])
        rec.update(runs=[(f, r.get("saved"), (r.get("scores") or {})) for f, r in zip(jobs, res)], errors=errs,
                   faults=keep + faults, complete=complete, new_ids=[f["id"] for f in faults if not f.get("carried")])
        if cfg["units"]:
            rec["scanned"] = dict(done, **({k: units[k]["ver"] for k in todo} if complete else {}))
            rec["complete"] = complete
    with locked():
        db = faults_db()
        db.setdefault("scans", {})[scope] = rec
        wjson(P("faults.json"), db)
    return rec


def open_faults(scope=None, major_only=True):
    """findings not dismissed. A physics finding whose plate / keyframe / pick has been replaced since is not open: it
    waits for the scan of the new version (the gate needs that scan anyway), so nobody has to dismiss it by hand"""
    db = faults_db()
    gone = {d["id"] for d in db.get("dismissed", [])}
    out_ = []
    for sc, rec in (db.get("scans") or {}).items():
        if scope and sc != scope:
            continue
        vers = shot_versions(sc, timeline()) if SCANS.get(sc, {}).get("units") and os.path.exists(TL) else None
        out_ += [f for f in rec.get("faults", []) if f["id"] not in gone and (f.get("severity") == "major" or not major_only)
                 and (vers is None or vers.get(f.get("shot")) == f.get("ver"))]
    return out_


def unconfirmed(scope=None, ids=None):
    return [f for f in open_faults(scope, major_only=False) if f.get("unconfirmed") and (ids is None or f["id"] in ids)]


def fault_lines(fs, n=12):
    return [f"{f['id']} {f.get('shot')} {f.get('t') or ''} [{f.get('critic')}/{f.get('kind')}] {f.get('what')}"
            + (f" (why: {f['why']})" if f.get("why") else "") + f" -> fix: {f.get('fix')}"
            + (f" [second look: {f['verified']}]" if f.get("verified") else "") for f in fs[:n]]


def scan_gate(scopes, what):
    """the scopes' scans must be current and complete (plan: run here; the others are run by the scheduler), then
    refuse while confirmed major findings are open"""
    scopes = [scopes] if isinstance(scopes, str) else scopes
    wait, bad = [], []
    for scope in scopes:
        rec = (faults_db().get("scans") or {}).get(scope)
        if not rec or rec.get("sig") != scan_sig(scope) or not rec.get("complete"):
            if scope == "plan" or FAKE:
                rec = run_scan(scope)
                event("faults", f"{scope} scan: {len(open_faults(scope))} major findings", director=False)
            elif not rec or rec.get("sig") != scan_sig(scope):
                wait.append(f"the {SCANS[scope]['name']} scan of the current version is not done yet")
                continue
        if not rec.get("complete"):
            wait.append(f"the {SCANS[scope]['name']} scan did not complete ({'; '.join(rec.get('errors', []))[:200]}): "
                        f"run `studio scan {scope}` (10-20 min) or wait for the scheduler")
            continue
        bad += open_faults(scope)
    if wait:
        raise Fail(f"{what}: " + "; ".join(wait) + ". The scheduler starts scans by itself when things change (10-20 "
                   "min; event 'faults' when done). End your turn; you are woken when it is in.")
    if bad:
        raise Fail(f"{what}: physical or cause-and-effect faults must be fixed first (`studio faults`):\n" +
                   "\n".join(fault_lines(bad)) +
                   "\nFix each one (change the shot list, the plate or the shot; re-key; retake), or, if a finding is "
                   "wrong, `studio fault dismiss ID --why \"what in the film shows it is right\"`.")


def cmd_scan(a):
    rec = run_scan(a.scope)
    maj = [f for f in rec["faults"] if f.get("severity") == "major"]
    event("faults", f"{a.scope} scan: {len(maj)} major findings", director=False)
    out({"scope": a.scope, "checked": rec.get("checked"), "complete": rec["complete"], "errors": rec["errors"],
         "major": fault_lines(maj, 40),
         "minor": fault_lines([f for f in rec["faults"] if f.get("severity") != "major"], 40)})


def cmd_faults(a):
    db = faults_db()
    out({"open_major": fault_lines(open_faults(), 60),
         "not_confirmed_advice": fault_lines(unconfirmed(), 20),
         "scans": {k: {"when": hm(v.get("t")), "current": v.get("sig") == scan_sig(k), "complete": v.get("complete"),
                       "checked_last": v.get("checked"),
                       "major": sum(1 for f in v.get("faults", []) if f.get("severity") == "major"),
                       "minor": sum(1 for f in v.get("faults", []) if f.get("severity") != "major")}
                   for k, v in (db.get("scans") or {}).items()},
           "dismissed": [f"{d['id']} {d.get('shot')}: {d.get('what')} -- {d.get('why')}" for d in db.get("dismissed", [])]})


def cmd_fault(a):
    if len(a.why or "") < 30:
        raise Fail("--why must say what in the film shows the finding is wrong (30+ chars)")
    with locked():
        db = faults_db()
        allf = {f["id"]: f for rec in (db.get("scans") or {}).values() for f in rec.get("faults", [])}
        if a.id not in allf:
            raise Fail(f"no finding {a.id} (studio faults)")
        f = allf[a.id]
        db.setdefault("dismissed", []).append({"id": a.id, "shot": f.get("shot"), "what": f.get("what"), "why": a.why,
                                               "t": now()})
        wjson(P("faults.json"), db)
    decision(f"finding {a.id} ({f.get('shot')}: {str(f.get('what'))[:120]}) ruled not a fault: {a.why}")
    out({"ok": True})


def cmd_decide(a):
    decision(a.text)
    out({"ok": True})


def cmd_finish(a):
    if state().get("stage") != "review":
        raise Fail("finish only in review (when a full cut exists)")
    scan_gate(["shots", "cut"], "finish")
    with edit_state() as s:
        if s.get("stage") != "review":
            raise Fail("finish only in review (when a full cut exists)")
        s["finish_requested"] = "complete"
    decision(f"finished: {a.why}")
    out({"ok": True})


def cmd_status(a):
    s = state()
    out({"stage": s.get("stage"), "elapsed_h": round(elapsed_h(s), 2), "usd": s.get("ledger", {}).get("usd"),
         "running": [k for k, v in s.get("tasks", {}).items() if v["status"] == "running"],
         "jobs": {st_: sum(1 for j in s.get("jobs", {}).values() if j["status"] == st_) for st_ in ("pending", "submitted", "done", "failed")}})


# ------------------------------------------------------------------------------------------------- fake agents (tests)
def cmd_fake(a):
    """scripted stand-ins for the agents, to test the daemon without an LLM"""
    me = [sys.executable, os.path.abspath(__file__)]
    def run(*args):
        p = subprocess.run(me + list(args), capture_output=True, text=True)
        print(" ".join(args), "->", p.stdout.strip()[:300], p.stderr.strip()[:300])
        try:
            return json.loads(p.stdout)
        except ValueError:
            return {}
    tmp = P(".studio", f"fake_prompt_{a.kind}_{a.target.replace('/', '_')}.txt")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    if a.kind == "set":
        angles = sorted({x["plate"] for x in timeline()["shots"] if x.get("set") == a.target and x.get("plate")})
        open(P("book", "sets", a.target, "scene.py"), "w").write(
            "from blockout import *\nclear()\n" + "".join(f"camera('{an}', (0, -2, 1.2), (0, 0, 1))\n" for an in angles))
        run("set", "render", a.target)
    elif a.kind == "plate":
        set_, angle = a.target.split("/")
        if set_cfg(set_).get("blockout"):
            r = run("set", "restyle", set_, angle)
            cand = r["results"][0]["out"]
        else:
            open(tmp, "w").write(f"plate {a.target}")
            cand = run("book", "plate", set_, angle, "--prompt-file", tmp, "--seeds", "2")["candidates"][0]
        run("book", "approve", set_, angle, cand, "--override", "fake agent approves the first candidate")
    elif a.kind == "key":
        open(tmp, "w").write(f"key {a.target}")
        r = run("key", "make", a.target, "--prompt-file", tmp, "--seeds", "2")
        run("key", "approve", a.target, r["candidates"][0], "--why", "fake agent")
    elif a.kind == "shoot":
        x = shot_of(timeline(), a.target)
        open(tmp, "w").write("shot " + " ".join(f"<d>[English] {l['text']}</d>" for l in x.get("lines", [])))
        run("take", "submit", a.target, "--prompt-file", tmp, "--n", "2")
    elif a.kind == "pick":
        ss = state()["shots"][a.target]
        best = sorted(ss["takes"])[-1]
        run("pick", a.target, best, "--in", "0.5", "--why", "fake agent")
    elif a.kind == "director":
        s = state()
        st_ = s.get("stage")
        if st_ == "development" and not os.path.exists(TL):
            ml = master_lines()
            shots, cast = [], cast_ids()
            for i, l in enumerate(ml):
                d = max(2.0, round((words(l["text"]) / 2.0 + 1.0) * 2) / 2)
                shots.append({"id": f"A{i + 1:02d}", "scene": "A", "dur": d, "set": "room", "plate": "wide" if i % 2 == 0 else "close",
                              "cast": sorted({l["speaker"]} | set(cast[:1])), "lines": [l], "action": "talks", "camera": "medium",
                              "mode": "fl2va", "continues": None, "priority": 5})
            tl = {"target_s": TARGET, "title_s": 2, "end_s": 2, "title": {"text": "FAKE"}, "scenes": [{"id": "A", "set": "room"}],
                  "shots": shots}
            frames = int(round((TARGET - 4) * FPS))
            each = frames // len(shots)
            for k, x in enumerate(shots):
                x["dur"] = round((each + (frames - each * len(shots) if k == len(shots) - 1 else 0)) / FPS, 4)
            wjson(TL, tl)
            os.makedirs(P("book", "sets", "room"), exist_ok=True)
            open(P("book", "sets", "room", "rules.md"), "w").write("a room. NEVER: portholes")
            wjson(P("book", "sets", "room", "set.json"), {"blockout": True})
            open(P("book", "look.md"), "w").write("fake look")
        if st_ in ("development", "book"):
            run("advance", "--why", "fake director")
        elif st_ == "storyboard":
            t = timeline()
            if all(os.path.exists(P("shots", x["id"], "key", "key.png")) for x in t["shots"]):
                run("storyboard", "--approve", "fake director approves")
        elif st_ == "review":
            run("finish", "--why", "fake director")


# ---------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="studio")
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("daemon"); x.set_defaults(fn=lambda a: Daemon().run())
    x = sp.add_parser("init"); x.add_argument("--screenplay"); x.set_defaults(fn=cmd_init)
    x = sp.add_parser("board"); x.set_defaults(fn=cmd_board)
    x = sp.add_parser("status"); x.set_defaults(fn=cmd_status)
    x = sp.add_parser("timeline"); ts = x.add_subparsers(dest="tlcmd", required=True)
    ts.add_parser("check"); y = ts.add_parser("show"); y.add_argument("id", nargs="?")
    y = ts.add_parser("set"); y.add_argument("id"); y.add_argument("kv", nargs="+")
    ts.add_parser("lines"); x.set_defaults(fn=cmd_timeline)
    x = sp.add_parser("book"); bs = x.add_subparsers(dest="bkcmd", required=True)
    y = bs.add_parser("plate"); y.add_argument("set"); y.add_argument("angle"); y.add_argument("--prompt-file", required=True)
    y.add_argument("--ref", action="append"); y.add_argument("--seeds", type=int, default=3); y.add_argument("--size", default="1344x768")
    y = bs.add_parser("review"); y.add_argument("set"); y.add_argument("angle"); y.add_argument("file"); y.add_argument("--n", type=int, default=3)
    y.add_argument("--cast", action="append", help="people shown in the picture (cast ids); default: as made by set restyle --cast")
    y = bs.add_parser("approve"); y.add_argument("set"); y.add_argument("angle"); y.add_argument("file"); y.add_argument("--override")
    bs.add_parser("sheet"); x.set_defaults(fn=cmd_book)
    x = sp.add_parser("key"); ks = x.add_subparsers(dest="kcmd", required=True)
    y = ks.add_parser("make"); y.add_argument("id"); y.add_argument("--prompt-file", required=True); y.add_argument("--ref", action="append")
    y.add_argument("--only", action="append", help="use exactly these reference pictures (repeat)")
    y.add_argument("--seeds", type=int, default=3)
    y = ks.add_parser("approve"); y.add_argument("id"); y.add_argument("file"); y.add_argument("--why", required=True)
    x.set_defaults(fn=cmd_key)
    x = sp.add_parser("set"); sts = x.add_subparsers(dest="stcmd", required=True)
    y = sts.add_parser("render"); y.add_argument("set"); y.add_argument("--samples", type=int, default=48)
    y = sts.add_parser("restyle"); y.add_argument("set"); y.add_argument("angle"); y.add_argument("--extra")
    y.add_argument("--cast", action="append"); y.add_argument("--seeds", type=int, default=3)
    y.add_argument("--ref", action="append", help="a real photo of the place (materials/fittings only); max 3 with --cast")
    y = sts.add_parser("check"); y.add_argument("set"); y.add_argument("--n", type=int, default=3)
    y = sts.add_parser("lock"); y.add_argument("set"); y.add_argument("--why", required=True); y.add_argument("--override")
    x.set_defaults(fn=cmd_set)
    x = sp.add_parser("refs", help="keep a picture from the web: studio refs add URL --as THING/NAME --page PAGE")
    rs = x.add_subparsers(dest="rcmd", required=True)
    y = rs.add_parser("add"); y.add_argument("url"); y.add_argument("--as", dest="as_", required=True); y.add_argument("--page")
    y.add_argument("--license"); y.add_argument("--title"); y.add_argument("--note"); x.set_defaults(fn=cmd_refs)
    x = sp.add_parser("storyboard"); x.add_argument("--approve", metavar="WHY"); x.set_defaults(fn=cmd_storyboard)
    x = sp.add_parser("take"); tks = x.add_subparsers(dest="tkcmd", required=True)
    y = tks.add_parser("submit"); y.add_argument("id"); y.add_argument("--prompt-file", required=True); y.add_argument("--n", type=int, default=TAKES)
    y.add_argument("--ref", action="append"); y.add_argument("--only", action="append"); y.add_argument("--note")
    y = tks.add_parser("list"); y.add_argument("id"); x.set_defaults(fn=cmd_take)
    x = sp.add_parser("pick"); x.add_argument("id"); x.add_argument("take"); x.add_argument("--in", dest="t_in", type=float, default=0.0)
    x.add_argument("--why", required=True); x.add_argument("--flaws"); x.set_defaults(fn=cmd_pick)
    x = sp.add_parser("accept"); x.add_argument("id"); x.add_argument("take"); x.add_argument("--in", dest="t_in", type=float, default=0.0)
    x.add_argument("--flaws", required=True); x.add_argument("--why"); x.set_defaults(fn=cmd_accept)
    x = sp.add_parser("retake"); x.add_argument("id"); x.add_argument("--note", required=True); x.add_argument("--rekey", action="store_true")
    x.set_defaults(fn=cmd_retake)
    x = sp.add_parser("note"); x.add_argument("id"); x.add_argument("text"); x.set_defaults(fn=cmd_note)
    x = sp.add_parser("advance"); x.add_argument("--why", required=True); x.set_defaults(fn=cmd_advance)
    x = sp.add_parser("critic"); x.add_argument("--focus", default="film"); x.add_argument("--n", type=int, default=3)
    x.add_argument("--file"); x.set_defaults(fn=cmd_critic)
    x = sp.add_parser("scan", help="must-fix scans: plan/board/cut (cause and effect), plates/keys/shots (physics)")
    x.add_argument("scope", choices=list(SCANS)); x.set_defaults(fn=cmd_scan)
    x = sp.add_parser("faults", help="open physics/logic findings"); x.set_defaults(fn=cmd_faults)
    x = sp.add_parser("fault", help="studio fault dismiss ID --why: rule a finding wrong"); x.add_argument("op", choices=["dismiss"])
    x.add_argument("id"); x.add_argument("--why", required=True); x.set_defaults(fn=cmd_fault)
    x = sp.add_parser("decide"); x.add_argument("text"); x.set_defaults(fn=cmd_decide)
    x = sp.add_parser("finish"); x.add_argument("--why", required=True); x.set_defaults(fn=cmd_finish)
    x = sp.add_parser("_fake"); x.add_argument("kind"); x.add_argument("target"); x.set_defaults(fn=cmd_fake)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except Fail as e:
        die(str(e))


if __name__ == "__main__":
    main()
