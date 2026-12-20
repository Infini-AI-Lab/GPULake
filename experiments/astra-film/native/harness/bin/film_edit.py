#!/usr/bin/env python3
"""film_edit.py - deterministic editing tools for the long-form film editor.

Standalone (stdlib + ffmpeg/ffprobe; numpy + PIL only for seams/storyboard).
Importable, or run as a CLI that prints JSON:

    python3 film_edit.py probe      <file.mp4>
    python3 film_edit.py plan       <edit.json>                 # timeline only, no rendering
    python3 film_edit.py assemble   <edit.json> <out.mp4> [--tmp DIR] [--jobs N]
    python3 film_edit.py seams      <edit.json> <out_dir> [--n 6]
    python3 film_edit.py storyboard <edit.json> <out_dir> [--per 4]

Edit format (/work/edit.json):
    {"segments": [{"id": "s01", "file": "...mp4", "in": 0.0, "out": null,
                   "transition": "cut" | "dissolve:D" | "fade:D" | "j:D" | "l:D"}],
     "title":   {"image": "...png", "seconds": 4, "fade": 0.7} | null,
     "credits": {"image": "...png", "seconds": 6, "fade": 0.7} | null,
     "music":   [{"file": "...wav", "start": 12.0, "gain_db": -14, "fade": 2.0,
                  "end": null, "offset": 0.0}] | null,
     "crf": 19, "strict": false, "jobs": null}

Timeline model (all times are quantised to 24 fps frames; audio is 48 kHz so
1 frame == 2000 samples exactly, which keeps every piece sample-exact):
  * transition applies between a segment and the NEXT one.
  * cut        hard cut, 8 ms audio fade-out/in on both sides (de-click).
  * dissolve:D overlap of D s: video xfade + equal-power audio crossfade.
               Total shortens by D.
  * j:D        overlap of D s: picture stays on the outgoing segment, the
               incoming segment's audio (its first D s) starts under it, picture
               cuts at the end of the overlap.  Total shortens by D; the
               incoming segment's first D s of PICTURE are not shown (its audio
               is), so A/V stay in sync for both segments.
  * l:D        mirror of j: picture cuts at the start of the overlap to the
               incoming segment, the outgoing audio (its last D s) continues
               under it and fades.  Total shortens by D; the outgoing segment's
               last D s of picture are not shown.
  * fade:D     outgoing fades to black over D/2 (audio fades out), incoming fades
               up from black over D/2 (audio fades in).  No overlap.
  * The LAST segment's transition: fade:D fades the film out over D s
    (before the credits); anything else is ignored.
  expected duration = title + sum(trimmed segment lengths) - sum(overlaps) + credits

Segments of the wrong size or frame rate are RESCALED with a warning (fit
inside 1920x1080, black pad, fps=24 resample); set "strict": true in the edit
to make that an error instead.  Missing files, unknown transitions, bad trims,
and segments too short for their transitions are errors (EditError).

Rendering: per-segment "body" pieces and per-boundary transition pieces (plus
title/credit cards) are encoded independently (in parallel) with identical
settings (libx264 crf/preset medium/yuv420p/1920x1080/24 fps CFR/-g 48) and
PCM audio in .mov, joined with the concat demuxer (-c:v copy), and the audio
is encoded once to AAC 48 kHz stereo 192k in that same final pass (with the
music beds mixed in).  Encoding the audio once avoids the AAC priming gap /
drift that -c copy concat of AAC pieces accumulates (~21 ms per join).
"""
import concurrent.futures as cf
import json
import math
import os
import shutil
import subprocess
import sys
import time

FPS = 24
SR = 48000
SPF = SR // FPS          # audio samples per video frame (2000)
W, H = 1920, 1080
DECLICK = 384            # 8 ms at 48 kHz
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
KINDS = ("cut", "dissolve", "fade", "j", "l")


class EditError(Exception):
    pass


# ----------------------------------------------------------------- helpers

def _run(cmd, what):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace").strip().splitlines()
        raise EditError("%s failed (rc=%d): %s\n  cmd: %s" % (
            what, p.returncode, "\n  ".join(err[-12:]), " ".join(cmd)[:2000]))
    return p.stdout


def _ratio(s):
    try:
        if "/" in s:
            a, b = s.split("/")
            return float(a) / float(b) if float(b) else 0.0
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mmss(t):
    t = max(0.0, float(t))
    return "%02d:%02d" % (int(t // 60), int(t % 60))


def _t(frames):
    return round(frames / FPS, 4)


def _load(edit):
    if isinstance(edit, (str, os.PathLike)):
        with open(edit) as fh:
            return json.load(fh)
    return edit


def _ncpu():
    """CPUs usable by this process: affinity, capped by a cgroup v2/v1 CPU quota."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 4
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            n = min(n, max(1, int(int(q) / int(p))))
    except (OSError, ValueError):
        try:
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0:
                n = min(n, max(1, q // p))
        except (OSError, ValueError):
            pass
    return n


def _jobs(edit):
    cap = 2 if NVENC else 1        # the CPUs are shared (no heavy compute on CPUs): edit.json "jobs" cannot raise it
    j = edit.get("jobs") or os.environ.get("FILM_EDIT_JOBS")
    return max(1, min(cap, int(j))) if j else cap


# ------------------------------------------------------------------- probe

def probe(path):
    """ffprobe -> {duration, width, height, fps, vcodec, acodec, sample_rate,
    channels, mbps (format), v_mbps, nb_frames, v_duration, a_duration, ...}"""
    if not os.path.isfile(path):
        raise EditError("file not found: %s" % path)
    out = _run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format",
                "-show_streams", path], "ffprobe %s" % path)
    j = json.loads(out)
    fmt = j.get("format", {})
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), None)
    r = {"path": path, "duration": _f(fmt.get("duration")),
         "mbps": round(_f(fmt.get("bit_rate")) / 1e6, 3) if _f(fmt.get("bit_rate")) else None,
         "format": fmt.get("format_name"), "has_video": v is not None, "has_audio": a is not None}
    if v:
        fps = _ratio(v.get("avg_frame_rate")) or _ratio(v.get("r_frame_rate"))
        r.update({"width": v.get("width"), "height": v.get("height"),
                  "fps": round(fps, 4), "vcodec": v.get("codec_name"),
                  "pix_fmt": v.get("pix_fmt"), "v_duration": _f(v.get("duration")),
                  "nb_frames": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None,
                  "v_mbps": round(_f(v.get("bit_rate")) / 1e6, 3) if _f(v.get("bit_rate")) else None})
    if a:
        r.update({"acodec": a.get("codec_name"), "sample_rate": int(a.get("sample_rate") or 0),
                  "channels": a.get("channels"), "a_duration": _f(a.get("duration"))})
    return r


# -------------------------------------------------------------------- plan

def parse_transition(s, seg_id="?"):
    if s is None or s == "":
        return "cut", 0.0
    s = str(s).strip().lower()
    if s == "cut":
        return "cut", 0.0
    kind, _, d = s.partition(":")
    if kind not in KINDS or kind == "cut":
        raise EditError("segment %s: unknown transition %r (use cut, dissolve:D, fade:D, j:D, l:D)"
                        % (seg_id, s))
    D = _f(d)
    if D is None or D <= 0:
        raise EditError("segment %s: transition %r needs a positive duration in seconds" % (seg_id, s))
    if D > 10:
        raise EditError("segment %s: transition %r longer than 10 s" % (seg_id, s))
    return kind, D


def _src_frames(p):
    """Length of the source in 24 fps frames."""
    if p.get("nb_frames") and abs((p.get("fps") or 0) - FPS) < 0.01:
        return p["nb_frames"]
    d = p.get("v_duration") or p.get("duration") or 0.0
    return int(math.floor(d * FPS + 0.01))


def plan(edit, _probes=None):
    """Validate the edit and compute the timeline (no rendering).  Frames are
    24 fps frames; *_t fields are seconds."""
    edit = _load(edit)
    segs_in = edit.get("segments") or []
    if not segs_in:
        raise EditError("edit has no segments")
    strict = bool(edit.get("strict", False))
    warnings = []
    probes = {} if _probes is None else _probes
    segs = []
    seen = set()
    for k, s in enumerate(segs_in):
        sid = str(s.get("id") or "seg%02d" % (k + 1))
        if sid in seen:
            raise EditError("duplicate segment id %s" % sid)
        seen.add(sid)
        f = s.get("file")
        if not f or not os.path.isfile(f):
            raise EditError("segment %s: file not found: %s" % (sid, f))
        if f not in probes:
            probes[f] = probe(f)
        p = probes[f]
        if not p.get("has_video"):
            raise EditError("segment %s: no video stream in %s" % (sid, f))
        rescale = (p["width"], p["height"]) != (W, H)
        refps = abs((p.get("fps") or 0) - FPS) > 0.01
        if rescale or refps:
            msg = "segment %s: %s is %sx%s@%s, expected %dx%d@%d" % (
                sid, os.path.basename(f), p["width"], p["height"], p.get("fps"), W, H, FPS)
            if strict:
                raise EditError(msg + " (strict)")
            warnings.append(msg + " -> " + " + ".join(
                ([] if not rescale else ["rescaled to fit 1920x1080 with black pad"]) +
                ([] if not refps else ["resampled to 24 fps"])))
        if not p.get("has_audio"):
            warnings.append("segment %s: no audio stream, using silence" % sid)
        n_src = _src_frames(p)
        a = _f(s.get("in")) or 0.0
        b = _f(s.get("out"))
        fa = int(round(a * FPS))
        fb = n_src if b is None else int(round(b * FPS))
        if b is not None and b > n_src / FPS + 0.1:
            raise EditError("segment %s: out=%.3f beyond source end %.3f" % (sid, b, n_src / FPS))
        fb = min(fb, n_src)
        if fa < 0 or fb - fa < FPS // 2:
            raise EditError("segment %s: bad trim in=%s out=%s (source %.3f s); need >= 0.5 s"
                            % (sid, s.get("in"), s.get("out"), n_src / FPS))
        kind, D = parse_transition(s.get("transition"), sid)
        segs.append({"id": sid, "file": f, "fa": fa, "L": fb - fa, "kind": kind, "D": D,
                     "d": max(1, int(round(D * FPS))) if kind != "cut" else 0,
                     "rescale": rescale or refps, "has_audio": p.get("has_audio", False)})

    n = len(segs)
    # per-segment head/tail frames consumed by transition pieces
    for s in segs:
        s["H"] = 0
        s["T"] = 0
        s["tail_fade"] = 0
    bounds = []
    for i in range(n - 1):
        A, B = segs[i], segs[i + 1]
        kind, d = A["kind"], A["d"]
        if kind in ("dissolve", "j", "l"):
            A["T"] = d
            B["H"] = d
            o, d1, d2 = d, d, d
        elif kind == "fade":
            d1 = d // 2
            d2 = d - d1
            A["T"] = d1
            B["H"] = d2
            o = 0
        else:
            o, d1, d2 = 0, 0, 0
        bounds.append({"i": i, "kind": kind, "d": d, "o": o, "d1": d1, "d2": d2})
    last = segs[-1]
    if last["kind"] == "fade":
        last["tail_fade"] = last["d"]
    elif last["kind"] != "cut":
        warnings.append("segment %s: transition %s on the last segment ignored" % (last["id"], last["kind"]))
    for s in segs:
        s["N"] = s["L"] - s["H"] - s["T"]
        if s["N"] < 1:
            raise EditError("segment %s: %.2f s is too short for its transitions (head %.2f + tail %.2f s)"
                            % (s["id"], s["L"] / FPS, s["H"] / FPS, s["T"] / FPS))
        if s["tail_fade"] > s["N"]:
            raise EditError("segment %s: final fade longer than the segment body" % s["id"])

    cards = {}
    for key in ("title", "credits"):
        c = edit.get(key)
        if not c:
            continue
        img = c.get("image")
        if not img or not os.path.isfile(img):
            raise EditError("%s: image not found: %s" % (key, img))
        secs = _f(c.get("seconds")) or 0
        if secs <= 0:
            raise EditError("%s: seconds must be > 0" % key)
        nf = int(round(secs * FPS))
        fd = int(round((_f(c.get("fade")) if c.get("fade") is not None else 0.7) * FPS))
        fd = max(0, min(fd, nf // 2))
        cards[key] = {"image": img, "N": nf, "fade": fd}

    # timeline
    pos = cards["title"]["N"] if "title" in cards else 0
    for i, s in enumerate(segs):
        s["S"] = pos                       # first film frame of this segment's material
        prev = bounds[i - 1] if i else None
        s["pic"] = pos + (prev["o"] if prev and prev["kind"] == "j" else 0)
        if i < n - 1:
            pos = pos + s["L"] - bounds[i]["o"]
        else:
            pos = pos + s["L"]
    seg_end = pos
    for b in bounds:
        B = segs[b["i"] + 1]
        st = B["S"]
        if b["kind"] == "dissolve":
            at, win = st + b["o"] / 2.0, (st, st + b["o"])
        elif b["kind"] == "j":
            at, win = st + b["o"], (st, st + b["o"])
        elif b["kind"] == "l":
            at, win = st, (st, st + b["o"])
        elif b["kind"] == "fade":
            at, win = st, (st - b["d1"], st + b["d2"])
        else:
            at, win = st, (st, st)
        b.update({"at": at, "win": win})
    total = seg_end + (cards["credits"]["N"] if "credits" in cards else 0)
    seg_sum = sum(s["L"] for s in segs)
    overlaps = sum(b["o"] for b in bounds)
    card_frames = sum(c["N"] for c in cards.values())

    music = []
    for m in edit.get("music") or []:
        mf = m.get("file")
        if not mf or not os.path.isfile(mf):
            raise EditError("music file not found: %s" % mf)
        if mf not in probes:
            probes[mf] = probe(mf)
        if not probes[mf].get("has_audio"):
            raise EditError("music file has no audio: %s" % mf)
        mlen = probes[mf].get("a_duration") or probes[mf].get("duration") or 0.0
        off = _f(m.get("offset")) or 0.0
        start = max(0.0, _f(m.get("start")) or 0.0)
        end = _f(m.get("end"))
        end = min(total / FPS, start + max(0.0, mlen - off), end if end is not None else 1e9)
        if end - start <= 0.05:
            warnings.append("music %s: nothing to place (start %.2f >= end %.2f)" % (mf, start, end))
            continue
        fade = max(0.0, min(_f(m.get("fade")) if m.get("fade") is not None else 2.0, (end - start) / 2))
        music.append({"file": mf, "start": start, "end": end, "offset": off, "fade": fade,
                      "gain_db": _f(m.get("gain_db")) if m.get("gain_db") is not None else -14.0})

    return {"segments": segs, "bounds": bounds, "cards": cards, "music": music,
            "total_frames": total, "expected": _t(total), "seg_sum": _t(seg_sum),
            "overlaps": _t(overlaps), "cards_t": _t(card_frames), "warnings": warnings,
            "crf": int(edit.get("crf") or 19), "probes": probes}


def _public_plan(P):
    return {
        "expected": P["expected"], "segments_sum": P["seg_sum"], "overlaps": P["overlaps"],
        "cards": P["cards_t"], "warnings": P["warnings"],
        "segments": [{"id": s["id"], "start": _t(s["S"]), "picture_start": _t(s["pic"]),
                      "start_mmss": mmss(s["pic"] / FPS), "len": _t(s["L"]),
                      "src_in": _t(s["fa"]), "src_out": _t(s["fa"] + s["L"]),
                      "rescaled": s["rescale"]} for s in P["segments"]],
        "boundaries": _boundaries(P),
    }


def _boundaries(P):
    segs = P["segments"]
    out = []
    for b in P["bounds"]:
        A, B = segs[b["i"]], segs[b["i"] + 1]
        out.append({"after": A["id"], "before": B["id"],
                    "transition": b["kind"] + ("" if b["kind"] == "cut" else ":%g" % A["D"]),
                    "at": round(b["at"] / FPS, 4),
                    "window": [_t(b["win"][0]), _t(b["win"][1])]})
    return out


# ---------------------------------------------------------------- assemble

_THREADS = [0]
# FILM_ENCODER=nvenc: H.264 on the GPU's video engine (L40; the H200 has none) and decoding on the GPU, so the CPUs
# only run the filters. `film assemble` sets it when it runs itself as a gpulake job on an L40.
NVENC = os.environ.get("FILM_ENCODER") == "nvenc"


def _enc(crf, nframes, out):
    th = ["-threads", str(_THREADS[0])] if _THREADS[0] else []
    if NVENC:
        vc = ["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
              "-maxrate", "18M", "-bufsize", "36M", "-bf", "3", "-pix_fmt", "yuv420p"]
    else:
        vc = ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"] + th
    return vc + [
            "-profile:v", "high", "-g", "48", "-keyint_min", "24",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv",
            "-c:a", "pcm_s16le", "-ar", str(SR), "-ac", "2", "-f", "mov", out]


_FILL = [False]   # edit "fit": "fill" -> scale up and crop the overflow (no bars) instead of fitting with black bars


def _vchain(nframes, rescale):
    if rescale and _FILL[0]:
        sc = ("scale=%d:%d:force_original_aspect_ratio=increase:flags=lanczos,crop=%d:%d," % (W, H, W, H))
    else:
        sc = ("scale=%d:%d:force_original_aspect_ratio=decrease:flags=lanczos,"
              "pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=black," % (W, H, W, H)) if rescale else ""
    return ("setpts=PTS-STARTPTS,fps=%d,%ssetsar=1,format=yuv420p,"
            "tpad=stop=-1:stop_mode=clone,trim=end_frame=%d,setpts=PTS-STARTPTS"
            % (FPS, sc, nframes))


def _vin(seg, frame_off, nframes):
    """Input args to read `nframes` of the segment's picture starting at
    trimmed-segment-relative frame `frame_off`."""
    f = seg["fa"] + frame_off
    ss = max(0.0, (f - 0.25) / FPS)  # accurate seek lands exactly on frame f
    hw = ["-hwaccel", "cuda"] if NVENC else []
    return hw + ["-ss", "%.5f" % ss, "-t", "%.4f" % (nframes / FPS + 1.0), "-i", seg["file"]]


def _achain(s0, s1, extra=""):
    return ("atrim=start_sample=%d:end_sample=%d,asetpts=N/SR/TB%s"
            % (s0, s1, ("," + extra) if extra else ""))


AFMT = "aformat=sample_fmts=s16:sample_rates=%d:channel_layouts=stereo" % SR


def _extract_wav(seg, out):
    """Trimmed segment audio -> 48 kHz stereo s16 WAV of exactly L*2000 samples."""
    ns = seg["L"] * SPF
    if seg["has_audio"]:
        cmd = [FFMPEG, "-nostdin", "-y", "-v", "error", "-ss", "%.5f" % (seg["fa"] / FPS),
               "-t", "%.4f" % (seg["L"] / FPS + 1.0), "-i", seg["file"], "-map", "0:a:0",
               # async + min_hard_comp: follow the source's audio timestamps (drop
               # overlapping / fill missing samples, e.g. sources that were themselves
               # concatenated with -c copy), so picture and sound stay locked by pts
               "-af", "aresample=%d:async=1:min_hard_comp=0.005:first_pts=0,%s,apad,atrim=end_sample=%d"
               % (SR, AFMT, ns),
               "-c:a", "pcm_s16le", out]
    else:
        cmd = [FFMPEG, "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
               "anullsrc=r=%d:cl=stereo" % SR, "-af", "atrim=end_sample=%d" % ns,
               "-c:a", "pcm_s16le", out]
    _run(cmd, "audio extract %s" % seg["id"])


def _render_body(seg, wav, crf, out):
    N, Hh = seg["N"], seg["H"]
    s0, s1 = Hh * SPF, (Hh + N) * SPF
    vf = _vchain(N, seg["rescale"])
    af = []
    # de-click only at edges that are hard cuts (or film start/end);
    # edges adjacent to a transition piece are sample-continuous.
    if Hh == 0:
        af.append("afade=t=in:ss=0:ns=%d" % DECLICK)
    if seg["T"] == 0:
        af.append("afade=t=out:ss=%d:ns=%d" % (N * SPF - DECLICK, DECLICK))
    tf = seg.get("tail_fade", 0)
    if tf:
        vf += ",fade=t=out:s=%d:n=%d" % (N - tf, tf)
        af.append("afade=t=out:ss=%d:ns=%d:curve=qsin" % ((N - tf) * SPF, tf * SPF))
    af.append(AFMT)
    fc = "[0:v]%s[v];[1:a]%s[a]" % (vf, _achain(s0, s1, ",".join(af)))
    cmd = ([FFMPEG, "-nostdin", "-y", "-v", "error"] + _vin(seg, Hh, N) + ["-i", wav,
           "-filter_complex", fc, "-map", "[v]", "-map", "[a]"] + _enc(crf, N, out))
    _run(cmd, "render body %s" % seg["id"])


def _render_transition(b, A, B, wavA, wavB, crf, out):
    kind = b["kind"]
    LA = A["L"]
    if kind == "fade":
        d1, d2 = b["d1"], b["d2"]
        N = d1 + d2
        fc = ("[0:v]{va},fade=t=out:s=0:n={d1}[va];[1:v]{vb},fade=t=in:s=0:n={d2}[vb];"
              "[2:a]{aa}[aa];[3:a]{ab}[ab];[va][aa][vb][ab]concat=n=2:v=1:a=1[v][a0];"
              "[a0]{fmt}[a]").format(
            va=_vchain(d1, A["rescale"]), vb=_vchain(d2, B["rescale"]), d1=d1, d2=d2,
            aa=_achain((LA - d1) * SPF, LA * SPF, "afade=t=out:ss=0:ns=%d:curve=qsin" % (d1 * SPF)),
            ab=_achain(0, d2 * SPF, "afade=t=in:ss=0:ns=%d:curve=qsin" % (d2 * SPF)), fmt=AFMT)
        ins = _vin(A, LA - d1, d1) + _vin(B, 0, d2)
    else:
        o = b["o"]
        N = o
        ns = o * SPF
        if kind == "dissolve":
            a_fx = "afade=t=out:ss=0:ns=%d:curve=qsin" % ns
            b_fx = "afade=t=in:ss=0:ns=%d:curve=qsin" % ns
            vfc = ("[0:v]%s[va];[1:v]%s[vb];[va][vb]xfade=transition=fade:duration=%.5f:offset=0,"
                   "trim=end_frame=%d[v]" % (_vchain(o, A["rescale"]), _vchain(o, B["rescale"]), o / FPS, o))
            ins = _vin(A, LA - o, o) + _vin(B, 0, o)
            ai = (2, 3)
        elif kind == "j":   # outgoing picture, incoming audio comes in early
            a_fx = "afade=t=out:ss=0:ns=%d:curve=qsin" % ns
            b_fx = "afade=t=in:ss=0:ns=%d:curve=qsin" % max(DECLICK, ns // 2)
            vfc = "[0:v]%s[v]" % _vchain(o, A["rescale"])
            ins = _vin(A, LA - o, o)
            ai = (1, 2)
        else:               # "l": incoming picture, outgoing audio carries over
            a_fx = "afade=t=out:ss=%d:ns=%d:curve=qsin" % (ns - ns // 2, ns // 2)
            b_fx = "afade=t=in:ss=0:ns=%d:curve=qsin" % ns
            vfc = "[0:v]%s[v]" % _vchain(o, B["rescale"])
            ins = _vin(B, 0, o)
            ai = (1, 2)
        fc = ("%s;[%d:a]%s[aa];[%d:a]%s[ab];[aa][ab]amix=inputs=2:normalize=0:duration=longest,%s[a]"
              % (vfc, ai[0], _achain((LA - o) * SPF, LA * SPF, a_fx), ai[1], _achain(0, ns, b_fx), AFMT))
    cmd = ([FFMPEG, "-nostdin", "-y", "-v", "error"] + ins + ["-i", wavA, "-i", wavB,
           "-filter_complex", fc, "-map", "[v]", "-map", "[a]"] + _enc(crf, N, out))
    _run(cmd, "render %s %s->%s" % (kind, A["id"], B["id"]))


def _render_card(card, crf, out, what):
    N, fd = card["N"], card["fade"]
    v = ("color=c=black:s=%dx%d:r=%d[bg];[0:v]scale=%d:%d:force_original_aspect_ratio=decrease,"
         "format=rgba[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1:format=rgb,"
         "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,trim=end_frame=%d,"
         "setpts=PTS-STARTPTS" % (W, H, FPS, W, H, N))
    if fd:
        v += ",fade=t=in:s=0:n=%d,fade=t=out:s=%d:n=%d" % (fd, N - fd, fd)
    fc = "%s[v];[1:a]atrim=end_sample=%d,%s[a]" % (v, N * SPF, AFMT)
    cmd = [FFMPEG, "-nostdin", "-y", "-v", "error", "-loop", "1", "-framerate", str(FPS),
           "-t", "%.4f" % (N / FPS + 1.0), "-i", card["image"],
           "-f", "lavfi", "-i", "anullsrc=r=%d:cl=stereo" % SR,
           "-filter_complex", fc, "-map", "[v]", "-map", "[a]"] + _enc(crf, N, out)
    _run(cmd, "render %s card" % what)


def _final(list_path, P, out_path):
    music = P["music"]
    total = P["total_frames"]
    cmd = [FFMPEG, "-nostdin", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_path]
    for m in music:
        cmd += ["-i", m["file"]]
    cmd += ["-map", "0:v:0", "-c:v", "copy"]
    if music:
        parts, labels = [], ["[main]"]
        parts.append("[0:a]aformat=sample_fmts=fltp:channel_layouts=stereo[main]")
        for k, m in enumerate(music, 1):
            dur = m["end"] - m["start"]
            ms = int(round(m["start"] * 1000))
            chain = ("aresample=%d,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                     "atrim=start=%.4f:end=%.4f,asetpts=PTS-STARTPTS" % (SR, m["offset"], m["offset"] + dur))
            if m["fade"] > 0:
                chain += (",afade=t=in:st=0:d=%.3f,afade=t=out:st=%.3f:d=%.3f"
                          % (m["fade"], dur - m["fade"], m["fade"]))
            chain += ",volume=%.2fdB" % m["gain_db"]
            if ms > 0:
                chain += ",adelay=delays=%d:all=1" % ms
            parts.append("[%d:a]%s[m%d]" % (k, chain, k))
            labels.append("[m%d]" % k)
        parts.append("%samix=inputs=%d:normalize=0:duration=first:dropout_transition=0,"
                     "alimiter=limit=0.97:level=0:attack=5:release=50:latency=1,"
                     "apad,atrim=end_sample=%d,"
                     "aformat=sample_fmts=fltp:sample_rates=%d:channel_layouts=stereo[aout]"
                     % ("".join(labels), len(labels), total * SPF, SR))
        cmd += ["-filter_complex", ";".join(parts), "-map", "[aout]"]
    else:
        cmd += ["-map", "0:a:0"]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
            "-movflags", "+faststart", out_path]
    _run(cmd, "final concat/mux")


def assemble(edit, out_path, tmp_dir, jobs=None, keep_tmp=False):
    """Render the edit to out_path.  Returns {out, duration, expected, av_diff,
    mbps, boundaries, seconds_taken, ...}.  Raises EditError on bad input."""
    t0 = time.time()
    edit = _load(edit)
    _FILL[0] = edit.get("fit") == "fill"
    P = plan(edit)
    crf = P["crf"]
    segs, bounds, cards = P["segments"], P["bounds"], P["cards"]
    jobs = jobs or _jobs(edit)
    _THREADS[0] = max(1, min(int(os.environ.get("FILM_ENCODE_THREADS", "2")), _ncpu() // jobs))   # <= the watchdog's 2 cores
    work = os.path.join(tmp_dir, "film_edit_%d_%d" % (os.getpid(), int(t0)))
    os.makedirs(work, exist_ok=True)
    od = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(od, exist_ok=True)
    try:
        # 1) per-segment audio, sample-exact
        wavs = {s["id"]: os.path.join(work, "a_%03d.wav" % k) for k, s in enumerate(segs)}
        with cf.ThreadPoolExecutor(max(jobs, 4)) as ex:
            list(ex.map(lambda s: _extract_wav(s, wavs[s["id"]]), segs))
        # 2) pieces in film order
        tasks = []
        if "title" in cards:
            tasks.append(("card", cards["title"], "title"))
        for i, s in enumerate(segs):
            tasks.append(("body", s))
            if i < len(bounds) and bounds[i]["kind"] != "cut":
                tasks.append(("trans", bounds[i]))
        if "credits" in cards:
            tasks.append(("card", cards["credits"], "credits"))
        paths = [os.path.join(work, "p_%04d.mov" % k) for k in range(len(tasks))]
        nfr = [t[1]["N"] if t[0] != "trans" else
               (t[1]["o"] if t[1]["o"] else t[1]["d1"] + t[1]["d2"]) for t in tasks]

        def do(k):
            t = tasks[k]
            if t[0] == "card":
                _render_card(t[1], crf, paths[k], t[2])
            elif t[0] == "body":
                _render_body(t[1], wavs[t[1]["id"]], crf, paths[k])
            else:
                b = t[1]
                A, B = segs[b["i"]], segs[b["i"] + 1]
                _render_transition(b, A, B, wavs[A["id"]], wavs[B["id"]], crf, paths[k])
            return k

        # longest first for better packing
        order = sorted(range(len(tasks)), key=lambda k: -nfr[k])
        t_r = time.time()
        with cf.ThreadPoolExecutor(jobs) as ex:
            for fut in cf.as_completed([ex.submit(do, k) for k in order]):
                fut.result()
        t_render = time.time() - t_r
        for w in wavs.values():
            os.remove(w)
        lst = os.path.join(work, "list.txt")
        with open(lst, "w") as fh:
            # explicit durations: MOV format durations are rounded to ms, which
            # would leave sub-ms timestamp gaps (and audio drop-outs) at joins
            for p, nf in zip(paths, nfr):
                fh.write("file '%s'\nduration %.6f\n" % (p.replace("'", "'\\''"), nf / FPS))
        # 3) concat (-c copy) + single AAC encode (+ music)
        t_f = time.time()
        _final(lst, P, out_path)
        t_final = time.time() - t_f
    finally:
        if not keep_tmp:
            shutil.rmtree(work, ignore_errors=True)
    # 4) verify
    q = probe(out_path)
    vd = q.get("v_duration") or q.get("duration")
    ad = q.get("a_duration") or 0.0
    problems = []
    if (q.get("width"), q.get("height")) != (W, H):
        problems.append("size %sx%s" % (q.get("width"), q.get("height")))
    if abs((q.get("fps") or 0) - FPS) > 0.01:
        problems.append("fps %s" % q.get("fps"))
    if q.get("vcodec") != "h264" or q.get("acodec") != "aac":
        problems.append("codecs %s/%s" % (q.get("vcodec"), q.get("acodec")))
    av = abs(vd - ad) if ad else None
    if av is None or av >= 0.1:
        problems.append("A/V duration diff %s" % av)
    if abs(vd - P["expected"]) > 0.1:
        problems.append("duration %.3f vs expected %.3f" % (vd, P["expected"]))
    if q.get("nb_frames") and q["nb_frames"] != P["total_frames"]:
        problems.append("frames %d vs expected %d" % (q["nb_frames"], P["total_frames"]))
    res = {"out": out_path, "duration": round(q.get("duration") or vd, 3),
           "v_duration": round(vd, 3), "a_duration": round(ad, 3),
           "expected": P["expected"], "expected_parts": {
               "segments_sum": P["seg_sum"], "overlaps": P["overlaps"], "cards": P["cards_t"]},
           "av_diff": round(av, 4) if av is not None else None,
           "mbps": q.get("v_mbps") or q.get("mbps"), "total_mbps": q.get("mbps"),
           "frames": q.get("nb_frames"), "expected_frames": P["total_frames"],
           "size_mb": round(os.path.getsize(out_path) / 1e6, 1),
           "width": q.get("width"), "height": q.get("height"), "fps": q.get("fps"),
           "boundaries": _boundaries(P),
           "segments": _public_plan(P)["segments"],
           "pieces": len(paths), "jobs": jobs,
           "warnings": P["warnings"], "ok": not problems, "problems": problems,
           "timing": {"render": round(t_render, 1), "final": round(t_final, 1)},
           "seconds_taken": round(time.time() - t0, 1)}
    if problems:
        sys.stderr.write("film_edit: VERIFY FAILED: %s\n" % "; ".join(problems))
    return res


# ------------------------------------------------------- seams / storyboard

def _grab(path, t, w, h):
    """One RGB frame (h, w, 3) at source time t (accurate seek), fit+padded."""
    import numpy as np
    vf = ("scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2,format=rgb24"
          % (w, h, w, h))
    raw = _run([FFMPEG, "-nostdin", "-v", "error", "-ss", "%.5f" % max(0.0, t), "-i", path,
                "-frames:v", "1", "-vf", vf, "-f", "rawvideo", "-"], "grab %s@%.3f" % (path, t))
    if len(raw) < w * h * 3:
        return np.zeros((h, w, 3), np.uint8)
    return np.frombuffer(raw[:w * h * 3], np.uint8).reshape(h, w, 3)


def _font(size, bold=False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def _grab_many(reqs, jobs):
    with cf.ThreadPoolExecutor(jobs) as ex:
        return list(ex.map(lambda r: _grab(*r), reqs))


def seams(edit, out_dir, n=6, jobs=8):
    """Per boundary one JPEG: top row = outgoing segment's last 1.0 s (n frames),
    bottom row = incoming segment's first 1.0 s, 320 px wide frames, labelled."""
    from PIL import Image, ImageDraw
    edit = _load(edit)
    P = plan(edit)
    segs = P["segments"]
    os.makedirs(out_dir, exist_ok=True)
    fw, fh, bar, lab = 320, 180, 34, 22
    span = min(FPS, *(s["L"] for s in segs)) if segs else FPS
    out = []
    for b, pub in zip(P["bounds"], _boundaries(P)):
        A, B = segs[b["i"]], segs[b["i"] + 1]
        stepn = max(1, n - 1)
        fr_a = [A["L"] - 1 - round((n - 1 - k) * (span - 1) / stepn) for k in range(n)]
        fr_b = [round(k * (span - 1) / stepn) for k in range(n)]
        reqs = [(A["file"], (A["fa"] + f - 0.25) / FPS, fw, fh) for f in fr_a] + \
               [(B["file"], (B["fa"] + f - 0.25) / FPS, fw, fh) for f in fr_b]
        imgs = _grab_many(reqs, jobs)
        canvas = Image.new("RGB", (fw * n, bar + 2 * (fh + lab)), (20, 20, 20))
        d = ImageDraw.Draw(canvas)
        d.text((8, 6), "%s  ->  %s    %s    at %.2f s (%s)" % (
            A["id"], B["id"], pub["transition"], pub["at"], mmss(pub["at"])),
            fill=(255, 220, 90), font=_font(20, True))
        def note(row, f):  # how this source frame appears in the film
            kind = b["kind"]
            if row == 0 and f >= A["L"] - A["T"]:
                return {"dissolve": " blend", "fade": " fading", "l": " HIDDEN", "j": ""}[kind]
            if row == 1 and f < B["H"]:
                return {"dissolve": " blend", "fade": " fading", "j": " HIDDEN", "l": ""}[kind]
            return ""
        for row, (seg, frs) in enumerate(((A, fr_a), (B, fr_b))):
            y = bar + row * (fh + lab)
            for k, f in enumerate(frs):
                canvas.paste(Image.fromarray(imgs[row * n + k]), (k * fw, y + lab))
                film = (seg["S"] + f) / FPS
                nt = note(row, f)
                d.text((k * fw + 4, y + 3), "%s %s src %.2f / film %.2f%s" % (
                    "OUT" if row == 0 else "IN", seg["id"], (seg["fa"] + f) / FPS, film, nt),
                    fill=(255, 120, 120) if "HIDDEN" in nt else (230, 230, 230), font=_font(13))
            for k in range(1, n):
                d.line([(k * fw, y + lab), (k * fw, y + lab + fh)], fill=(20, 20, 20), width=2)
        path = os.path.join(out_dir, "seam_%02d_%s_%s.jpg" % (b["i"] + 1, A["id"], B["id"]))
        canvas.save(path, quality=88)
        out.append({"after": A["id"], "before": B["id"], "transition": pub["transition"],
                    "at": pub["at"], "image": path})
    return out


def storyboard(edit, out_dir, per=4, jobs=8):
    """Per segment one JPEG with `per` frames (480 px wide, 2 columns) evenly
    spaced over the trimmed segment, labelled with id + film start time."""
    from PIL import Image, ImageDraw
    edit = _load(edit)
    P = plan(edit)
    os.makedirs(out_dir, exist_ok=True)
    fw, fh, bar, lab = 480, 270, 36, 20
    cols = 2 if per > 1 else 1
    rows = int(math.ceil(per / cols))
    out = []
    for k, s in enumerate(P["segments"]):
        frs = [min(s["L"] - 1, int((j + 0.5) * s["L"] / per)) for j in range(per)]
        imgs = _grab_many([(s["file"], (s["fa"] + f - 0.25) / FPS, fw, fh) for f in frs], jobs)
        canvas = Image.new("RGB", (fw * cols, bar + rows * (fh + lab)), (20, 20, 20))
        d = ImageDraw.Draw(canvas)
        d.text((8, 7), "%s   start %s (%.1f s)   len %.1f s   #%d/%d" % (
            s["id"], mmss(s["pic"] / FPS), s["pic"] / FPS, s["L"] / FPS, k + 1, len(P["segments"])),
            fill=(255, 220, 90), font=_font(20, True))
        for j, f in enumerate(frs):
            x, y = (j % cols) * fw, bar + (j // cols) * (fh + lab)
            canvas.paste(Image.fromarray(imgs[j]), (x, y + lab))
            d.text((x + 4, y + 2), "%s  film %s (%.1f s)" % (s["id"], mmss((s["S"] + f) / FPS),
                                                          (s["S"] + f) / FPS),
                   fill=(230, 230, 230), font=_font(14))
        path = os.path.join(out_dir, "story_%02d_%s.jpg" % (k + 1, s["id"]))
        canvas.save(path, quality=88)
        out.append({"id": s["id"], "start": round(s["pic"] / FPS, 3), "start_mmss": mmss(s["pic"] / FPS),
                    "image": path})
    return out


# --------------------------------------------------------------------- CLI

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe"); p.add_argument("path")
    p = sub.add_parser("plan"); p.add_argument("edit")
    p = sub.add_parser("assemble"); p.add_argument("edit"); p.add_argument("out")
    p.add_argument("--tmp", default=None); p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--keep-tmp", action="store_true")
    p = sub.add_parser("seams"); p.add_argument("edit"); p.add_argument("out_dir")
    p.add_argument("--n", type=int, default=6)
    p = sub.add_parser("storyboard"); p.add_argument("edit"); p.add_argument("out_dir")
    p.add_argument("--per", type=int, default=4)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "probe":
            r = probe(a.path)
        elif a.cmd == "plan":
            r = _public_plan(plan(a.edit))
        elif a.cmd == "assemble":
            tmp = a.tmp or os.path.join(os.path.dirname(os.path.abspath(a.out)), ".film_edit_tmp")
            r = assemble(a.edit, a.out, tmp, jobs=a.jobs, keep_tmp=a.keep_tmp)
            if not a.tmp and not a.keep_tmp:
                try:
                    os.rmdir(tmp)
                except OSError:
                    pass
        elif a.cmd == "seams":
            r = seams(a.edit, a.out_dir, n=a.n)
        else:
            r = storyboard(a.edit, a.out_dir, per=a.per)
    except EditError as e:
        print(json.dumps({"error": str(e)}, indent=1))
        return 2
    print(json.dumps(r, indent=1))
    return 0 if not (isinstance(r, dict) and r.get("ok") is False) else 1


if __name__ == "__main__":
    sys.exit(main())
