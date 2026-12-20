#!/usr/bin/env python3
"""film_voice: is every scripted line said in its character's voice? And fixing the lines that are not.

The models run on astra-media (GPU), never here:
  htdemucs   splits the voices from music and effects
  whisper    finds where each scripted line is said (word timestamps on the voices alone)
  ECAPA + WavLM speaker embeddings compare each line with the character's reference voice /work/bible/voices/<id>.wav
  Seed-VC    converts a line to the reference voice; the output has the input's exact length, so lip sync is kept
This module only cuts audio with ffmpeg (2 threads) and slices arrays.

score = mean cosine similarity (ECAPA, WavLM) to the reference. Calibrated 2026-12-16 on 6 H3 dialogue takes with
3 characters (22 lines):
  - a character's lines in one take against their reference: 0.40-0.70
  - the same lines pitched +-4 semitones (another voice): <= 0.28 (18/18 below 0.36); +-2 semitones: 0.13-0.44
    (15/18 below 0.36)
  - single lines: the speaker's own reference beat every other reference by 0.12 or more (22/22)
  - two characters' references: woman / young man 0.31, two men 0.14-0.16
"""
import io
import json
import os
import subprocess
import tempfile
import zipfile

import numpy as np
import soundfile as sf

import film_media
import film_speech

MIN = float(os.environ.get("FILM_VOICE_MIN", "0.36"))            # a character's lines in one file vs their reference
LINE_MIN = float(os.environ.get("FILM_VOICE_LINE_MIN", "0.22"))  # one line vs its speaker's reference
MARGIN = float(os.environ.get("FILM_VOICE_MARGIN", "0.05"))      # own reference over the closest other character's
DISTINCT = float(os.environ.get("FILM_VOICE_DISTINCT", "0.40"))  # two characters' references at most this alike
SHORT = 1.0          # lines shorter than this (s) are judged only together with the character's other lines
ONE_VOICE = float(os.environ.get("FILM_VOICE_ONE", "0.30"))   # chunks of one reference recording
REF_MIN_S = 3.0       # a reference voice at least this long ...
REF_MIN_SPEECH = 2.0  # ... with at least this much transcribed speech
MIN_TOTAL = 1.5      # a character with less speech than this in a file is not judged
PAD = (0.08, 0.12)   # seconds added before and after a line's words


class VoiceError(RuntimeError):
    pass


def _ff(args):
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "2", *args], capture_output=True, text=True)
    if p.returncode:
        raise VoiceError("ffmpeg: " + (p.stderr or "").strip()[-400:])


def _stems(src, d):
    """SRC's sound at 44.1 kHz stereo, split on the GPU into vocals / no_vocals, plus the vocals at 16 kHz mono"""
    mix = os.path.join(d, "mix.wav")
    _ff(["-i", src, "-vn", "-map", "0:a:0", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", mix])
    try:
        z = film_media.call("separate", [("file", mix)])
    except film_media.MediaError as e:
        raise VoiceError(str(e))
    zipfile.ZipFile(io.BytesIO(z)).extractall(d)
    _ff(["-i", os.path.join(d, "vocals.wav"), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", os.path.join(d, "v16.wav")])
    return {k: os.path.join(d, k + ".wav") for k in ("mix", "vocals", "no_vocals", "v16")}


def _words(wav):
    try:
        r = film_media.call("transcribe", [("file", wav)], {"words": 1})
    except film_media.MediaError as e:
        raise VoiceError(str(e))
    segs = r.get("segments", [])
    return {"words": [{"w": w["word"], "start": w["start"], "end": w["end"]} for s in segs for w in s.get("words") or []],
            "text": " ".join(s["text"] for s in segs).strip()}


def _sims(files):
    """N x N mean (ECAPA, WavLM) cosine similarity"""
    try:
        r = film_media.call("speaker", [("file", f) for f in files], {"model": "both"})
    except film_media.MediaError as e:
        raise VoiceError(str(e))
    return (np.array(r["models"]["ecapa"]["cos"]) + np.array(r["models"]["wavlm"]["cos"])) / 2


def refs(work="/work"):
    """{character id: reference wav}"""
    d = os.path.join(work, "bible", "voices")
    if not os.path.isdir(d):
        return {}
    return {f[:-4]: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".wav")}


# ---------------------------------------------------------------------------------------------------------- check
def analyse(video, lines, R, d):
    """per line and per character: is it said in the character's reference voice? Stems stay in D (for fix)."""
    st = _stems(video, d)
    v, sr = sf.read(st["v16"], dtype="float32")
    tr = _words(st["v16"])
    m = film_speech.match_script(tr, lines)
    res, clips, by_spk = [], [], {}
    for k, l in enumerate(m.get("lines", [])):
        r = {"i": k, "speaker": l["speaker"], "text": l["text"], "found": bool(l["found"])}
        res.append(r)
        if not l["found"]:
            r["voice"] = "not heard (film speech)"
            continue
        if l["speaker"] not in R:
            r["voice"] = "no reference voice"
            continue
        a, b = max(0.0, l["start"] - PAD[0]), min(len(v) / sr, l["end"] + PAD[1])
        c = v[int(a * sr):int(b * sr)]
        r.update(start=round(a, 2), end=round(b, 2), seconds=round(len(c) / sr, 2))
        p = os.path.join(d, f"line{k:03d}.wav")
        sf.write(p, c, sr)
        clips.append((k, p))
        by_spk.setdefault(l["speaker"], []).append(c)
    aggs = []
    for s, cs in by_spk.items():
        p = os.path.join(d, f"all_{s}.wav")
        sf.write(p, np.concatenate(cs), sr)
        aggs.append((s, p))
    ids, spk = list(R), {}
    if clips:
        S = _sims([p for _, p in clips] + [p for _, p in aggs] + [R[i] for i in ids])
        n0 = len(clips) + len(aggs)
        for row, (k, _) in enumerate(clips):
            r = res[k]
            own = float(S[row, n0 + ids.index(r["speaker"])])
            others = [(float(S[row, n0 + j]), i) for j, i in enumerate(ids) if i != r["speaker"]]
            ob, oi = max(others) if others else (None, None)
            r.update(score=round(own, 3), closest_other=oi, other_score=None if ob is None else round(ob, 3))
            if r["seconds"] < SHORT:
                r["voice"] = "short: judged with the character's other lines"
            elif own < LINE_MIN or (ob is not None and own - ob < MARGIN):
                r["voice"] = "wrong voice" + (f": sounds more like {oi}" if ob is not None and ob >= own else "")
            else:
                r["voice"] = "ok"
        for row, (s, _) in enumerate(aggs):
            sc = float(S[len(clips) + row, n0 + ids.index(s)])
            tot = sum(len(c) for c in by_spk[s]) / sr
            spk[s] = {"score": round(sc, 3), "seconds": round(tot, 1), "lines": len(by_spk[s]),
                      "voice": "ok" if sc >= MIN else ("too little speech to judge" if tot < MIN_TOTAL else
                                                      "not their voice")}
    bad_lines = [r for r in res if r.get("voice", "").startswith("wrong")]
    bad_spk = {s: v for s, v in spk.items() if v["voice"] == "not their voice"}
    return {"lines": res, "speakers": spk, "ok": not bad_lines and not bad_spk,
            "wrong_lines": len(bad_lines), "wrong_speakers": sorted(bad_spk),
            "no_reference": sorted({r["speaker"] for r in res if r.get("voice") == "no reference voice"}),
            "heard": tr["text"], "thresholds": {"character": MIN, "line": LINE_MIN, "margin": MARGIN}}


def check(video, lines, R):
    with tempfile.TemporaryDirectory(prefix="film_voice_") as d:
        return analyse(video, lines, R, d)


# ------------------------------------------------------------------------------------------------------------ fix
def _vc(src16, target, d, k, steps):
    try:
        w = film_media.call("vc", [("source", src16), ("target", target)], {"model": "seedvc", "steps": steps})
    except film_media.MediaError as e:
        raise VoiceError(str(e))
    p = os.path.join(d, f"vc{k:03d}.wav")
    open(p, "wb").write(w)
    q = os.path.join(d, f"vc{k:03d}_44.wav")
    _ff(["-i", p, "-ac", "1", "-ar", "44100", "-c:a", "pcm_f32le", q])
    y, _ = sf.read(q, dtype="float32")
    return y


def fix(video, lines, R, out, speakers=None, steps=25):
    """convert the lines that fail (or all lines of SPEAKERS) to the reference voice with Seed-VC and write OUT with
    the same picture; outside those lines the sound is untouched. Returns before/after."""
    with tempfile.TemporaryDirectory(prefix="film_voicefix_") as d:
        before = analyse(video, lines, R, d)
        want = set(speakers or []) or set(before["wrong_speakers"])
        todo = [r for r in before["lines"] if "start" in r and r["speaker"] in R and
                (r["speaker"] in want or r.get("voice", "").startswith("wrong"))]
        if not todo:
            return {"changed": [], "before": _brief(before), "note": "nothing to fix: every judged line is in its voice"}
        mix, sr = sf.read(os.path.join(d, "mix.wav"), dtype="float32", always_2d=True)
        voc, _ = sf.read(os.path.join(d, "vocals.wav"), dtype="float32", always_2d=True)
        v16, _ = sf.read(os.path.join(d, "v16.wav"), dtype="float32")
        outmix = mix.copy()
        fade = int(0.02 * sr)
        changed = []
        for r in todo:
            a, b = r["start"], r["end"]
            src = os.path.join(d, f"src{r['i']:03d}.wav")
            sf.write(src, v16[int(a * 16000):int(b * 16000)], 16000)
            y = _vc(src, R[r["speaker"]], d, r["i"], steps)
            i0, n = int(round(a * sr)), int(round((b - a) * sr))
            n = min(n, len(mix) - i0)
            y = np.pad(y, (0, max(0, n - len(y))))[:n]
            orig = voc[i0:i0 + n]
            g = float(np.sqrt(np.mean(orig ** 2)) / max(np.sqrt(np.mean(y ** 2)), 1e-6))
            y = (y * min(g, 8.0))[:, None]
            w = np.ones(n, np.float32)
            f = min(fade, n // 4)
            if f:
                w[:f] = np.linspace(0, 1, f)
                w[-f:] = np.linspace(1, 0, f)
            w = w[:, None]
            outmix[i0:i0 + n] = mix[i0:i0 + n] - orig * w + y * w     # take the old voice out, put the new one in
            changed.append({"i": r["i"], "speaker": r["speaker"], "text": r["text"], "start": a, "end": b,
                            "score_before": r.get("score")})
        peak = float(np.max(np.abs(outmix)))
        if peak > 0.98:
            outmix *= 0.98 / peak
        wav = os.path.join(d, "fixed.wav")
        sf.write(wav, outmix, sr, subtype="PCM_16")
        tmp = out + ".part.mp4"
        _ff(["-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
             "-movflags", "+faststart", tmp])
        os.replace(tmp, out)
    after = check(out, lines, R)
    sc = {r["i"]: r.get("score") for r in after["lines"]}
    for c in changed:
        c["score_after"] = sc.get(c["i"])
    return {"out": out, "changed": changed, "before": _brief(before), "after": _brief(after), "ok": after["ok"]}


def _brief(rec):
    return {"ok": rec["ok"], "speakers": rec["speakers"], "wrong_lines": rec["wrong_lines"],
            "wrong_speakers": rec["wrong_speakers"]}


# ------------------------------------------------------------------------------------------------------ references
def make_ref(cid, src, work="/work", start=None, end=None):
    """the reference voice of character CID from a take or recording SRC (the voices alone, START-END s)"""
    vd = os.path.join(work, "bible", "voices")
    os.makedirs(vd, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="film_voiceref_") as d:
        st = _stems(src, d)
        v, sr = sf.read(st["v16"], dtype="float32")
        a = int((start or 0) * sr)
        b = int(end * sr) if end else len(v)
        c = v[a:b]
        if len(c) < 3 * sr or len(c) > 30 * sr:
            raise VoiceError(f"the reference must be 3-30 s long (this cut is {len(c) / sr:.1f} s): use --start/--end")
        p = os.path.join(d, "cut.wav")
        sf.write(p, c, sr)
        tr = _words(p)
        speech = sum(max(0.0, w["end"] - w["start"]) for w in tr["words"])
        if speech < 2.0:
            raise VoiceError(f"only {speech:.1f} s of words heard in the cut (heard: \"{tr['text']}\"); the reference "
                             f"needs several seconds of this character speaking alone")
        # one person? chunks of about 1.5 s of words must all sound like the same voice (other people score < 0.25)
        chunks, cur = [], []
        for w in tr["words"]:
            cur.append(w)
            if cur[-1]["end"] - cur[0]["start"] >= 1.5:
                chunks.append(cur); cur = []
        if cur and chunks and cur[-1]["end"] - cur[0]["start"] >= 0.8:
            chunks.append(cur)
        one_voice = None
        if len(chunks) >= 2:
            fs_ = []
            for k, ch in enumerate(chunks[:8]):
                f = os.path.join(d, f"chunk{k}.wav")
                sf.write(f, c[int(max(0, ch[0]["start"] - .05) * sr):int((ch[-1]["end"] + .05) * sr)], sr)
                fs_.append(f)
            S = _sims(fs_)
            one_voice = round(float(min(S[i, j] for i in range(len(fs_)) for j in range(i + 1, len(fs_)))), 3)
            if one_voice < ONE_VOICE:
                bad = [(i, j) for i in range(len(fs_)) for j in range(i + 1, len(fs_)) if S[i, j] < ONE_VOICE][0]
                say = lambda ch: " ".join(w["w"] for w in ch)
                raise VoiceError(f"the cut holds more than one voice: \"{say(chunks[bad[0]])}\" and \"{say(chunks[bad[1]])}\" "
                                 f"score {S[bad]:.2f} against each other (one voice scores {ONE_VOICE}+); cut to this "
                                 f"character alone with --start/--end, or make a take where only they speak")
        pk = float(np.max(np.abs(c))) or 1.0
        sf.write(os.path.join(vd, f"{cid}.wav"), c * (0.7 / pk), sr, subtype="PCM_16")
    info = {"id": cid, "from": os.path.abspath(src), "start": start, "end": end, "seconds": round(len(c) / sr, 2),
            "speech_seconds": round(speech, 2), "heard": tr["text"], "one_voice_score": one_voice}
    json.dump(info, open(os.path.join(vd, f"{cid}.json"), "w"), indent=1)
    info["compare"] = compare(work)
    return info


def compare(work="/work"):
    """how alike the characters' reference voices are; saved to bible/voices/check.json for the plan gate"""
    R = refs(work)
    ids = list(R)
    pairs = []
    if len(ids) > 1:
        S = _sims([R[i] for i in ids])
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs.append({"a": ids[i], "b": ids[j], "score": round(float(S[i, j]), 3),
                              "too_alike": float(S[i, j]) > DISTINCT})
    os.makedirs(os.path.join(work, "bible", "voices"), exist_ok=True)
    rec = {"refs": {i: _sha(R[i]) for i in ids}, "pairs": sorted(pairs, key=lambda p: -p["score"]),
           "too_alike": [f"{p['a']} / {p['b']} ({p['score']})" for p in pairs if p["too_alike"]],
           "limit": DISTINCT}
    # a reference must be real speech, long enough to judge and to convert to (film voice ref makes 3-30 s cuts)
    rec["weak"] = []
    for i in ids:
        secs = sf.info(R[i]).duration
        ws = _words(R[i])["words"]
        speech = sum(w["end"] - w["start"] for w in ws)
        if secs < REF_MIN_S or speech < REF_MIN_SPEECH:
            rec["weak"].append(f"{i} ({secs:.1f} s long, {speech:.1f} s of words; needs {REF_MIN_S:.0f} s and "
                               f"{REF_MIN_SPEECH:.0f} s of words)")
    rec["ok"] = not rec["too_alike"] and not rec["weak"]
    json.dump(rec, open(os.path.join(work, "bible", "voices", "check.json"), "w"), indent=1)
    return rec


def _sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
