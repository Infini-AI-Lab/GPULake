#!/usr/bin/env python3
"""film_speech: did the scripted lines get spoken in a take or a cut?

  transcribe(video, cache_dir) -> {"text", "words": [{"w","start","end","p"}], "segments": [{"start","end","text"}],
                                   "model", "seconds", "audio_seconds"}   (or {"error": "no audio"})
  match_script(tr, lines, threshold=0.75) -> per-line {"speaker","text","heard","score","start","end","found"}
                                   plus {"found","total","all_found","extra_speech_s"}

faster-whisper on CPU (int8) with word timestamps and the VAD filter; the model is /opt/whisper/<FILM_WHISPER_MODEL>
(default small.en). Transcripts are cached by the file's sha256 in CACHE/speech-<sha8>.json.

  audio_report(file, out_dir) -> loudness (LUFS, true peak, clipping), RMS per second, silent gaps > 1 s, PNG

CLI:  python3 film_speech.py VIDEO [--script script.json] [--cache DIR] [--threshold 0.75]
      python3 film_speech.py --audio-report FILE [--out DIR]
      script.json is {"lines": [{"speaker": "S1", "text": "..."}, ...]} or a bare list of such lines.
"""
import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

WHISPER_ROOT = os.environ.get("FILM_WHISPER_ROOT", "/opt/whisper")
DEFAULT_MODEL = "small.en"
_MODELS = {}


# ---------------------------------------------------------------------------------------------------------- audio
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_audio(path):
    """True/False when ffprobe can tell, None when ffprobe is missing or fails."""
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return bool(r.stdout.strip())


def _extract_wav(video, wav):
    """16 kHz mono PCM; returns None on success or an error string."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", "-f", "wav", wav], capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or "").strip()
        if "does not contain any stream" in err or "Output file is empty" in err or "matches no streams" in err:
            return "no audio"
        return "ffmpeg failed: " + err[-300:]
    if not os.path.exists(wav) or os.path.getsize(wav) <= 44:
        return "no audio"
    return None


def _model(name):
    if name not in _MODELS:
        from faster_whisper import WhisperModel
        path = name if os.path.isabs(name) else os.path.join(WHISPER_ROOT, name)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"whisper model not found: {path}")
        threads = int(os.environ.get("FILM_WHISPER_THREADS", "0") or 0) or min(8, os.cpu_count() or 4)
        _MODELS[name] = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=threads)
    return _MODELS[name]


def transcribe(video_path, cache_dir=None):
    """Transcribe the sound track of VIDEO_PATH (any file ffmpeg reads). Cached by content hash."""
    video_path = os.path.abspath(video_path)
    if not os.path.isfile(video_path):
        return {"error": f"not found: {video_path}"}
    model_name = os.environ.get("FILM_WHISPER_MODEL", "") or DEFAULT_MODEL
    sha = _sha256(video_path)
    cache_dir = cache_dir or default_cache_dir(video_path)
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"speech-{sha[:8]}.json")
    if os.path.exists(cache):
        try:
            with open(cache) as f:
                tr = json.load(f)
            if tr.get("sha256") == sha and tr.get("model") == model_name:
                tr["cached"] = True
                return tr
        except (OSError, ValueError):
            pass

    if _has_audio(video_path) is False:
        return {"error": "no audio", "file": video_path}
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="film_speech_") as tmp:
        wav = os.path.join(tmp, "a.wav")
        err = _extract_wav(video_path, wav)
        if err:
            return {"error": err, "file": video_path}
        import film_media                     # the GPU service: no transcription on the sandbox CPUs
        try:
            r = film_media.call("transcribe", [("file", wav)], {"words": 1})
        except film_media.MediaError as e:
            return {"error": str(e), "file": video_path}
        words, segments = [], []
        for s in r.get("segments", []):
            segments.append({"start": s["start"], "end": s["end"], "text": s["text"]})
            for w in s.get("words") or []:
                words.append({"w": w["word"], "start": w["start"], "end": w["end"], "p": w.get("p")})
        audio_s = float(r.get("duration") or 0.0)
        info = type("I", (), {"duration_after_vad": r.get("duration_after_vad", audio_s)})()
    tr = {"text": " ".join(s["text"] for s in segments).strip(), "words": words, "segments": segments,
          "model": model_name, "seconds": round(time.time() - t0, 2), "audio_seconds": round(audio_s, 2),
          "speech_seconds": round(float(getattr(info, "duration_after_vad", audio_s) or 0.0), 2),
          "file": video_path, "sha256": sha}
    tmp_cache = cache + ".tmp"
    with open(tmp_cache, "w") as f:
        json.dump(tr, f, indent=1)
    os.replace(tmp_cache, cache)
    tr["cached"] = False
    return tr


def default_cache_dir(video_path=None):
    if os.environ.get("FILM_SPEECH_CACHE"):
        return os.environ["FILM_SPEECH_CACHE"]
    if os.path.isdir("/work") and os.access("/work", os.W_OK):
        return "/work/speech"
    return os.path.join(os.path.expanduser("~"), ".cache", "film_speech")


# ---------------------------------------------------------------------------------------------------- normalising
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(n):
    """Integer 0..999999 in words (years 1100-1999 the spoken way: 1942 -> nineteen forty two)."""
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        return [_TENS[n // 10]] + ([_ONES[n % 10]] if n % 10 else [])
    if 1100 <= n <= 1999 and n % 100:
        return _num_words(n // 100) + (["oh"] if n % 100 < 10 else []) + _num_words(n % 100)
    if n < 1000:
        return [_ONES[n // 100], "hundred"] + (_num_words(n % 100) if n % 100 else [])
    if n < 1000000:
        return _num_words(n // 1000) + ["thousand"] + (_num_words(n % 1000) if n % 1000 else [])
    return list(str(n))


_CONTRACTIONS = [(r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"),
                 (r"\bshan't\b", "shall not"), (r"\blet's\b", "let us"), (r"\bain't\b", "is not"),
                 (r"n't\b", " not"), (r"'ll\b", " will"), (r"'re\b", " are"), (r"'ve\b", " have"), (r"'m\b", " am"),
                 (r"'d\b", " would"), (r"\b(it|that|there|here|what|where|who|he|she|how)'s\b", r"\1 is")]


def norm_words(text):
    """Lowercase word tokens without punctuation; digits spelled out (3 -> three, 1942 -> nineteen forty two)."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)          # 1,000 -> 1000
    text = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text)     # 3rd -> 3 (close enough for matching)
    for pat, rep in _CONTRACTIONS:                          # won't -> will not, it's -> it is (both sides alike)
        text = re.sub(pat, rep, text)
    text = text.replace("'", "")                            # o'clock -> oclock
    out = []
    for tok in re.split(r"[^a-z0-9]+", text):
        if not tok:
            continue
        for part in re.findall(r"\d+|[a-z]+", tok):
            if part.isdigit():
                out += _num_words(int(part)) if len(part) <= 6 else list(part)
            else:
                out.append(part)
    return out


# ------------------------------------------------------------------------------------------------------- matching
def _best_window(L, W, lo, hi):
    """Best (score, i, j) of W[i:j] for lo <= i, j <= hi, window length 0.6x-1.5x len(L); earliest wins ties."""
    n = len(L)
    mmin = max(1, int(0.6 * n + 0.999) if n > 1 else 1)
    mmax = max(mmin, int(1.5 * n))
    best = (0.0, None, None)
    sm = difflib.SequenceMatcher(autojunk=False)
    sm.set_seq2(L)
    for i in range(lo, hi):
        for m in range(mmin, mmax + 1):
            j = i + m
            if j > hi:
                break
            sm.set_seq1(W[i:j])
            if sm.real_quick_ratio() <= best[0] or sm.quick_ratio() <= best[0]:
                continue
            r = sm.ratio()
            if r > best[0]:
                best = (r, i, j)
    return best


def match_script(tr, lines, threshold=0.75):
    """Match script lines (in order) to windows of the transcript's words."""
    if tr.get("error"):
        return {"error": tr["error"], "lines": [], "found": 0, "total": len(lines), "all_found": False,
                "extra_speech_s": 0.0}
    words = tr.get("words") or []
    toks, owner = [], []          # normalised tokens and the transcript word each came from
    for k, w in enumerate(words):
        for t in norm_words(w.get("w", "")):
            toks.append(t)
            owner.append(k)
    covered = set()
    pos = 0                       # search ordered lines from here
    results = []
    for line in lines:
        text = line.get("text", "") if isinstance(line, dict) else str(line)
        speaker = line.get("speaker", "") if isinstance(line, dict) else ""
        L = norm_words(text)
        res = {"speaker": speaker, "text": text, "heard": "", "score": 0.0, "start": None, "end": None,
               "found": False}
        if L and toks:
            s, i, j = _best_window(L, toks, pos, len(toks)) if pos < len(toks) else (0.0, None, None)
            if s < threshold:
                s2, i2, j2 = _best_window(L, toks, 0, len(toks))
                if s2 > s + 1e-9:
                    s, i, j = s2, i2, j2
                    res["out_of_order"] = True
            if i is not None:
                k0, k1 = owner[i], owner[j - 1]
                res.update(heard=" ".join(words[k]["w"] for k in range(k0, k1 + 1)), score=round(s, 3),
                           start=round(words[k0]["start"], 3), end=round(words[k1]["end"], 3), found=s >= threshold)
                if res["found"]:
                    covered.update(range(k0, k1 + 1))
                    if not res.get("out_of_order"):
                        pos = j
                else:
                    res.pop("out_of_order", None)
        results.append(res)
    extra = sum(max(0.0, w["end"] - w["start"]) for k, w in enumerate(words) if k not in covered)
    extra_words = [w["w"] for k, w in enumerate(words) if k not in covered]
    nfound = sum(r["found"] for r in results)
    return {"lines": results, "found": nfound, "total": len(results), "all_found": nfound == len(results),
            "extra_speech_s": round(extra, 2), "extra_words": " ".join(extra_words), "threshold": threshold}


# --------------------------------------------------------------------------------------------------- audio report
def _decode_float(path, tmp):
    """Decode the first audio stream at its own rate/channels to float32 (frames, channels) via ffmpeg."""
    import soundfile as sf
    wav = os.path.join(tmp, "full.wav")
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", path, "-vn", "-map", "0:a:0",
                        "-c:a", "pcm_f32le", "-f", "wav", wav], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) <= 80:
        err = (r.stderr or "").strip()
        if not err or "matches no streams" in err or "does not contain any stream" in err:
            return None, None, "no audio"
        return None, None, "ffmpeg failed: " + err[-300:]
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    return x, sr, None


def _mel_filterbank(sr, n_fft, n_mels=128, fmin=20.0, fmax=None):
    import numpy as np
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for m in range(n_mels):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.clip(np.minimum((freqs - lo) / max(c - lo, 1e-9), (hi - freqs) / max(hi - c, 1e-9)), 0, None)
    return fb, pts


def audio_report(path, out_dir=None, silence_db=-50.0, min_gap_s=1.0):
    """Loudness (integrated LUFS, true peak dBTP, sample peak, clipped samples), RMS per second, silent gaps
    longer than MIN_GAP_S (50 ms windows below SILENCE_DB dBFS) and a 1600x600 PNG: waveform above a log-mel
    spectrogram on one time axis in seconds (silent gaps shaded, clipping marked red)."""
    import numpy as np
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        return {"error": f"not found: {path}"}
    out_dir = out_dir or os.path.join(default_cache_dir(), "audio")
    os.makedirs(out_dir, exist_ok=True)
    if _has_audio(path) is False:
        return {"error": "no audio", "file": path}
    with tempfile.TemporaryDirectory(prefix="film_audio_") as tmp:
        x, sr, err = _decode_float(path, tmp)
    if err:
        return {"error": err, "file": path}
    n, ch = x.shape
    dur = n / sr
    mono = x.mean(axis=1)
    db = lambda v: round(float(20 * np.log10(max(float(v), 1e-6))), 2)          # floor -120 dB

    integrated = None
    try:
        import pyloudnorm as pyln
        if dur >= 0.45:
            v = pyln.Meter(sr).integrated_loudness(x if ch > 1 else x[:, 0])
            integrated = round(float(v), 2) if np.isfinite(v) else None
    except Exception as e:                                # noqa: BLE001 - report, don't crash
        integrated = None
        loud_err = str(e)[:200]
    else:
        loud_err = None
    # true peak: 4x oversampled (ITU-R BS.1770 style) per channel
    try:
        from scipy.signal import resample_poly
        tp = max(float(np.max(np.abs(resample_poly(x[:, c], 4, 1)))) for c in range(ch)) if n else 0.0
    except Exception:                                     # noqa: BLE001
        tp = float(np.max(np.abs(x))) if n else 0.0
    sample_peak = float(np.max(np.abs(x))) if n else 0.0
    clip_mask = np.any(np.abs(x) >= 0.999, axis=1)
    clipped = int(clip_mask.sum())

    # RMS per second (mono mix, dBFS)
    rms_s = []
    for s in range(int(np.ceil(dur))):
        seg = mono[s * sr:(s + 1) * sr]
        rms_s.append(db(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) else -120.0)
    # silent gaps from 50 ms windows
    hop = max(1, int(0.05 * sr))
    nw = n // hop
    win_db = 20 * np.log10(np.sqrt(np.mean(mono[:nw * hop].reshape(nw, hop).astype(np.float64) ** 2, axis=1)) + 1e-10) \
        if nw else np.zeros(0)
    gaps, start = [], None
    for i, v in enumerate(list(win_db) + [0.0]):
        if v < silence_db and start is None:
            start = i
        elif v >= silence_db and start is not None:
            if (i - start) * hop / sr >= min_gap_s:
                gaps.append({"start": round(start * hop / sr, 2), "end": round(min(i * hop / sr, dur), 2),
                             "dur": round((i - start) * hop / sr, 2)})
            start = None

    # picture
    base = os.path.splitext(os.path.basename(path))[0]
    png = os.path.join(out_dir, f"{base}.audio.png")
    _audio_png(mono, sr, dur, gaps, clip_mask, png,
               title=f"{base}   {integrated if integrated is not None else 'n/a'} LUFS   true peak {db(tp)} dBTP   "
                     f"clipped {clipped}")
    rep = {"file": path, "sample_rate": sr, "channels": ch, "duration_s": round(dur, 3),
           "integrated_lufs": integrated, "true_peak_dbtp": db(tp), "sample_peak_dbfs": db(sample_peak),
           "clipped_samples": clipped, "rms_dbfs_per_s": rms_s, "silence_db": silence_db,
           "silent_gaps": gaps, "png": png}
    if loud_err:
        rep["loudness_error"] = loud_err
    with open(os.path.join(out_dir, f"{base}.audio.json"), "w") as f:
        json.dump(rep, f, indent=1)
    return rep


def _audio_png(mono, sr, dur, gaps, clip_mask, png, title=""):
    import numpy as np
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl-film"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_fft = 2048 if sr >= 32000 else 1024
    hop = max(1, int(sr * 0.01))                     # 10 ms columns
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    nfr = 1 + (len(mono) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
    win = np.hanning(n_fft).astype(np.float32)
    mel = np.empty((128, nfr), np.float32)
    fb, pts = _mel_filterbank(sr, n_fft, 128, 20.0, min(sr / 2, 16000.0))
    for a in range(0, nfr, 2048):                    # chunked to bound memory
        spec = np.abs(np.fft.rfft(mono[idx[a:a + 2048]] * win, axis=1)) ** 2
        mel[:, a:a + 2048] = fb @ spec.T
    mel_db = 10 * np.log10(mel + 1e-10)
    mel_db = np.maximum(mel_db, mel_db.max() - 80.0)

    fig = plt.figure(figsize=(16, 6), dpi=100)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.2], hspace=0.06)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax1)
    t = np.arange(len(mono)) / sr
    step = max(1, len(mono) // 8000)                  # min/max envelope for speed
    m = len(mono) // step * step
    env = mono[:m].reshape(-1, step)
    te = t[:m:step]
    ax1.fill_between(te, env.min(axis=1), env.max(axis=1), color="#2b6cb0", lw=0)
    for g in gaps:
        ax1.axvspan(g["start"], g["end"], color="#999999", alpha=0.3)
        ax2.axvspan(g["start"], g["end"], color="white", alpha=0.15)
    if clip_mask.any():
        ct = np.nonzero(clip_mask)[0] / sr
        ax1.vlines(np.unique(np.round(ct, 2)), -1, 1, color="red", lw=0.6)
    ax1.set_ylim(-1.05, 1.05); ax1.set_ylabel("amplitude"); ax1.grid(alpha=0.3)
    ax1.set_title(title, fontsize=11, loc="left")
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax2.imshow(mel_db, origin="lower", aspect="auto", cmap="magma", extent=[0, nfr * hop / sr, 0, 128])
    yt = [100, 250, 500, 1000, 2000, 4000, 8000, 16000]
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    m0, m1 = hz2mel(pts[0]), hz2mel(pts[-1])
    yt = [f for f in yt if pts[0] <= f <= pts[-1]]
    ax2.set_yticks([(hz2mel(f) - m0) / (m1 - m0) * 128 for f in yt])
    ax2.set_yticklabels([f"{f // 1000}k" if f >= 1000 else str(f) for f in yt])
    ax2.set_ylabel("Hz (mel)"); ax2.set_xlabel("time (s)")
    ax2.set_xlim(0, max(dur, 1e-3))
    ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=min(40, max(5, int(dur) + 1)), integer=True))
    fig.subplots_adjust(left=0.055, right=0.99, top=0.94, bottom=0.08)
    fig.savefig(png, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ CLI
def _load_script(path):
    with open(path) as f:
        data = json.load(f)
    lines = data.get("lines", []) if isinstance(data, dict) else data
    return [l if isinstance(l, dict) else {"speaker": "", "text": str(l)} for l in lines]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Transcribe a video's speech and match it to scripted lines.")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--audio-report", metavar="FILE", help="loudness, peaks, RMS per second, silent gaps and a PNG")
    ap.add_argument("--out", help="output dir for --audio-report (default <cache>/audio)")
    ap.add_argument("--script", help='script.json: {"lines": [{"speaker","text"}, ...]} or a bare list')
    ap.add_argument("--cache", help="cache dir (default $FILM_SPEECH_CACHE, /work/speech or ~/.cache/film_speech)")
    ap.add_argument("--threshold", type=float, default=0.75)
    a = ap.parse_args(argv)
    if a.audio_report:
        rep = audio_report(a.audio_report, a.out or (os.path.join(a.cache, "audio") if a.cache else None))
        json.dump(rep, sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 2 if rep.get("error") else 0
    if not a.video:
        ap.error("give VIDEO or --audio-report FILE")
    tr = transcribe(a.video, a.cache)
    out = {"transcript": tr}
    if a.script:
        out["match"] = match_script(tr, _load_script(a.script), a.threshold)
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    if tr.get("error"):
        return 2
    if a.script and not out["match"]["all_found"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
