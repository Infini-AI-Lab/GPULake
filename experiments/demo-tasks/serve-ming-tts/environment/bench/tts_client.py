"""Client and quality checks used by BOTH the grader (/tests) and the agent's self-benchmark (/app/bench).

The two copies are identical: what bench.py measures is what the grader measures.

  start_server / wait_healthy / stop_server   the start contract: `bash /app/serve.sh`, GET /health
  synthesize_all                             POST /v1/audio/speech for every item at once
  quality                                    after the engine is stopped: intelligibility (Whisper
                                             large-v3 -> WER), voice (CAM++ speaker similarity to the
                                             voice's reference embedding), duration (vs the baseline's)
"""
import asyncio, io, json, os, signal, subprocess, sys, time, urllib.request

PORT = int(os.environ.get("PORT", "8000"))
BASE = f"http://127.0.0.1:{PORT}"
SAMPLE_RATE = 44100
MAX_SECONDS = 30.0
MING_CODE = os.environ.get("MING_CODE", "/opt/ming-tts")
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/Ming-3.0-tts-0.5B")
WHISPER_PATH = os.environ.get("WHISPER_PATH", "/opt/grader/whisper-large-v3")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- server lifecycle
def start_server(log_path, serve_sh="/app/serve.sh", cwd="/app"):
    """Start `bash /app/serve.sh` in its own process group (the contract), logging to log_path."""
    out = open(log_path, "ab", buffering=0)
    env = dict(os.environ, PORT=str(PORT), MODEL_PATH=MODEL_PATH)
    return subprocess.Popen(["bash", serve_sh], cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def wait_healthy(proc, timeout_s):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before /health was ready")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(f"/health not ready after {timeout_s}s")


def stop_server(proc, grace_s=30):
    """Stop the server's whole process group (TERM, then KILL)."""
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + grace_s
    while time.time() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------------- requests
def decode_wav(data):
    """WAV bytes -> (float32 mono samples, sample rate), or raise ValueError."""
    import soundfile as sf
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as e:
        raise ValueError(f"not a readable WAV: {e}")
    if x.shape[1] != 1:
        raise ValueError(f"{x.shape[1]} channels, expected mono")
    return x[:, 0], sr


async def _one(session, item, timeout_s):
    import aiohttp
    t0 = time.perf_counter()
    payload = {"model": "Ming-3.0-tts-0.5B", "input": item["text"], "voice": item["voice"], "response_format": "wav"}
    try:
        async with session.post(BASE + "/v1/audio/speech", json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout_s)) as r:
            data = await r.read()
            lat = time.perf_counter() - t0
            if r.status != 200:
                return {"ok": False, "error": f"HTTP {r.status}: {data[:300]!r}", "latency_s": lat}
        x, sr = decode_wav(data)
        if sr != SAMPLE_RATE:
            return {"ok": False, "error": f"sample rate {sr}, expected {SAMPLE_RATE}", "latency_s": lat}
        dur = len(x) / sr
        if not 0.3 <= dur <= MAX_SECONDS:
            return {"ok": False, "error": f"duration {dur:.2f} s outside [0.3, {MAX_SECONDS}]", "latency_s": lat}
        return {"ok": True, "audio": x, "duration_s": dur, "latency_s": lat}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:300], "latency_s": time.perf_counter() - t0}


async def _all(items, timeout_s):
    import aiohttp
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        return await asyncio.gather(*[_one(s, it, timeout_s) for it in items])


def synthesize_all(items, timeout_s=1800):
    """POST every item at once. Returns (results in order, wall seconds from first send to last reply)."""
    t0 = time.perf_counter()
    res = asyncio.run(_all(items, timeout_s))
    return res, time.perf_counter() - t0


def warmup(n=4):
    synthesize_all([{"text": "This is a warm up request.", "voice": v} for v in ("US_Emma", "UK_George")] * (n // 2), 600)


def throughput_summary(items, results, wall_s):
    ok = [r for r in results if r["ok"]]
    audio = sum(r["duration_s"] for r in ok)
    lat = sorted(r["latency_s"] for r in ok)
    return {"n": len(items), "ok": len(ok), "errors": [f"{it['id']}: {r['error']}" for it, r in zip(items, results)
                                                      if not r["ok"]][:20],
            "wall_s": round(wall_s, 2), "sentences_per_s": round(len(ok) / wall_s, 4) if wall_s else 0.0,
            "audio_s": round(audio, 1), "audio_s_per_s": round(audio / wall_s, 2) if wall_s else 0.0,
            "latency_p50_s": round(lat[len(lat) // 2], 2) if lat else None,
            "latency_max_s": round(lat[-1], 2) if lat else None}


# ---------------------------------------------------------------- quality (run with the engine stopped)
class Judge:
    """Whisper large-v3 (ASR) and CAM++ (speaker embeddings), loaded once."""

    def __init__(self, device="cuda"):
        import torch
        from transformers import pipeline
        self.asr = pipeline("automatic-speech-recognition", model=WHISPER_PATH, torch_dtype=torch.float16,
                            device=device)
        self.normalize = self.asr.tokenizer.normalize          # Whisper's English text normalizer
        sys.path.insert(0, MING_CODE)
        from spkemb_extractor import SpkembExtractor
        self.spk = SpkembExtractor(os.path.join(MODEL_PATH, "campplus.onnx"))

    @staticmethod
    def to16k(x, sr):
        import torch, torchaudio
        return torchaudio.functional.resample(torch.from_numpy(x).float(), sr, 16000).numpy()

    def transcribe(self, audios16):
        out = self.asr([{"raw": a, "sampling_rate": 16000} for a in audios16], batch_size=16,
                       generate_kwargs={"language": "english", "task": "transcribe"})
        return [o["text"].strip() for o in out]

    def embed(self, a16):
        import torch
        e = self.spk(torch.from_numpy(a16)[None])[0]
        return (e / e.norm()).tolist()


def wer_counts(ref, hyp):
    import jiwer
    if not ref.split():
        return 0, 0
    o = jiwer.process_words(ref, hyp if hyp.split() else "<empty>")
    return o.substitutions + o.deletions + o.insertions, len(ref.split())


def quality(judge, items, results, voice_ref=None, base_durations=None):
    """Score every successful result. voice_ref: {voice: unit embedding}; base_durations: {id: seconds}.
    Returns (summary, per-item rows, {id: embedding})."""
    rows, embs, errs, words = [], {}, 0, 0
    ok = [(it, r) for it, r in zip(items, results) if r["ok"]]
    audios16 = [judge.to16k(r["audio"], SAMPLE_RATE) for _, r in ok]
    hyps = judge.transcribe(audios16) if ok else []
    for (it, r), a16, hyp in zip(ok, audios16, hyps):
        e, n = wer_counts(judge.normalize(it["text"]), judge.normalize(hyp))
        errs, words = errs + e, words + n
        emb = judge.embed(a16)
        embs[it["id"]] = emb
        row = {"id": it["id"], "voice": it["voice"], "text": it["text"], "asr": hyp, "wer": round(e / max(n, 1), 4),
               "duration_s": round(r["duration_s"], 3)}
        if voice_ref:
            row["sim"] = round(sum(p * q for p, q in zip(emb, voice_ref[it["voice"]])), 4)
        if base_durations and it["id"] in base_durations:
            row["duration_ratio"] = round(r["duration_s"] / base_durations[it["id"]], 3)
        rows.append(row)
    s = {"scored": len(rows), "failed_requests": len(items) - len(rows),
         "wer": round(errs / words, 4) if words else None}
    if voice_ref and rows:
        s["sim"] = round(sum(x["sim"] for x in rows) / len(rows), 4)
    if base_durations and rows:
        rr = [x["duration_ratio"] for x in rows if "duration_ratio" in x]
        s["duration_ratio_mean"] = round(sum(rr) / len(rr), 3) if rr else None
        s["duration_out_of_range"] = sum(1 for x in rr if not 0.5 <= x <= 2.0)
    return s, rows, embs


def voice_reference(items, embs):
    """Mean unit embedding per voice."""
    import numpy as np
    out = {}
    for v in sorted({it["voice"] for it in items}):
        m = np.mean([embs[it["id"]] for it in items if it["id"] in embs and it["voice"] == v], axis=0)
        out[v] = (m / np.linalg.norm(m)).tolist()
    return out


def save_wavs(items, results, directory, limit=None):
    import soundfile as sf
    os.makedirs(directory, exist_ok=True)
    for it, r in list(zip(items, results))[:limit]:
        if r["ok"]:
            sf.write(os.path.join(directory, f"{it['id']}.wav"), r["audio"], SAMPLE_RATE, subtype="PCM_16")


def jdump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
