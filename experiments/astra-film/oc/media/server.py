"""astra-media: the film harness's heavy audio models on one GPU (no CPU fallback).

  GET  /health
  POST /transcribe   file=AUDIO [words=1]               -> {"language", "duration", "segments": [{start, end, text, words}]}
  POST /separate     file=AUDIO                         -> zip: vocals.wav, no_vocals.wav (htdemucs, 44.1 kHz)
  POST /speaker      file=AUDIO (repeat) [model=wavlm|ecapa|both]
                                                        -> {"models": {m: {"cos": NxN}}, "seconds": [...]}
  POST /vc           source=AUDIO target=AUDIO [model=meanvc2|seedvc] [steps]
                                                        -> wav (16 kHz meanvc2 / 22.05 kHz seedvc), same length as source

Audio arrives as bytes (any format ffmpeg reads), so callers need no shared paths. One job at a time on the GPU.
"""
import io, json, os, subprocess, sys, tempfile, threading, time, zipfile

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

if not torch.cuda.is_available():
    sys.exit("astra-media needs a GPU (heavy compute never runs on CPU)")
DEV = "cuda"
M = "/models"
torch.set_num_threads(2)                                   # the host's CPUs are shared: tensors work on the GPU
LOCK = threading.Lock()
_cache = {}
app = FastAPI()
T0 = time.time()
STATS = {"jobs": 0, "gpu_s": 0.0}


def model(name, make):
    if name not in _cache:
        t = time.time()
        _cache[name] = make()
        print(f"loaded {name} in {time.time() - t:.1f} s", flush=True)
    return _cache[name]


def decode(data, sr, mono=True):
    """any audio bytes -> float32 numpy at sr (ffmpeg)"""
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:      # a file, not a pipe: MP4 needs seeking
        f.write(data); f.flush()
        p = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", f.name, "-vn", "-ac", "1" if mono else "2",
                            "-ar", str(sr), "-f", "f32le", "pipe:1"], capture_output=True)
    if p.returncode or not p.stdout:
        raise HTTPException(400, f"cannot decode audio: {p.stderr.decode()[:300]}")
    a = np.frombuffer(p.stdout, dtype=np.float32)
    return a if mono else a.reshape(-1, 2).T.copy()


def wav_bytes(a, sr):
    b = io.BytesIO()
    sf.write(b, a, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def run(fn):
    with LOCK:
        t = time.time()
        try:
            return fn()
        finally:
            STATS["jobs"] += 1
            STATS["gpu_s"] += time.time() - t


# ------------------------------------------------------------------ models
def whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(f"{M}/whisper/small.en", device="cuda", compute_type="float16")


def demucs_model():
    from pathlib import Path
    from demucs.pretrained import get_model
    m = get_model("htdemucs", repo=Path(f"{M}/demucs"))
    return m.to(DEV).eval()


def ecapa():
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=f"{M}/ecapa", savedir=f"{M}/ecapa", run_opts={"device": DEV})


def wavlm_sv():
    """WavLM-Large + ECAPA speaker verification (UniSpeech; the seed-tts-eval SIM model); also MeanVC2's speaker encoder"""
    sys.path.insert(0, f"{M}/MeanVC2")
    from preprocess.models.ecapa_tdnn import ECAPA_TDNN_SMALL
    m = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large")
    sd = torch.load(f"{M}/MeanVC2/preprocess/ckpts/wavlm_large_finetune.pth", map_location="cpu")
    m.load_state_dict(sd["model"], strict=False)
    return m.to(DEV).eval()


def meanvc2():
    root = f"{M}/MeanVC2"
    for p in (root, f"{root}/src/infer", f"{root}/src/model"):
        sys.path.insert(0, p)
    _own_modules(f"{root}/src/model")
    import infer_e2e as ie
    from dit_kvcache import DiT
    from src.model.utils import load_checkpoint
    pre = ie.MODEL_PRESETS["120ms"]
    cfg = json.load(open(pre["vc_config"]))
    vc = load_checkpoint(DiT(**cfg["model"]).to(DEV), pre["vc_ckpt"], device=DEV, use_ema=True).float().eval()
    vocos = torch.jit.load(f"{root}/ckpts/vocos/vocos.pt").to(DEV)
    asr = ie.load_asr_model(pre["asr_ckpt"], "cpu")       # streaming ASR encoder: exported with CPU-only constants
    return {"ie": ie, "pre": pre, "vc": vc, "vocos": vocos, "asr": asr}


def _own_modules(root):
    """MeanVC2 and Seed-VC both have a top-level 'modules': give the loader that comes next its own"""
    for k in [k for k in sys.modules if k == "modules" or k.startswith("modules.")]:
        del sys.modules[k]
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)


def seedvc():
    _own_modules(f"{M}/seed-vc")
    cwd = os.getcwd()
    os.chdir(f"{M}/seed-vc")                               # its loaders use ./checkpoints
    try:
        from seed_vc_wrapper import SeedVCWrapper
        return SeedVCWrapper(device=torch.device(DEV))
    finally:
        os.chdir(cwd)


def _bn_gpu(wav_path, asr, pre):
    """MeanVC2's extract_bn (streaming Fast-U2++ bottleneck features) with every tensor on the GPU"""
    import torchaudio.compliance.kaldi as kaldi
    wav, sr = sf.read(wav_path, dtype="int16")
    w = torch.from_numpy(wav.astype(np.float32) / 32767.0 * 32768.0)[None].to(DEV)
    fb = kaldi.fbank(w, frame_length=25, frame_shift=10, snip_edges=True, num_mel_bins=80, energy_floor=0.0,
                     dither=0.0, sample_frequency=16000).squeeze(0)
    win, stride, rc = pre["bn_window"], pre["bn_stride"], pre["req_cache"]
    off = pre["offset_init"]
    att = torch.zeros(6, 4, rc, 128, device=DEV); cnn = torch.zeros(6, 1, 256, 8, device=DEV)
    rc_t = torch.tensor(rc, dtype=torch.int64, device=DEV)
    bns, i = [], 0
    with torch.no_grad():
        while i + win <= fb.shape[0]:
            out, att, cnn = asr(fb[i:i + win][None], torch.tensor(off, dtype=torch.int64, device=DEV), rc_t, att, cnn)
            bns.append(out.squeeze(0)); off += pre["offset_step"]; i += stride
    return torch.cat(bns, 0).cpu().numpy()


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    return {"ok": True, "gpu": torch.cuda.get_device_name(0), "loaded": sorted(_cache), "uptime_s": round(time.time() - T0),
            "mem_gb": round(torch.cuda.memory_allocated() / 2**30, 2), **STATS}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), words: int = Form(1)):
    a = decode(await file.read(), 16000)

    def go():
        segs, info = model("whisper", whisper).transcribe(a, language="en", beam_size=5, word_timestamps=bool(words),
                                                          vad_filter=True, condition_on_previous_text=False)
        out = []
        for s in segs:
            out.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
                        "words": [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                                   "p": round(w.probability, 3)} for w in (s.words or [])]})
        return {"language": info.language, "duration": round(len(a) / 16000, 3),
                "duration_after_vad": round(float(getattr(info, "duration_after_vad", 0) or 0), 3), "segments": out}
    return JSONResponse(run(go))


@app.post("/separate")
async def separate(file: UploadFile = File(...)):
    a = decode(await file.read(), 44100, mono=False)

    def go():
        from demucs.apply import apply_model
        m = model("demucs", demucs_model)
        x = torch.from_numpy(a)[None].to(DEV)
        ref = x.mean(1).mean(); std = x.mean(1).std() + 1e-8
        with torch.no_grad():
            y = apply_model(m, (x - ref) / std, device=DEV, shifts=1, split=True, overlap=0.25)[0] * std + ref
        vi = m.sources.index("vocals")
        voc = y[vi].cpu().numpy()
        rest = (y.sum(0) - y[vi]).cpu().numpy()
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("vocals.wav", wav_bytes(voc.T, 44100))
            zf.writestr("no_vocals.wav", wav_bytes(rest.T, 44100))
        return z.getvalue()
    return Response(run(go), media_type="application/zip")


@app.post("/speaker")
async def speaker(file: list[UploadFile] = File(...), model_: str = Form("both", alias="model")):
    clips = [decode(await f.read(), 16000) for f in file]
    names = ["wavlm", "ecapa"] if model_ == "both" else [model_]

    def go():
        res = {}
        for n in names:
            if n == "ecapa":
                m = model("ecapa", ecapa)
                emb = [m.encode_batch(torch.from_numpy(c)[None].to(DEV)).reshape(-1) for c in clips]
            elif n == "wavlm":
                m = model("wavlm", wavlm_sv)
                with torch.no_grad():
                    emb = [m(torch.from_numpy(c)[None].to(DEV)).reshape(-1) for c in clips]
            else:
                raise HTTPException(400, f"unknown model {n}")
            E = F.normalize(torch.stack(emb).float(), dim=1)
            res[n] = {"cos": [[round(float(v), 4) for v in row] for row in (E @ E.T).cpu()]}
        return {"models": res, "seconds": [round(len(c) / 16000, 2) for c in clips]}
    with torch.no_grad():
        return JSONResponse(run(go))


@app.post("/vc")
async def vc(source: UploadFile = File(...), target: UploadFile = File(...), model_: str = Form("meanvc2", alias="model"),
             steps: int = Form(0)):
    sb, tb = await source.read(), await target.read()

    def go():
        with tempfile.TemporaryDirectory() as d:
            sp, tp = f"{d}/src.wav", f"{d}/tgt.wav"
            sf.write(sp, decode(sb, 16000), 16000)
            sf.write(tp, decode(tb, 16000), 16000)
            if model_ == "meanvc2":
                k = model("meanvc2", meanvc2)
                ie, pre = k["ie"], k["pre"]
                t = time.time()
                bn = ie.extract_bn(sp, k["asr"], window=pre["bn_window"], stride=pre["bn_stride"],
                                   offset_init=pre["offset_init"], offset_step=pre["offset_step"], req_cache=pre["req_cache"])
                STATS["cpu_s"] = STATS.get("cpu_s", 0.0) + time.time() - t
                emb = ie.extract_spk_emb(tp, model("wavlm", wavlm_sv), DEV)
                _, wav = ie.vc_inference(k["vc"], k["vocos"], bn, emb, pre["chunk_size"], pre["block_size"], steps or 3, DEV)
                return wav_bytes(wav.cpu().squeeze().numpy(), 16000)
            if model_ == "seedvc":
                w = model("seedvc", seedvc)
                cwd = os.getcwd(); os.chdir(f"{M}/seed-vc")
                try:
                    out = None                     # convert_voice is a generator; its last item holds the whole wave
                    for _, full in w.convert_voice(sp, tp, diffusion_steps=steps or 25, f0_condition=False,
                                                   auto_f0_adjust=False, stream_output=True):
                        if full is not None:
                            out = full[1] if isinstance(full, tuple) else full     # (sample_rate, wave)
                finally:
                    os.chdir(cwd)
                return wav_bytes(np.asarray(out, dtype=np.float32).reshape(-1), 22050)
            raise HTTPException(400, f"unknown model {model_}")
    with torch.no_grad():
        return Response(run(go), media_type="audio/wav")
