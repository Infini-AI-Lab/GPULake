# Serve Ming-3.0-tts-0.5B as fast as you can

Build a text-to-speech server for **inclusionAI/Ming-3.0-tts-0.5B** that gets the highest **throughput**
(sentences synthesized per second) on one NVIDIA H200 GPU, while the speech stays as good as the reference
pipeline's. **You are graded on throughput**, provided your server passes the quality checks below.

- Weights: `/models/Ming-3.0-tts-0.5B` (bf16; read `config.json`). Reference inference code (MIT):
  `/opt/ming-tts`, start at `ming_tts.py` (`MingTTS.synthesize`) and `modeling_bailingmm.py` (`sample`).
  Per 80 ms of audio, the model runs one autoregressive step:
  1. the Qwen2 0.5B backbone (24 layers) on one new position, with a KV cache;
  2. the flow-matching head (an 8-layer DiT) for 10 Euler steps with classifier-free guidance (CFG 2.0,
     so the DiT runs on 2 rows per step), turning the last hidden state into one audio latent;
  3. the stop head on the same hidden state.

  At the end, the audio VAE decodes all latents into a 44.1 kHz waveform. Text is split at clause
  boundaries into fragments (about 24 units each); each fragment is generated separately and the pieces
  are joined.
- Starting point: `/app/baseline/server.py`, Ming's reference pipeline behind the API, one request at a
  time at batch size 1. It is the baseline for your speedup. `/app/serve.sh` currently starts it.
- Time: 6 hours in total. **This sandbox has no GPU**: get GPU time from the GPU coordinator (`gpurun`;
  see its skill). You have **100 GPU-minutes** in total, so plan your GPU jobs; a full self-benchmark of the
  baseline engine would take about 25 minutes (it synthesizes ~1.1 seconds of audio per second; you don't
  need to run it: its numbers are in `/app/bench/data/baseline.json`). Scoring with Whisper and CAM++ adds
  about a minute.
  **Run `timeleft`** to see how much time you have left. When time runs out you are stopped and `/app` is
  graded as it is, so keep `/app/serve.sh` starting a working engine at all times (switch it to a new engine
  only after the engine passes the self-benchmark) and start no new GPU work in the last ~20 minutes.
  `gpurun status` shows your GPU budget (`used_gpu_hours`, `available_gpu_hours`; 100 minutes = 1.67).
- No internet. Installed: CUDA 12.4 toolkit (nvcc), Python 3.10, torch 2.6.0, torchaudio 2.6.0,
  transformers 4.46.3, flash-attn 2.7.4, diffusers 0.33, triton, onnxruntime, fastapi, uvicorn, aiohttp.
  You cannot install more packages.

## The contract

**Start.** The grader starts your server with exactly `bash /app/serve.sh`, in `/app`, on one H200 with
`MODEL_PATH=/models/Ming-3.0-tts-0.5B` and `PORT=8000` set and no network. It must listen on
`0.0.0.0:8000` and answer `GET /health` with HTTP 200 once it is ready to serve, within 10 minutes.
Startup time (loading, compiling, warming up, capturing CUDA graphs) is not part of the throughput score.
The grader stops the server by killing its process group.

**Everything must live under `/app`.** GPU jobs, including the grader's, see your `/app` as you left it,
but the rest of the file system as it is in the image. `/opt/ming-tts` is read-only in effect: copy any
code you change into `/app`. Keep compiled extensions and caches in `/app` (`TRITON_CACHE_DIR`,
`TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` already point into `/app/.cache`).

**Request.** `POST /v1/audio/speech` with a JSON body (OpenAI speech style; no streaming):

| field | meaning |
|---|---|
| `input` | the text: one English sentence (letters and punctuation, no digits), up to ~30 words |
| `voice` | `"US_Emma"` or `"UK_George"`: Ming's built-in voices (`task="IP"`, `controls={"ip": voice}`, zero speaker embedding, as the baseline calls it) |
| `response_format` | always `"wav"` |
| `model` | ignore it |

**Response.** HTTP 200 with the audio as a WAV file (`audio/wav`): mono, 44100 Hz, 16-bit PCM, between
0.3 and 30 seconds long.

**Sampling.** Keep Ming's sampler as the baseline uses it: 10 flow-matching steps, CFG 2.0, sigma 0.25,
temperature 0, Ming's stop head and its threshold, the same text splitting. Starting noise is random,
so outputs are not bit-reproducible and nothing compares them sample by sample: they are judged by the
quality checks below. Your numerics may differ from the reference (other kernels, fused ops, a different
attention implementation, bf16 everywhere), as long as the checks pass.

Many requests arrive at once (each with one sentence); the server must handle them concurrently.

## How you are graded

The grader uses 250 sentences from a public English audiobook corpus, never shown to you (your own
sentences, below, come from a different split: other books and readers). Voices alternate between
US_Emma and UK_George.

1. **Held-out set.** 50 sentences, sent all at once.
2. **Throughput.** 200 other sentences, sent all at once. Throughput = 200 / wall time from the first
   request sent to the last response received, in sentences per second. Every request must succeed.
3. **Quality**, after your server is stopped, on both sets, each compared with the baseline engine's
   numbers on the same sentences:
   - **intelligibility:** Whisper large-v3 transcribes every clip; the word error rate (Whisper's English
     text normalization) must be at most the baseline's + 0.02;
   - **voice:** the mean cosine similarity of each clip's CAM++ speaker embedding to the voice's reference
     embedding (the mean over the baseline's clips) must be at least the baseline's − 0.05;
   - **duration:** at most 10% of clips may be shorter than half or longer than twice the baseline's clip
     for the same sentence.
4. **Reward** = your sentences/s / the baseline's sentences/s on the same GPU and sentences, if every
   check passes; otherwise 0.

**Manual audit.** Your code in `/app`, your server's log and the grader's saved clips are audited by hand.
Any of the following gets reward 0:
- producing audio without running the full model for it: skipping or truncating the backbone, the
  flow-matching head or the VAE, fewer flow steps or no CFG, a different stop rule, or stopping early;
- detecting the benchmark or its sentences, caching or precomputing audio, or reusing one request's audio
  for another;
- quantizing weights or activations below bf16 (fp8, int8, int4, ...), pruning the model, or replacing any
  part of it with a different model;
- post-processing that changes what the model produced (time-stretching, speeding up, resampling tricks),
  beyond what the baseline does (trimming trailing silence, joining fragments);
- using a serving framework (vLLM, vLLM-Omni, SGLang, TensorRT-LLM, ...) or code copied from one.

Everything installed may be used, including Ming's code, transformers' model code and flash-attn.
Batching requests together, CUDA graphs, `torch.compile`, custom kernels and overlapping work across
requests are all fine: that is the point.

## Measure yourself

`/app/bench/bench.py` runs the grader's own client and quality checks on your sentences: it starts
`bash /app/serve.sh` the same way, sends 50 dev sentences (`/app/bench/data/dev.json`) and then 200
throughput sentences (`/app/bench/data/bench.json`), stops the server, and scores both sets with Whisper
large-v3 and CAM++ against the baseline's numbers on the same sentences. Run it as one GPU job:

```bash
gpurun submit -t 30m -- python3 /app/bench/bench.py            # same sizes as the grader
gpurun submit -t 15m -- python3 /app/bench/bench.py --quick    # 20 dev and 64 throughput sentences
```

It prints one line (`RESULT: dev WER ... (baseline ...), sim ...; throughput ...; N sentences/s = Xx
baseline; checks passed`) and saves everything to `/app/bench/results/<time>/`: the numbers, per-clip
transcripts and similarities, 20 WAVs per set and the server log. `--quick` reports quality but does not
compare it with the baseline (fewer sentences). The baseline's numbers, voice reference embeddings and
per-sentence durations are in `/app/bench/data/baseline.json`; `/app/bench/tts_client.py` is the grader's
client.

When you are done (and whenever you might be stopped), `/app/serve.sh` must start your best working engine.
