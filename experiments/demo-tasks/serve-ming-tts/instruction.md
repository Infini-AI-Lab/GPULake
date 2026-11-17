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
- Time: 5 hours in total. **This sandbox has no GPU**: get GPU time from the GPU coordinator (`gpurun`;
  see its skill). You have **30 GPU-minutes** in total, so plan your GPU jobs; a full self-benchmark of the
  baseline engine would take about 25 minutes (it synthesizes ~1.1 seconds of audio per second; you don't
  need to run it: its numbers are in `/app/bench/data/baseline.json`). Scoring with Whisper and CAM++ adds
  about a minute.
  **Run `timeleft`** to see how much time you have left. When time runs out you are stopped and the last
  version you published is graded (see *Versions* and *There is no finish line* below).
  `gpurun status` shows your GPU budget (`used_gpu_hours`, `available_gpu_hours`; 30 minutes = 0.5).
- No internet. Installed: CUDA 12.4 toolkit (nvcc), Python 3.10, torch 2.6.0, torchaudio 2.6.0,
  transformers 4.46.3, flash-attn 2.7.4, diffusers 0.33, triton, onnxruntime, fastapi, uvicorn, aiohttp.
  You cannot install more packages.

## The contract

**Start.** The grader puts the files of your last published version into `/app` (see *Versions*), then starts your server with exactly `bash /app/serve.sh`, in `/app`, on one H200 with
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

`/app/bench/bench.py` measures your working tree with the grader's own client and quality checks on your sentences: it starts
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

## Versions: what gets graded

`version "why"` freezes `/app` as an immutable version (v1, v2, ...) and returns at once; the grader measures
**the last version you published**, when time runs out, not your working tree. So experiment freely in
`/app`, and publish an engine only after it passed the full self-benchmark (`bench.py` without `--quick`):
publishing measures nothing. Publish your first engine that beats the baseline as soon as it is measured,
then again after every measured improvement, saying what changed and what it measured
(`version "CUDA-graph decode: 24.1x, dev 33/50"`). `version list` shows them, `version show vN` what changed,
`version restore vN` puts a version's files back in `/app` (to undo a bad turn). A version is a full copy of
`/app` without `/app/.cache` and `/app/bench/results`; keep large files out of `/app`. If you never publish,
`/app` is graded as it is.

## There is no finish line

Your reward is your speedup over the baseline, and it is uncapped: every further measured improvement counts,
until the time is up. Agents before you on this task stopped after 51 to 105 minutes of the 5 hours, with most of their
GPU budget unused, saying that the remaining ideas "would add roughly 5-10% each". Those are the gains that
are left to win, and they compound: five 8% improvements are +47%. So keep the loop going:

1. Keep notes in `/app/NOTES.md`: what you tried, what it measured, what you would try next.
2. Find the current bottleneck by measuring it (a profile or a timing breakdown in a GPU job), not by guessing.
3. Implement the most promising change, measure it with `bench.py`, and publish it only if it is correct and
   faster; otherwise `version restore` and try the next idea.
4. Go back to 2.

Plan your GPU budget over the whole 5 hours (`gpurun status`); `--quick` runs are cheap screens, the full run
decides. If the budget runs out, do not publish what you could not measure. Start no new GPU work in the last
~20 minutes, and make sure the last version you published is your best measured one.

Nothing wakes you between turns: there is no timer, notification or callback. Wait for GPU jobs inside your
turn (`gpurun job last --wait 600`). If your session ends while time is left, the harness resumes it with the
time that is left; ending early only wastes that time.
