# serve-ming-tts: build a fast OpenAI-style speech server for inclusionAI/Ming-3.0-tts-0.5B (H200, sm_90).
# Everything the task needs is baked in; at run time the container has no internet.
# Ming's reference runtime pins torch 2.6 + transformers 4.46.3, hence CUDA 12.4 / Python 3.10 here.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 TORCH_CUDA_ARCH_LIST=9.0
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git curl ca-certificates build-essential ninja-build cmake \
        libsndfile1 procps tmux less && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchaudio==2.6.0
# Ming's runtime (requirements.txt of the pinned commit), flash-attn (optional for Ming; prebuilt wheel),
# serving (fastapi/uvicorn/aiohttp) and grading (jiwer for WER; Whisper runs on transformers).
RUN pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl && \
    pip install "transformers==4.46.3" "accelerate==1.3.0" "soundfile==0.12.1" "x_transformers==2.9.2" \
        "diffusers==0.33.0" onnxruntime inflect einops packaging tqdm loguru numpy huggingface_hub \
        fastapi "uvicorn[standard]" aiohttp httpx "jiwer==3.1.0" && \
    python3 -c "import importlib.util as u; bad=[m for m in ('vllm','vllm_omni','sglang','tensorrt_llm','lmdeploy') if u.find_spec(m)]; assert not bad, bad" && \
    python3 -c "import torch, torchaudio, flash_attn, transformers, diffusers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'flash_attn', flash_attn.__version__)"

# Ming's inference code (MIT), pinned.
RUN git clone https://github.com/inclusionAI/Ming-3.0-tts /opt/ming-tts && \
    git -C /opt/ming-tts checkout -q a39b80660bdc5a4394d5e1d41af6dbfd9c443a54 && rm -rf /opt/ming-tts/.git /opt/ming-tts/figures

# Weights (pinned): the TTS model, and Whisper large-v3 for the grader's intelligibility check.
RUN python3 -c "from huggingface_hub import snapshot_download as d; \
d('inclusionAI/Ming-3.0-tts-0.5B', revision='7247f4c94a5b2e987404ed28a5cfec41b1a4ca61', local_dir='/models/Ming-3.0-tts-0.5B'); \
d('openai/whisper-large-v3', revision='06f233fe06e710322aca913c1bc4249a0d71fce1', local_dir='/opt/grader/whisper-large-v3', \
  allow_patterns=['*.json', '*.txt', 'model.safetensors'], ignore_patterns=['*fp32*'])" && \
    cd /opt/ming-tts && python3 -c "import ming_tts, tts_tasks; print('ming imports OK')"

ENV MODEL_PATH=/models/Ming-3.0-tts-0.5B MING_CODE=/opt/ming-tts WHISPER_PATH=/opt/grader/whisper-large-v3 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PORT=8000 \
    TRITON_CACHE_DIR=/app/.cache/triton TORCHINDUCTOR_CACHE_DIR=/app/.cache/inductor CUDA_CACHE_PATH=/app/.cache/nv

WORKDIR /app
COPY serve.sh /app/serve.sh
COPY baseline/ /app/baseline/
COPY bench/ /app/bench/
# `timeleft`: time left of the task (the agent phase is 5 h; the clock starts with the sandbox)
COPY timeleft /usr/local/bin/timeleft
# `version "why"`: publish /app as the version the grader measures (see the instructions)
COPY version /usr/local/bin/version
ENV TASK_TIME_LIMIT_S=18000
RUN chmod +x /app/serve.sh /app/baseline/serve.sh /usr/local/bin/timeleft /usr/local/bin/version && \
    rm -rf /etc/apt/sources.list /etc/apt/sources.list.d/* /var/lib/apt/lists/*
