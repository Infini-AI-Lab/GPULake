# videogen-wan21-t2v: serve Wan-AI/Wan2.1-T2V-1.3B (text-to-video, 480p) on 1x L40 for the most latency-qualified
# video value per dollar of GPU time. The sandbox has no GPU and no internet: GPU time comes from gpulake.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 TORCH_CUDA_ARCH_LIST=8.9
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git curl ca-certificates build-essential ninja-build cmake \
        procps tmux less && \
    rm -rf /var/lib/apt/lists/*

# torch 2.8.0 (CUDA 12.8) and the versions SGLang v0.5.19 runs Wan with (diffusers 0.37.0, transformers 5.12.1)
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
RUN pip install diffusers==0.37.0 transformers==5.12.1 huggingface-hub==1.30.0 tokenizers==0.22.2 \
        accelerate==1.14.0 safetensors==0.8.0 pillow==12.3.0 numpy==2.3.5 fastapi==0.141.1 uvicorn==0.52.4 \
        httpx==0.28.1 sentencepiece==0.2.2 protobuf==7.36.1 ftfy==6.3.1 pytest==9.1.1 && \
    python3 -c "import importlib.util as u; bad=[m for m in ('sglang','vllm','xformers','flash_attn','sageattention','nunchaku','xdit','para_attn','deepcompressor') if u.find_spec(m)]; assert not bad, bad; import torch, diffusers, transformers, ftfy; from diffusers import WanPipeline; print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__)"

# The checkpoint at its pinned revision, transformer and text encoder in bf16 (see prepare_model.py).
COPY prepare_model.py /opt/videogen/prepare_model.py
RUN HF_HOME=/tmp/hf python3 /opt/videogen/prepare_model.py /models/target && rm -rf /tmp/hf && \
    chmod -R a+rX /models/target && du -sh /models/target
ENV MODEL_PATH=/models/target MODEL_ID=Wan-AI/Wan2.1-T2V-1.3B-Diffusers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    APP_DIR=/app PORT=8000 TASK_TIME_LIMIT_S=28800 PYTHONPATH=/opt/videogen \
    TRITON_CACHE_DIR=/app/.cache/triton TORCHINDUCTOR_CACHE_DIR=/app/.cache/inductor CUDA_CACHE_PATH=/app/.cache/nv

COPY videogen/ /opt/videogen/videogen/
COPY prompts-dev.json /opt/videogen/prompts-dev.json
COPY devchecks/ /opt/videogen/devchecks/
WORKDIR /app
COPY app/ /app/
COPY full-test /usr/local/bin/full-test
COPY timeleft /usr/local/bin/timeleft
COPY version /usr/local/bin/version
RUN chmod +x /app/*.sh /usr/local/bin/full-test /usr/local/bin/timeleft /usr/local/bin/version && \
    python3 -c "import sys; sys.path.insert(0, '/opt/videogen'); from videogen import contract, replay, harness; print('ok')" && \
    rm -rf /etc/apt/sources.list /etc/apt/sources.list.d/* /var/lib/apt/lists/*
