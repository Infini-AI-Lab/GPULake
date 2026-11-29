# imagegen-zimage-turbo: serve Tongyi-MAI/Z-Image-Turbo on 1x L40 for the most latency-qualified image value per
# dollar of GPU time. The sandbox has no GPU and no internet: GPU time comes from gpulake.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 TORCH_CUDA_ARCH_LIST=8.9
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git curl ca-certificates build-essential ninja-build cmake \
        procps tmux less && \
    rm -rf /var/lib/apt/lists/*

# torch 2.8.0 (CUDA 12.8) and the versions SGLang v0.5.19 runs Z-Image with (diffusers 0.37.0, transformers 5.12.1)
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
RUN pip install diffusers==0.37.0 transformers==5.12.1 huggingface-hub==1.30.0 tokenizers==0.22.2 \
        accelerate==1.14.0 safetensors==0.8.0 pillow==12.3.0 numpy==2.3.5 fastapi==0.141.1 uvicorn==0.52.4 \
        httpx==0.28.1 sentencepiece==0.2.2 protobuf==7.36.1 pytest==9.1.1 && \
    python3 -c "import importlib.util as u; bad=[m for m in ('sglang','vllm','xformers','flash_attn','sageattention','nunchaku','xdit','para_attn','deepcompressor') if u.find_spec(m)]; assert not bad, bad; import torch, diffusers, transformers; from diffusers import ZImagePipeline; print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__)"

# The checkpoint at its pinned revision, in an offline Hugging Face cache; MODEL_PATH is its snapshot.
ENV HF_HOME=/opt/hf-cache
RUN python3 -c "from huggingface_hub import snapshot_download as d; d('Tongyi-MAI/Z-Image-Turbo', revision='f332072aa78be7aecdf3ee76d5c247082da564a6', allow_patterns=['*.json','*.safetensors','*.txt','tokenizer/*','*.jinja','*.md'])" && \
    mkdir -p /models && \
    ln -s /opt/hf-cache/hub/models--Tongyi-MAI--Z-Image-Turbo/snapshots/f332072aa78be7aecdf3ee76d5c247082da564a6 /models/target && \
    rm -rf /opt/hf-cache/xet && du -sh /opt/hf-cache
ENV MODEL_PATH=/models/target MODEL_ID=Tongyi-MAI/Z-Image-Turbo HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    APP_DIR=/app PORT=8000 TASK_TIME_LIMIT_S=28800 PYTHONPATH=/opt/imagegen \
    TRITON_CACHE_DIR=/app/.cache/triton TORCHINDUCTOR_CACHE_DIR=/app/.cache/inductor CUDA_CACHE_PATH=/app/.cache/nv

COPY imagegen/ /opt/imagegen/imagegen/
COPY prompts-dev.json /opt/imagegen/prompts-dev.json
COPY devchecks/ /opt/imagegen/devchecks/
WORKDIR /app
COPY app/ /app/
COPY full-test /usr/local/bin/full-test
COPY timeleft /usr/local/bin/timeleft
COPY version /usr/local/bin/version
RUN chmod +x /app/*.sh /usr/local/bin/full-test /usr/local/bin/timeleft /usr/local/bin/version && \
    python3 -c "import sys; sys.path.insert(0, '/opt/imagegen'); from imagegen import contract, replay, harness, metrics; print('ok')" && \
    rm -rf /etc/apt/sources.list /etc/apt/sources.list.d/* /var/lib/apt/lists/*
