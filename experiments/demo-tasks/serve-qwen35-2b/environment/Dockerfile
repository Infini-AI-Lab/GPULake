# serve-qwen35-2b: build a fast OpenAI-style server for Qwen/Qwen3.5-2B (H200, sm_90).
# Everything the task needs is baked in; at run time the container has no internet.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 TORCH_CUDA_ARCH_LIST=9.0
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git curl ca-certificates build-essential ninja-build cmake \
        procps tmux less && \
    rm -rf /var/lib/apt/lists/*

# torch 2.8 (CUDA 12.8): the newest torch with prebuilt flash-attn and causal-conv1d wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
RUN pip install \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl \
    https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
# Model code + kernels: transformers (Qwen3.5 reference implementation), flash-linear-attention (Gated
# DeltaNet Triton kernels; 0.6 needs a newer Triton than torch 2.8 ships), flashinfer (attention/sampling kernels, JIT with nvcc), triton (ships with torch).
# Serving: fastapi/uvicorn/aiohttp. Grading: math-verify. No serving engines (vLLM, SGLang, TensorRT-LLM,
# LMDeploy, ...).
RUN pip install "transformers==5.22.2" "accelerate" "safetensors" "huggingface_hub" \
        "flash-linear-attention==0.5.2" "flashinfer-python==0.7.3" \
        "fastapi" "uvicorn[standard]" "aiohttp" "httpx" "numpy" "math-verify==0.9.0" && \
    python3 -c "import importlib.util as u; bad=[m for m in ('vllm','sglang','tensorrt_llm','lmdeploy','text_generation_server','mlc_llm','exllamav2','llama_cpp') if u.find_spec(m)]; assert not bad, bad" && \
    python3 -c "import importlib; from transformers.integrations.hub_kernels import _KERNELS_INTERNAL_PATH_MAPPINGS as M; [getattr(importlib.import_module('fla' + ('.' + M[n] if M.get(n) else '')), n) for n in ('chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule')]; from causal_conv1d import causal_conv1d_fn, causal_conv1d_update; print('transformers finds the fla and causal-conv1d kernels')" && \
    python3 -c "import torch, flash_attn, causal_conv1d, fla, flashinfer, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'fla', fla.__version__, 'flashinfer', flashinfer.__version__, 'flash_attn', flash_attn.__version__)"

# The model (pinned revision), loaded offline.
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-2B', revision='15852e8c16360a2fea060d615a32b45270f8a8fc', local_dir='/models/Qwen3.5-2B')" && \
    python3 -c "from transformers import AutoConfig, AutoTokenizer; AutoConfig.from_pretrained('/models/Qwen3.5-2B'); t = AutoTokenizer.from_pretrained('/models/Qwen3.5-2B'); print(repr(t.apply_chat_template([{'role':'user','content':'hi'}], tokenize=False, add_generation_prompt=True, enable_thinking=False)))"
ENV MODEL_PATH=/models/Qwen3.5-2B HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PORT=8000 \
    TRITON_CACHE_DIR=/app/.cache/triton TORCHINDUCTOR_CACHE_DIR=/app/.cache/inductor \
    CUDA_CACHE_PATH=/app/.cache/nv FLASHINFER_WORKSPACE_BASE=/app/.cache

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
