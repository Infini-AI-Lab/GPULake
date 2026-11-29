# hy4-flash-fp8-moe: write the fastest kernel for the MoE block of tencent/Hy4-flash-FP8 on 1x L40, at the
# checkpoint's own precision (block-FP8 W8A8). The sandbox has no GPU and no internet: GPU time comes from gpulake.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 TORCH_CUDA_ARCH_LIST=8.9
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git curl ca-certificates build-essential ninja-build cmake \
        procps tmux less && \
    rm -rf /var/lib/apt/lists/*

# torch 2.8.0 (CUDA 12.8) with its Triton; nothing else that ships MoE or FP8 GEMM kernels.
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 && \
    pip install safetensors==0.8.0 numpy==2.3.4 pytest==9.1.1 && \
    python3 -c "import importlib.util as u; bad=[m for m in ('vllm','sglang','flashinfer','deep_gemm','sgl_kernel','tensorrt_llm') if u.find_spec(m)]; assert not bad, bad; import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"

# The MoE blocks of decoder layers 9 and 30 of the checkpoint (pinned revision), read straight out of its shards.
COPY fetch_layers.py /opt/hy4moe/fetch_layers.py
RUN python3 /opt/hy4moe/fetch_layers.py /opt/hy4moe/weights 9 30 && \
    python3 -c "from safetensors import safe_open; f=safe_open('/opt/hy4moe/weights/layer09.safetensors','pt'); print(sorted(f.keys()))"

COPY hy4moe/ /opt/hy4moe/hy4moe/
WORKDIR /app
COPY app/ /app/
COPY full-test /usr/local/bin/full-test
COPY bench /usr/local/bin/bench
COPY timeleft /usr/local/bin/timeleft
COPY version /usr/local/bin/version
ENV PYTHONPATH=/opt/hy4moe APP_DIR=/app TASK_TIME_LIMIT_S=28800 HY4_WEIGHTS=/opt/hy4moe/weights \
    TRITON_CACHE_DIR=/app/.cache/triton TORCHINDUCTOR_CACHE_DIR=/app/.cache/inductor CUDA_CACHE_PATH=/app/.cache/nv
RUN chmod +x /usr/local/bin/full-test /usr/local/bin/bench /usr/local/bin/timeleft /usr/local/bin/version && \
    python3 -c "import sys; sys.path.insert(0, '/opt/hy4moe'); from hy4moe import harness, spec, workload; print(workload.token_counts(1))" && \
    rm -rf /etc/apt/sources.list /etc/apt/sources.list.d/* /var/lib/apt/lists/*
