# serverbench-qwen38-27b-int4: ServerBench's qwen3_8_27b_int4_standard task on 1x H200, run through gpucoord.
# The packages, the AgentX pin, the checkpoint and the corpus are ServerBench's (serverbench/environments/
# evolve-agent{,-int4}, serverbench/artifacts/agentx/aiperf-pin.json); this sandbox has no GPU and no internet.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 TORCH_CUDA_ARCH_LIST=9.0
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git curl ca-certificates build-essential ninja-build cmake \
        procps tmux less && \
    rm -rf /var/lib/apt/lists/*

# ServerBench's agent image: torch 2.8.0 (cu128) and its serving set, plus compressed-tensors for the INT4
# checkpoint (0.15.0.1: the newest that accepts torch 2.8; --no-deps, as evolve-agent-int4 installs it).
RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
RUN pip install transformers==5.16.1 tokenizers==0.23.1 protobuf==7.36.1 sentencepiece==0.2.2 \
        huggingface-hub==1.29.0 safetensors==0.8.0 accelerate==1.14.0 fastapi==0.141.1 uvicorn==0.52.4 \
        httpx==0.28.1 pytest==9.1.1 pyyaml==6.0.3 uv && \
    pip install --no-deps compressed-tensors==0.15.0.1 loguru==0.7.3 && \
    python3 -c "import importlib.util as u; bad=[m for m in ('vllm','sglang','tensorrt_llm','lmdeploy') if u.find_spec(m)]; assert not bad, bad; import torch, transformers, compressed_tensors; print('torch', torch.__version__, 'transformers', transformers.__version__, 'compressed-tensors', compressed_tensors.__version__)"

# AgentX (the pinned aiperf), in its own venv, `aiperf` on PATH: ServerBench's /opt/agentx.
RUN uv venv /opt/agentx/venv --python /usr/bin/python3.12 && \
    uv pip install --python /opt/agentx/venv/bin/python \
        "aiperf @ git+https://github.com/SemiAnalysisAI/agentx-harness.git@56a0cf70f4c0359454ee4bd15a17770b541a3e3e" && \
    mkdir -p /opt/agentx/bin && \
    printf '#!/bin/sh\n# the pinned AgentX in ../venv\nexec "$(dirname "$0")/../venv/bin/python" -m aiperf "$@"\n' > /opt/agentx/bin/aiperf && \
    chmod +x /opt/agentx/bin/aiperf && /opt/agentx/bin/aiperf --help > /dev/null && \
    git clone -q https://github.com/SemiAnalysisAI/agentx-harness.git /opt/agentx-src && \
    git -C /opt/agentx-src checkout -q 56a0cf70f4c0359454ee4bd15a17770b541a3e3e && rm -rf /opt/agentx-src/.git

# The checkpoint and the corpus at their pinned revisions, in an offline Hugging Face cache (AgentX resolves the
# tokenizer and the corpus by repository id). MODEL_PATH is the checkpoint's snapshot.
ENV HF_HOME=/opt/hf-cache
RUN python3 -c "from huggingface_hub import snapshot_download as d; \
d('RedHatAI/Qwen3.8-27B-INT4', revision='91bd022d5b49442a868bc35008f6c21e1860edfa'); \
d('semianalysisai/cc-traces-weka-062126', repo_type='dataset', revision='23f152f6f0f9399a85901b89a6458def0ef16729')" && \
    mkdir -p /models && \
    ln -s /opt/hf-cache/hub/models--RedHatAI--Qwen3.8-27B-INT4/snapshots/91bd022d5b49442a868bc35008f6c21e1860edfa /models/target && \
    python3 -c "from transformers import AutoConfig, AutoTokenizer; AutoConfig.from_pretrained('/models/target'); AutoTokenizer.from_pretrained('/models/target')"
# The prepared copy `datasets` reads offline (ServerBench mounts the host's beside hub/), made by AgentX's own
# `datasets`; then the offline load AgentX does at run time is checked.
RUN /opt/agentx/venv/bin/python -c "from datasets import load_dataset; load_dataset('semianalysisai/cc-traces-weka-062126', revision='23f152f6f0f9399a85901b89a6458def0ef16729')" && \
    rm -rf /opt/hf-cache/xet && \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /opt/agentx/venv/bin/python -c "from datasets import load_dataset; print(load_dataset('semianalysisai/cc-traces-weka-062126'))"
ENV MODEL_PATH=/models/target MODEL_ID=RedHatAI/Qwen3.8-27B-INT4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 AGENTX_ROOT=/opt/agentx AGENTX_SOURCE=/opt/agentx-src \
    PATH=/opt/agentx/bin:$PATH APP_DIR=/app PORT=8000 \
    AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
    TRITON_CACHE_DIR=/app/.cache/triton TORCHINDUCTOR_CACHE_DIR=/app/.cache/inductor \
    CUDA_CACHE_PATH=/app/.cache/nv SERVERBENCH_TASK_CONTEXT=/app/task_context

# The workspace: ServerBench's starter (demo/), its packaged evaluator (tests/final_verdict, tests/replay-verify)
# and the task's two data files (task_context/, reference.yaml without its private correctness block).
WORKDIR /app
COPY app/ /app/
COPY sb/final_verdict/ /app/tests/final_verdict/
COPY sb/replay-verify /app/tests/replay-verify
COPY sb/task_context/ /app/task_context/
COPY sbrun.py /usr/local/bin/full-test
COPY timeleft /usr/local/bin/timeleft
COPY version /usr/local/bin/version
COPY aiperf /opt/agentx/bin/aiperf
ENV TASK_TIME_LIMIT_S=28800
RUN chmod +x /app/*.sh /app/tests/replay-verify /usr/local/bin/full-test /usr/local/bin/timeleft \
        /usr/local/bin/version /opt/agentx/bin/aiperf && \
    aiperf --help > /dev/null && cd /app/tests && python3 -c "import final_verdict.scenario" && \
    rm -rf /etc/apt/sources.list /etc/apt/sources.list.d/* /var/lib/apt/lists/*
