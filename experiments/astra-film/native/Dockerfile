# Plain sandbox for gpt-astra making a video on its own (no studio, no video model): Codex CLI, Python, ffmpeg, Blender
# 4.5 LTS (headless; Cycles on CPU), Mesa software OpenGL. The agent may pip-install more into its user site.
FROM node:22-bookworm-slim
ARG UID=2701360
ARG GID=100
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-venv python3-numpy python3-pil \
      ffmpeg fonts-dejavu-core ca-certificates git curl jq procps xz-utils libosmesa6 libegl1 libgl1 libgl1-mesa-dri \
      libgles2 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libx11-6 libxext6 libxrandr2 \
      libxinerama1 libxcursor1 libwayland-client0 libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://download.blender.org/release/Blender4.5/blender-4.5.3-linux-x64.tar.xz | tar -xJ -C /opt \
    && ln -s /opt/blender-4.5.3-linux-x64/blender /usr/local/bin/blender && blender --version | head -1
RUN npm install -g @openai/codex@0.177.3 && npm cache clean --force
RUN pip install --no-cache-dir --break-system-packages opencv-python-headless==4.10.0.84
RUN useradd --no-log-init -m -u ${UID} -g ${GID} -s /bin/bash agent && mkdir -p /work && chown ${UID}:${GID} /work
# gpulake's SSH backend keeps job scripts in /gpulake inside the job container, created as the image's user
RUN mkdir -p /gpulake && chown ${UID}:${GID} /gpulake && chmod 700 /gpulake
ENV PIP_BREAK_SYSTEM_PACKAGES=1 FILM_HARNESS=/harness PATH=/harness/bin:$PATH
# No heavy compute on the shared CPUs (2026-12-16): Blender exits where no NVIDIA GPU is visible and renders Cycles on
# the GPU where one is (CUDA on boards without RT cores, OPTIX kept on L40/RTX); CUDA kernels JIT-built from PTX (H200)
# go to /cuda-cache. The harness tools (and their shims for heavy programs) stay first in login shells too.
COPY image/zz_gpu_only.py /opt/blender-4.5.3-linux-x64/4.5/scripts/startup/zz_gpu_only.py
RUN printf 'case ":$PATH:" in *:/harness/bin:*) ;; *) export PATH=/harness/bin:$PATH ;; esac\n' > /etc/profile.d/00-harness.sh
USER agent
WORKDIR /work
