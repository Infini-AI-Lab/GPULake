# astra-native sandbox + OpenCode CLI (the director runs in OpenCode; the model comes from OpenRouter or OpenCode Go)
FROM astra-native:latest
USER root
RUN npm install -g opencode-ai@1.19.6 && npm cache clean --force
# Speech check (harness/bin/film_speech.py): faster-whisper on CPU (int8) into the system python3 that runs `film`
# (Debian python 3.11, PIP_BREAK_SYSTEM_PACKAGES=1); keep the apt numpy 1.x that opencv uses. Model: CTranslate2
# Systran/faster-whisper-small.en (public HF repo) in /opt/whisper/small.en, readable by everyone.
RUN pip install --no-cache-dir --break-system-packages faster-whisper "numpy<2" \
    && python3 -c "from huggingface_hub import snapshot_download as s; s('Systran/faster-whisper-small.en', local_dir='/opt/whisper/small.en', allow_patterns=['*.json','*.bin','*.txt'])" \
    && rm -rf /opt/whisper/small.en/.cache /root/.cache \
    && chmod -R a+rX /opt/whisper && ls -la /opt/whisper/small.en \
    && python3 -c "import faster_whisper, ctranslate2, cv2, numpy; print('faster-whisper', faster_whisper.__version__, 'ct2', ctranslate2.__version__, 'cv2', cv2.__version__, 'numpy', numpy.__version__)"
ENV FILM_WHISPER_MODEL=small.en
# Audio tools for the filmmaker (edit/compose sound with code): sox, FluidSynth + FluidR3_GM General MIDI soundfont
# (MIT; /usr/share/sounds/sf2/FluidR3_GM.sf2), MIDI/audio python libs, matplotlib for audio_report PNGs.
RUN apt-get update && apt-get install -y --no-install-recommends sox libsox-fmt-all fluidsynth fluid-soundfont-gm \
    && rm -rf /var/lib/apt/lists/* && ls -la /usr/share/sounds/sf2/
RUN pip install --no-cache-dir --break-system-packages "numpy<2" pretty_midi mido pydub pyloudnorm soundfile scipy \
      librosa matplotlib \
    && python3 -c "import pretty_midi, mido, pydub, pyloudnorm, soundfile, scipy, librosa, matplotlib, cv2, numpy; print('audio libs ok; librosa', librosa.__version__, 'scipy', scipy.__version__, 'numpy', numpy.__version__)"
# Stem separation: demucs (htdemucs, MIT) on CPU-only torch. The htdemucs weights (Meta's public URL) and its bag yaml
# go into a local model repo at /opt/demucs so it runs offline:  demucs -n htdemucs --repo /opt/demucs --two-stems vocals
RUN pip install --no-cache-dir --break-system-packages --index-url https://download.pytorch.org/whl/cpu \
      torch==2.5.1+cpu torchaudio==2.5.1+cpu \
    && pip install --no-cache-dir --break-system-packages "numpy<2" demucs \
    && mkdir -p /opt/demucs \
    && curl -fsSL -o /opt/demucs/955717e8-8726e21a.th https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th \
    && cp "$(python3 -c 'import demucs, os; print(os.path.dirname(demucs.__file__))')/remote/htdemucs.yaml" /opt/demucs/ \
    && chmod -R a+rX /opt/demucs && ls -la /opt/demucs \
    && python3 -c "from pathlib import Path; from demucs.pretrained import get_model; m = get_model('htdemucs', repo=Path('/opt/demucs')); print('htdemucs sources', m.sources)" \
    && python3 -c "import torch, torchaudio, demucs, cv2, numpy; print('torch', torch.__version__, 'torchaudio', torchaudio.__version__, 'numpy', numpy.__version__)" \
    && rm -rf /root/.cache
ENV DEMUCS_REPO=/opt/demucs FLUID_SOUNDFONT=/usr/share/sounds/sf2/FluidR3_GM.sf2
# Blender only on a GPU (harness rule: no heavy compute on the shared CPUs): a bundled startup module makes Blender
# exit where no NVIDIA GPU is visible and render Cycles on CUDA where one is; CUDA kernels JIT-built from PTX (H200)
# are kept in /cuda-cache (mounted from the host by film-oc.sh, inherited by gpurun jobs).
COPY blender/zz_gpu_only.py /opt/blender-4.5.3-linux-x64/4.5/scripts/startup/zz_gpu_only.py
# the harness tools (and its shims for heavy CPU programs) come first in every shell, login shells included;
# demucs runs on the GPU service (film stems), not here
RUN printf 'case ":$PATH:" in *:/harness/bin:*) ;; *) export PATH=/harness/bin:$PATH ;; esac\n' > /etc/profile.d/00-harness.sh \
 && rm -f /usr/local/bin/demucs
USER agent
