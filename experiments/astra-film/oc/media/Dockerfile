# astra-media: GPU service for the film harness's heavy audio models (see server.py). Research use; sources:
#   faster-whisper small.en (Systran, MIT), htdemucs (Meta, MIT), SpeechBrain ECAPA (Apache-2.0),
#   WavLM-Large+ECAPA SV (microsoft/UniSpeech, CC BY-SA 3.0; HF mirror bezzam/wavlm_large_finetune_seed_tts_eval),
#   MeanVC2 (ASLP-lab, Apache-2.0), Seed-VC (Plachtaa, GPL-3.0).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 HF_HOME=/models/hf PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg sox && rm -rf /var/lib/apt/lists/*
RUN python -c "import torch, torchaudio, torchvision as v; print(f'torch=={torch.__version__.split(\"+\")[0]}\\ntorchaudio=={torchaudio.__version__.split(\"+\")[0]}\\ntorchvision=={v.__version__.split(\"+\")[0]}')" > /etc/pip-pins.txt \
 && cat /etc/pip-pins.txt && pip install -c /etc/pip-pins.txt "numpy<2" fastapi "uvicorn[standard]" python-multipart soundfile librosa faster-whisper demucs \
      "speechbrain==1.0.3" "transformers==4.46.3" "huggingface_hub<1" einops torchdiffeq safetensors kaldiio munch \
      omegaconf hydra-core "x-transformers==2.2.11" jiwer pydub matplotlib scipy tqdm pyyaml \
 && pip install --no-deps s3prl descript-audio-codec==1.0.0 descript-audiotools flatten-dict ffmpy rich markdown-it-py \
      mdurl pygments tensorboard absl-py grpcio protobuf markdown werkzeug tensorboard-data-server randomname argbind \
      docstring-parser julius \
 && python -c "import torch, torchaudio, torchvision; print(torch.__version__, torchaudio.__version__, torchvision.__version__); assert torch.__version__.startswith('2.5.1')"
COPY --from=astra-oc:latest /opt/whisper/small.en /models/whisper/small.en
COPY --from=astra-oc:latest /opt/demucs /models/demucs
COPY models/MeanVC2 /models/MeanVC2
COPY models/seed-vc /models/seed-vc
# MeanVC2: inference only (its package __init__ imports the trainer, which needs wandb/accelerate)
RUN sed -i 's/^from src.model.trainer import Trainer/# &  (training only)/' /models/MeanVC2/src/model/__init__.py \
 && python -c "from huggingface_hub import snapshot_download as s; s('speechbrain/spkrec-ecapa-voxceleb', local_dir='/models/ecapa')" \
 && cd /models/seed-vc && python -c "import torch; from seed_vc_wrapper import SeedVCWrapper; SeedVCWrapper(device=torch.device('cpu')); print('seed-vc weights cached')" \
 && chmod -R a+rX /models
COPY server.py /srv/server.py
WORKDIR /srv
EXPOSE 8890
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8890", "--workers", "1"]
