"""Calibration (not shipped): the arithmetic of one request, per clip, for the task's roofline
(contract.ROOFLINE_TFLOP). Runs on CPU in the calibration or task image (meta tensors; nothing is computed):

    python3 calib_roofline.py [PROMPTS_JSON]

  * Transformer: torch's FlopCounterMode over one forward on meta tensors (every matmul, and attention as QK^T and
    AV), with the 512 text tokens the pipeline always passes (it zero-pads the prompt embedding to 512, and the
    padding takes part in the cross-attention), times 2 forwards per step (classifier-free guidance) times 50 steps.
  * Text encoder: the prompt's own tokens only, 2 * params per token plus attention (the encoder masks the padding,
    whose outputs the pipeline discards; the negative prompt is the same for every request, so its embedding can
    be computed once).
  * VAE decode: FlopCounterMode on meta tensors at each clip.
"""
import json
import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

M = os.environ.get("MODEL_PATH", "/models/target")
from diffusers import AutoencoderKLWan, WanTransformer3DModel  # noqa: E402
from transformers import AutoConfig, AutoTokenizer, UMT5EncoderModel  # noqa: E402

CLIPS = [(832, 480, 17), (480, 832, 17), (832, 480, 33), (480, 832, 33)]
STEPS, CFG, MAX_SEQ = 50, 2, 512

tok = AutoTokenizer.from_pretrained(os.path.join(M, "tokenizer"))
pf = sys.argv[1] if len(sys.argv) > 1 else "/opt/videogen/prompts-dev.json"
prompts = json.load(open(pf))["prompts"]
lens = [min(len(tok(p, add_special_tokens=True).input_ids), MAX_SEQ) for p in prompts]
cap = sum(lens) / len(lens)
print(f"prompt tokens: mean {cap:.1f}, min {min(lens)}, max {max(lens)} ({len(prompts)} prompts)")

te_cfg = AutoConfig.from_pretrained(os.path.join(M, "text_encoder"))
with torch.device("meta"):
    te = UMT5EncoderModel(te_cfg)
te_params = sum(p.numel() for n, p in te.named_parameters() if "embed" not in n and "shared" not in n)
inner = te_cfg.num_heads * te_cfg.d_kv
te_f = 2 * te_params * cap + 4 * inner * te_cfg.num_layers * cap ** 2
print(f"text encoder: {te_params / 1e9:.2f} B params (without embeddings) -> {te_f / 1e12:.3f} TFLOP per prompt")

cfg = WanTransformer3DModel.load_config(os.path.join(M, "transformer"))
with torch.device("meta"):
    dit = WanTransformer3DModel.from_config(cfg).to(torch.bfloat16)
vae_cfg = AutoencoderKLWan.load_config(os.path.join(M, "vae"))
with torch.device("meta"):
    vae = AutoencoderKLWan.from_config(vae_cfg)

out = {}
for w, h, f in CLIPS:
    lf = (f - 1) // 4 + 1
    z = torch.empty(1, 16, lf, h // 8, w // 8, device="meta", dtype=torch.bfloat16)
    t = torch.empty(1, device="meta", dtype=torch.float32)
    e = torch.empty(1, MAX_SEQ, cfg["text_dim"], device="meta", dtype=torch.bfloat16)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        dit(hidden_states=z, timestep=t, encoder_hidden_states=e, return_dict=False)
    fwd = fc.get_total_flops()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        vae.decode(z.float(), return_dict=False)
    vae_f = fc.get_total_flops()
    tokens = lf * (h // 16) * (w // 16)
    total = STEPS * CFG * fwd + te_f + vae_f
    out[f"{w}x{h}x{f}"] = round(total / 1e12, 1)
    print(f"{w}x{h}x{f}: {tokens} video tokens; transformer {STEPS}x{CFG} x {fwd / 1e12:.2f} TFLOP, VAE "
          f"{vae_f / 1e12:.2f}, text {te_f / 1e12:.3f} -> {total / 1e12:.1f} TFLOP, {total / 181e12:.2f} s at 181 "
          f"TFLOPS", flush=True)
print("ROOFLINE_TFLOP =", json.dumps(out))
