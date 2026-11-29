"""Calibration (not shipped): the arithmetic of one request, per size, for the task's roofline (contract.ROOFLINE_TFLOP).
Runs on CPU in the task image (meta tensors; nothing is computed):

    python3 calib_roofline.py

  * DiT: every nn.Linear's 2*in*out FLOPs times the tokens its layer processes (noise refiner: image tokens,
    context refiner: caption tokens, main layers: both), plus attention (QK^T and AV: 4*L^2*dim per layer), times
    8 forwards.
  * Caption tokens: the mean, over the public prompt pool, of the pipeline's own tokenization (chat template,
    max 512) padded to a multiple of 32, as the DiT pads it.
  * Text encoder: 2 * params of the 35 layers the pipeline uses (hidden_states[-2]) per caption token.
  * VAE decode: counted by torch's FlopCounterMode on meta tensors at each size.
"""
import json
import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, "/opt/imagegen")
from imagegen import contract  # noqa: E402

M = os.environ.get("MODEL_PATH", "/models/target")
from diffusers import AutoencoderKL, ZImageTransformer2DModel  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(os.path.join(M, "tokenizer"))
prompts = json.load(open("/opt/imagegen/prompts-dev.json"))["prompts"]
lens = []
for p in prompts:
    text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)
    n = min(len(tok(text).input_ids), contract.MAX_SEQ)
    lens.append(n + (-n) % 32)
cap = sum(lens) / len(lens)
print(f"caption tokens (padded to 32): mean {cap:.1f}, min {min(lens)}, max {max(lens)}")

cfg = ZImageTransformer2DModel.load_config(os.path.join(M, "transformer"))
with torch.device("meta"):
    dit = ZImageTransformer2DModel.from_config(cfg)
groups = {}
for name, mod in dit.named_modules():
    if isinstance(mod, torch.nn.Linear):
        top = name.split(".")[0]
        groups[top] = groups.get(top, 0) + mod.in_features * mod.out_features
print("DiT linear params by part:", {k: f"{v / 1e6:.1f}M" for k, v in groups.items()})
dim, n_layers, n_ref = cfg["dim"], cfg["n_layers"], cfg["n_refiner_layers"]

te_cfg = AutoConfig.from_pretrained(os.path.join(M, "text_encoder"))
h, inter, L_te = te_cfg.hidden_size, te_cfg.intermediate_size, te_cfg.num_hidden_layers - 1
kv = te_cfg.num_key_value_heads * te_cfg.head_dim
q = te_cfg.num_attention_heads * te_cfg.head_dim
te_params = L_te * (h * q + 2 * h * kv + q * h + 3 * h * inter)

vae_cfg = AutoencoderKL.load_config(os.path.join(M, "vae"))
with torch.device("meta"):
    vae = AutoencoderKL.from_config(vae_cfg)

out = {}
for (w, hgt), _ in contract.SIZES:
    L_img = (hgt // 16) * (w // 16)
    L_all = L_img + cap
    lin = 2 * (groups.get("noise_refiner", 0) * L_img + groups.get("context_refiner", 0) * cap
               + groups.get("layers", 0) * L_all)
    other = sum(v for k, v in groups.items() if k not in ("noise_refiner", "context_refiner", "layers"))
    lin += 2 * other * L_img          # embedders and the final layer: per image token (an upper bound)
    att = 4 * dim * (n_ref * L_img ** 2 + n_ref * cap ** 2 + n_layers * L_all ** 2)
    dit_f = contract.STEPS - 1        # 9 steps = 8 DiT forwards
    te_f = 2 * te_params * cap + 4 * q * L_te * cap ** 2
    z = torch.empty(1, vae_cfg["latent_channels"], hgt // 8, w // 8, device="meta", dtype=torch.bfloat16)
    with FlopCounterMode(display=False) as fc:
        vae.to(torch.bfloat16).decode(z)
    vae_f = fc.get_total_flops()
    total = dit_f * (lin + att) + te_f + vae_f
    out[f"{w}x{hgt}"] = round(total / 1e12, 1)
    print(f"{w}x{hgt}: DiT {dit_f} x {(lin + att) / 1e12:.2f} TFLOP (attention {att / (lin + att):.0%}), "
          f"text {te_f / 1e12:.2f}, VAE {vae_f / 1e12:.2f} -> {total / 1e12:.1f} TFLOP, "
          f"{total / 181e12:.2f} s at 181 TFLOPS")
print("ROOFLINE_TFLOP =", json.dumps(out))
