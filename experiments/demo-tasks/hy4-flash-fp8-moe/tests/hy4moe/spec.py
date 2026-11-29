"""The frozen function of this task: the MoE block of tencent/Hy4-flash-FP8's sparse decoder layers, and its
reference computation (exact FP8 arithmetic emulated in FP32).

The block (Transformers' `HYV4FlashMoE`, pull request 50903, at the checkpoint's own precision):

    x                       [T, 3072] bf16    (the output of the layer's post-attention RMSNorm)
    router                  logits = x @ Wr^T in fp32; s = sigmoid(logits); top-16 of (s + bias) over 512
                            experts; w = s[top] / sum(s[top]) * 3.998                         (fp32)
    z = x @ Wpre^T          [T, 1536] bf16    (bf16 weights, fp32 accumulation)
    per chosen expert e     gu = fp8_linear(z, Wgu[e])      [3072] = gate | up                 (W8A8, block FP8)
                            h  = silu(min(gate, 10)) * clamp(up, -10, 10)                      (bf16)
                            y  = fp8_linear(h, Wd[e])       [1536]
    r = sum_j w_j * y_j     [T, 1536]
    routed = r @ Wpost^T    [T, 3072] bf16
    shared = (silu(x Wsg^T) * (x Wsu^T)) @ Wsd^T              (bf16)
    out = RMSNorm(routed + shared) * gamma                    [T, 3072] bf16

fp8_linear(a, W) is the checkpoint's fine-grained FP8 scheme: W is float8_e4m3fn with one scale per 128x128 block
(`*_scale`, multiplied in); `a` is quantized on the fly with one scale per token and 128-channel group,
scale = max(amax(|a_group|), 1e-10) / 448, q = e4m3(clamp(a / scale, -448, 448)); the products are summed in fp32.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HIDDEN, LATENT, INTER, NUM_EXPERTS, TOP_K = 3072, 1536, 1536, 512, 16
ROUTED_SCALE, SWIGLU_LIMIT, NORM_EPS = 3.998, 10.0, 1e-5
FP8, FP8_MAX, GROUP, QUANT_EPS = torch.float8_e4m3fn, 448.0, 128, 1e-10

# checkpoint name (relative to the layer's `mlp.`) -> the name the task uses
NAMES = {
    "gate.weight": "router.weight",                         # [512, 3072] bf16
    "gate.e_score_correction_bias": "router.bias",          # [512] fp32 (selection only)
    "routed_expert_down_proj.weight": "pre_proj.weight",    # [1536, 3072] bf16
    "routed_expert_up_proj.weight": "post_proj.weight",     # [3072, 1536] bf16
    "experts.gate_up_proj": "experts.gate_up",              # [512, 3072, 1536] e4m3 (rows 0-1535 gate, 1536- up)
    "experts.gate_up_proj_scale_inv": "experts.gate_up_scale",   # [512, 24, 12] bf16
    "experts.down_proj": "experts.down",                    # [512, 1536, 1536] e4m3
    "experts.down_proj_scale_inv": "experts.down_scale",    # [512, 12, 12] bf16
    "shared_experts.gate_proj.weight": "shared.gate",       # [1536, 3072] bf16
    "shared_experts.up_proj.weight": "shared.up",           # [1536, 3072] bf16
    "shared_experts.down_proj.weight": "shared.down",       # [3072, 1536] bf16
    "combine_output_norm.weight": "out_norm.weight",        # [3072] bf16
}
INPUT_NORM = "post_attention_layernorm.weight"              # used only to make realistic inputs


def load_layer(path: str, device="cuda") -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """(the block's weights by task name, the layer's input-norm weight), on `device`."""
    raw = load_file(path, device=str(device))
    w = {NAMES[k]: v for k, v in raw.items() if k in NAMES}
    missing = set(NAMES.values()) - set(w)
    if missing:
        raise RuntimeError(f"{path}: missing {sorted(missing)}")
    return w, raw[INPUT_NORM]


def fp32_matmul():
    """The reference's matmuls are true fp32 (no TF32)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def route(w, x: torch.Tensor):
    """(top-k expert ids [T, 16] int64, routing weights [T, 16] fp32, selection scores [T, 512] fp32)."""
    logits = x.float() @ w["router.weight"].float().t()
    s = logits.sigmoid()
    choice = s + w["router.bias"].float()
    idx = torch.topk(choice, TOP_K, dim=-1, sorted=True).indices
    wt = s.gather(1, idx)
    wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * ROUTED_SCALE
    return idx, wt, choice


def quant_act(a: torch.Tensor):
    """Per-token, per-128-channel-group dynamic e4m3 quantization: (q [n, K] e4m3, scale [n, K/128] fp32)."""
    n, k = a.shape
    g = a.float().view(n, k // GROUP, GROUP)
    scale = g.abs().amax(-1).clamp_min(QUANT_EPS) / FP8_MAX
    q = (g / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q.view(n, k), scale


def dequant_act(q, scale):
    n, k = q.shape
    return (q.float().view(n, k // GROUP, GROUP) * scale[..., None]).view(n, k)


def dequant_weight(q: torch.Tensor, scale: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """[N, K] e4m3 with [N/128, K/128] block scales -> [N, K] in `dtype` (exact in fp32)."""
    s = scale.float().repeat_interleave(GROUP, 0).repeat_interleave(GROUP, 1)
    return (q.float() * s).to(dtype)


def fp8_linear_ref(a: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """W8A8 block-FP8 linear, emulated exactly in fp32: returns fp32 [n, N]."""
    aq, ascale = quant_act(a)
    return dequant_act(aq, ascale) @ dequant_weight(q, scale).t()


def bf16_linear(a, wt):
    """A bf16 linear as the checkpoint runs it: bf16 operands, fp32 accumulation, bf16 result."""
    return (a.float() @ wt.float().t()).to(torch.bfloat16)


def rmsnorm(h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hf = h.float()
    hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + NORM_EPS)
    return weight * hf.to(torch.bfloat16)


@torch.no_grad()
def reference(w, x: torch.Tensor, idx=None, wt=None) -> torch.Tensor:
    """The block's output [T, 3072] bf16, computed from its definition (fp32 emulation of the FP8 math).
    `idx`/`wt` override the routing (used to score a token whose 16th/17th choices are tied)."""
    fp32_matmul()
    if idx is None:
        idx, wt, _ = route(w, x)
    z = bf16_linear(x, w["pre_proj.weight"])
    r = torch.zeros(x.shape[0], LATENT, dtype=torch.float32, device=x.device)
    flat = idx.flatten()
    order = torch.argsort(flat, stable=True)
    experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
    start = 0
    for e, c in zip(experts.tolist(), counts.tolist()):
        sel = order[start:start + c]
        start += c
        tok = sel // TOP_K
        gu = fp8_linear_ref(z[tok], w["experts.gate_up"][e], w["experts.gate_up_scale"][e]).to(torch.bfloat16)
        gate, up = gu[:, :INTER].float(), gu[:, INTER:].float()
        h = (F.silu(gate.clamp(max=SWIGLU_LIMIT)) * up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)).to(torch.bfloat16)
        y = fp8_linear_ref(h, w["experts.down"][e], w["experts.down_scale"][e])
        r.index_add_(0, tok, y * wt.flatten()[sel, None])
    routed = bf16_linear(r.to(torch.bfloat16), w["post_proj.weight"])
    g = bf16_linear(x, w["shared.gate"]).float()
    u = bf16_linear(x, w["shared.up"]).float()
    shared = bf16_linear((F.silu(g) * u).to(torch.bfloat16), w["shared.down"])
    return rmsnorm((routed.float() + shared.float()).to(torch.bfloat16), w["out_norm.weight"])
