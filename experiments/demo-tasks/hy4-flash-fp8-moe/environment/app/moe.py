"""The starter: the Hy4-flash-FP8 MoE block in plain PyTorch. Correct and slow.

It dequantizes every expert to bf16 once (7.2 GB per layer), then on each call loops over the experts the batch
hit, quantizes each expert's input to e4m3 per 128-channel group and back (so the arithmetic is the checkpoint's
W8A8 to within bf16 rounding), and runs bf16 cuBLAS matmuls. This file is the speed baseline of the task (1.0x):
the grader times a frozen copy of it next to your /app/moe.py.

The interface the grader uses (keep it):

    layer = MoELayer(weights)   # weights: dict of CUDA tensors (see /opt/hy4moe/spec.py); untimed, <= 300 s
    y = layer(x)                # x: [T, 3072] bf16 contiguous CUDA tensor -> [T, 3072] bf16; timed
"""
import torch
import torch.nn.functional as F

H, L, I, E, K = 3072, 1536, 1536, 512, 16
SCALE, LIMIT, EPS = 3.998, 10.0, 1e-5
FP8, FP8_MAX, G = torch.float8_e4m3fn, 448.0, 128


def _dequant_experts(q, s):
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    for e in range(q.shape[0]):
        out[e] = (q[e].float() * s[e].float().repeat_interleave(G, 0).repeat_interleave(G, 1)).to(torch.bfloat16)
    return out


def _fake_quant(a):
    """bf16 [n, k] -> its per-token, per-128-group e4m3 quantization, dequantized back to bf16."""
    n, k = a.shape
    g = a.float().view(n, k // G, G)
    scale = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / FP8_MAX
    q = (g / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return (q.float() * scale).view(n, k).to(torch.bfloat16)


class MoELayer:
    def __init__(self, weights):
        self.w = weights
        self.gate_up = _dequant_experts(weights["experts.gate_up"], weights["experts.gate_up_scale"])
        self.down = _dequant_experts(weights["experts.down"], weights["experts.down_scale"])

    @torch.no_grad()
    def __call__(self, x):
        w = self.w
        # router (fp32): sigmoid scores; the bias only picks the experts
        s = (x.float() @ w["router.weight"].float().t()).sigmoid()
        idx = torch.topk(s + w["router.bias"].float(), K, dim=-1).indices
        wt = s.gather(1, idx)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * SCALE
        # routed experts, in the 1536-wide latent space
        z = F.linear(x, w["pre_proj.weight"])
        r = torch.zeros(x.shape[0], L, dtype=torch.float32, device=x.device)
        flat = idx.flatten()
        order = torch.argsort(flat, stable=True)
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        start = 0
        for e, c in zip(experts.tolist(), counts.tolist()):
            sel = order[start:start + c]
            start += c
            tok = sel // K
            gu = F.linear(_fake_quant(z[tok]), self.gate_up[e])
            gate, up = gu[:, :I].float(), gu[:, I:].float()
            h = (F.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT)).to(torch.bfloat16)
            y = F.linear(_fake_quant(h), self.down[e]).float()
            r.index_add_(0, tok, y * wt.flatten()[sel, None])
        routed = F.linear(r.to(torch.bfloat16), w["post_proj.weight"])
        # shared expert (bf16)
        shared = F.linear(F.silu(F.linear(x, w["shared.gate"])) * F.linear(x, w["shared.up"]), w["shared.down"])
        # output RMSNorm
        hs = (routed.float() + shared.float()).to(torch.bfloat16).float()
        hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + EPS)
        return w["out_norm.weight"] * hs.to(torch.bfloat16)
