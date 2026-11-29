"""The 'for scale' reference arm (not shipped to agents): the routed experts on SGLang's own Triton fused-MoE
kernels (lmsysorg/sglang:v0.5.19: moe_align_block_size, then invoke_fused_moe_kernel for gate/up and for down,
block-FP8 W8A8 with SGLang's per-token-group activation quantization), with SGLang's default block-FP8 tile config
(there is no tuned config for this shape on the L40). Everything else (router, projections, the clamped SwiGLU
between the two kernels, the top-k sum, shared expert, norm) in PyTorch as the starter does. This is the same
sequence SGLang's fused_experts_impl runs, called below its server-only wrapper.
"""
import torch
import torch.nn.functional as F
import triton.language as tl
from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

CONFIG = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 32, "num_warps": 4,
          "num_stages": 3}
H, L, I, E, K = 3072, 1536, 1536, 512, 16
SCALE, LIMIT, EPS = 3.998, 10.0, 1e-5
FLAGS = dict(compute_type=tl.bfloat16, use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
             use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128], filter_expert=False)


class MoELayer:
    def __init__(self, weights):
        self.w = weights
        self.w1 = weights["experts.gate_up"]                       # [E, 2I, L] e4m3, gate rows then up rows
        self.w2 = weights["experts.down"]                          # [E, L, I] e4m3
        self.s1 = weights["experts.gate_up_scale"].float().contiguous()
        self.s2 = weights["experts.down_scale"].float().contiguous()

    @torch.no_grad()
    def __call__(self, x):
        w = self.w
        s = (x.float() @ w["router.weight"].float().t()).sigmoid()
        idx = torch.topk(s + w["router.bias"].float(), K, dim=-1).indices.to(torch.int32)
        wt = s.gather(1, idx.long())
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * SCALE
        z = F.linear(x, w["pre_proj.weight"])
        T = z.shape[0]
        sorted_ids, expert_ids, ntpp = moe_align_block_size(idx, CONFIG["BLOCK_SIZE_M"], E)
        c1 = torch.empty(T * K, 2 * I, device=x.device, dtype=torch.bfloat16)
        invoke_fused_moe_kernel(z, self.w1, None, c1, None, self.s1, None, wt, idx, sorted_ids, expert_ids, ntpp,
                                False, K, CONFIG, **FLAGS)
        gate, up = c1.chunk(2, dim=-1)
        h = (F.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT)).contiguous()
        c3 = torch.empty(T * K, L, device=x.device, dtype=torch.bfloat16)
        invoke_fused_moe_kernel(h, self.w2, None, c3, None, self.s2, None, wt, idx, sorted_ids, expert_ids, ntpp,
                                True, 1, CONFIG, **FLAGS)
        r = c3.view(T, K, L).float().sum(1).to(torch.bfloat16)
        routed = F.linear(r, w["post_proj.weight"])
        shared = F.linear(F.silu(F.linear(x, w["shared.gate"])) * F.linear(x, w["shared.up"]), w["shared.down"])
        hs = (routed.float() + shared.float()).to(torch.bfloat16).float()
        hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + EPS)
        return w["out_norm.weight"] * hs.to(torch.bfloat16)
