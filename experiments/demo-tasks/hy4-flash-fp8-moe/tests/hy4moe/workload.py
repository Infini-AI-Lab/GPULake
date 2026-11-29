"""The workload: which token counts are timed, and the inputs the block is fed.

Token counts come in 8 buckets that span serving: decode batches and prefill chunks. Each measurement draws
DRAWS token counts per bucket (log-uniform within it) from its seed, and fresh inputs for every timed call.

Inputs model the block's real input, the output of the layer's post-attention RMSNorm (with the layer's own norm
weight): each token is one of many "token types" (Zipf-distributed, as words are) plus per-token noise. Tokens of
a common type route alike, so the experts' loads are uneven the way real batches are (a few experts get many
tokens, most get few), and the router's real weights and bias decide where they go.
"""
from __future__ import annotations

import math

import torch

from .spec import HIDDEN, NORM_EPS

BUCKETS = [(1, 8), (9, 32), (33, 128), (129, 512), (513, 2048), (2049, 4096), (4097, 8192), (8193, 16384)]
BUCKET_NAMES = ["decode 1-8", "decode 9-32", "decode 33-128", "decode 129-512",
                "prefill 513-2K", "prefill 2K-4K", "prefill 4K-8K", "prefill 8K-16K"]
DRAWS = 3                                    # token counts per bucket per measurement
REPS = [16, 16, 12, 12, 8, 6, 4, 4]          # timed calls per token count (each on fresh inputs)
TYPES, ZIPF_S, NOISE = 8192, 1.0, 0.7


def token_counts(seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for lo, hi in BUCKETS:
        u = torch.rand(DRAWS, generator=g, dtype=torch.float64)
        out.append(sorted({int(round(math.exp(math.log(lo) + float(v) * (math.log(hi) - math.log(lo))))) for v in u}))
    return out


class Inputs:
    """Inputs for one layer. `corpus_seed` fixes the token types (development and verdict use different ones);
    `draw(n, seed)` makes n tokens."""

    def __init__(self, norm_weight: torch.Tensor, corpus_seed: int, device="cuda"):
        g = torch.Generator(device=device).manual_seed(corpus_seed)
        self.types = torch.randn(TYPES, HIDDEN, generator=g, device=device)
        p = 1.0 / torch.arange(1, TYPES + 1, device=device, dtype=torch.float64) ** ZIPF_S
        self.p = (p / p.sum()).float()
        self.norm = norm_weight
        self.device = device

    def draw(self, n: int, seed: int, scale: float = 1.0, same_type: bool = False) -> torch.Tensor:
        g = torch.Generator(device=self.device).manual_seed(seed)
        if same_type:
            t = torch.zeros(n, dtype=torch.long, device=self.device)
            z = self.types[t] + NOISE * 0.01 * torch.randn(n, HIDDEN, generator=g, device=self.device)
        else:
            t = torch.multinomial(self.p, n, replacement=True, generator=g)
            z = self.types[t] + NOISE * torch.randn(n, HIDDEN, generator=g, device=self.device)
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        return (self.norm * z.to(torch.bfloat16) * scale).contiguous()
