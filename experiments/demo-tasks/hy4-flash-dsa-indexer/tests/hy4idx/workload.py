"""The workload: which calls are timed, and the inputs the indexer is fed.

A call serves a batch of sequences. Each sequence already holds a context of L cached tokens and receives n new
tokens: decode calls give every sequence of the batch one token; prefill calls give one sequence a chunk. 8 buckets
span serving (BUCKETS); each measurement draws DRAWS configurations per bucket from its seed (log-uniform within the
bucket's ranges).

Inputs model the indexer's real inputs. The attention input x is the output of the layer's own input RMSNorm (its
real weight) applied to "token types" (8192 Zipf-distributed centres, as words are) plus per-token noise; the query
latent is c = RMSNorm_q(x Wqa^T) with the layer's real q_a_proj and norm. A context's token keys are those of such
tokens, so recurring token types make recurring keys, as recurring words do, and the score distributions over a
long context are as peaked as the layer's real weights make them.
"""
from __future__ import annotations

import math

import torch

from .spec import HIDDEN, NORM_EPS, bf16_linear, rmsnorm, token_keys

# (name, kind, batch, new tokens (lo, hi), context (lo, hi))
BUCKETS = [
    ("decode 1 seq 8K-32K", "decode", 1, (1, 1), (8192, 32768)),
    ("decode 1 seq 32K-128K", "decode", 1, (1, 1), (32768, 131072)),
    ("decode 8 seqs 8K-64K", "decode", 8, (1, 1), (8192, 65536)),
    ("decode 32 seqs 8K-32K", "decode", 32, (1, 1), (8192, 32768)),
    ("prefill 256-1K at 8K-32K", "prefill", 1, (256, 1024), (8192, 32768)),
    ("prefill 1K-4K at 8K-64K", "prefill", 1, (1024, 4096), (8192, 65536)),
    ("prefill 4K-8K at 8K-32K", "prefill", 1, (4096, 8192), (8192, 32768)),
    ("prefill 2K-4K at 64K-120K", "prefill", 1, (2048, 4096), (65536, 122880)),
]
BUCKET_NAMES = [b[0] for b in BUCKETS]
DRAWS = 2                                     # configurations per bucket per measurement
REPS = {"decode": 8, "prefill": 3}            # timed calls per configuration (decode: 8 consecutive steps)
TYPES, ZIPF_S, NOISE = 8192, 1.0, 0.7



def seed64(seed: int) -> int:
    """A derived seed (any Python int: measurement seeds go up to 2^32, and derived ones multiply them) as torch's
    generators take it: reduced mod 2^63. Seeds already below 2^63 are unchanged."""
    return int(seed) % (1 << 63)

def _loguniform(g, lo, hi):
    if lo == hi:
        return lo
    u = float(torch.rand(1, generator=g, dtype=torch.float64))
    return int(round(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))))


def configs(seed: int) -> list[list[dict]]:
    """Per bucket, DRAWS configurations: {"contexts": [L per sequence], "new": [n per sequence]}."""
    g = torch.Generator().manual_seed(seed64(seed))
    out = []
    for _, kind, batch, (nlo, nhi), (clo, chi) in BUCKETS:
        cs = []
        for _ in range(DRAWS):
            contexts = [_loguniform(g, clo, chi) for _ in range(batch)]
            new = [_loguniform(g, nlo, nhi) for _ in range(batch)]
            cs.append({"contexts": contexts, "new": new})
        out.append(cs)
    return out


class Inputs:
    """Inputs for one layer. `corpus_seed` fixes the token types (development and verdict use different ones)."""

    def __init__(self, inp: dict, corpus_seed: int, device="cuda"):
        g = torch.Generator(device=device).manual_seed(seed64(corpus_seed))
        self.types = torch.randn(TYPES, HIDDEN, generator=g, device=device)
        p = 1.0 / torch.arange(1, TYPES + 1, device=device, dtype=torch.float64) ** ZIPF_S
        self.p = (p / p.sum()).float()
        self.inp = inp
        self.device = device

    def draw(self, n: int, seed: int, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """n tokens: (x [n, 3072] bf16, c [n, 1024] bf16)."""
        g = torch.Generator(device=self.device).manual_seed(seed64(seed))
        t = torch.multinomial(self.p, n, replacement=True, generator=g)
        z = self.types[t] + NOISE * torch.randn(n, HIDDEN, generator=g, device=self.device)
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        x = (self.inp["in_norm"] * z.to(torch.bfloat16) * scale).contiguous()
        c = rmsnorm(bf16_linear(x, self.inp["wqa"]), self.inp["qa_norm"]).contiguous()
        return x, c

    @torch.no_grad()
    def context(self, w: dict, L: int, seed: int, chunk: int = 8192) -> torch.Tensor:
        """The token keys [L, 128] bf16 of an L-token context (the exact token-key function, chunk by chunk)."""
        out = torch.empty(L, 128, dtype=torch.bfloat16, device=self.device)
        for i in range(0, L, chunk):
            n = min(chunk, L - i)
            x, _ = self.draw(n, seed * 1_000_003 + i)
            out[i:i + n] = token_keys(w, x)
        return out
