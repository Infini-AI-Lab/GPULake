"""The frozen function of this task: the compressed lightning indexer of tencent/Hy4-flash-FP8's sparse-attention
(DSA) layers, and its exact reference.

The indexer (Transformers' `HYV4FlashCompressedIndexer`, pull request 50903 at eb1d5db4, text positions):
for each new token t of a sequence (slot t, position t), given the attention input x_t [3072] and the attention's
query latent c_t [1024] (q_a_layernorm(q_a_proj(x_t))):

    token key      k_t = RMSNorm_tok(x_t Wk^T)                         [128] bf16 (cached for the sequence)
    group key      every 4 slots 4g..4g+3 form group g; once complete:
                   v_s = k_s Wv^T, a_s = k_s Wg^T + ape_s   (s = 0..3, fp32; Wv, Wg, ape are fp32)
                   p_g = sum_s softmax_s(a)_s * v_s                    [128] fp32
                   K_g = rope(RMSNorm_key(p_g), position 4g)           [128] bf16
    query          Q_t = rope(c_t Wq^T, position t)                    [16, 128] bf16
    head weights   w_t = (x_t Wh^T) * 16^-1/2 * 128^-1/2               [16] (bf16 product, then fp32)
    score          s_t(g) = sum_h w_t,h * relu(Q_t,h . K_g)            fp32, for complete groups g < t // 4
    selection      the 511 groups with the highest s_t(g), plus t's own group t // 4: 512 groups (2048 slots)

* Linears: bf16 weights and inputs, fp32 accumulation, bf16 result. RMSNorm: in fp32, cast to the input's dtype,
  times the weight (eps 1e-5); RMSNorm_key's input and weight are fp32 and its result is cast to bf16.
* rope (GPT-J style, on the last 64 of the 128 channels): pair j = (64 + 2j, 65 + 2j), angle = pos * 1e7^(-2j/64)
  in fp32, cos and sin rounded to bf16, (a, b) -> (a cos - b sin, b cos + a sin) in fp32, rounded to bf16.
* Every measured call has at least 8192 tokens of context, so every query has at least 2047 complete groups and
  the selection is never short.
"""
from __future__ import annotations

import math

import torch
from safetensors.torch import load_file

HIDDEN, QLORA, HEADS, DIM, ROPE_DIM = 3072, 1024, 16, 128, 64
RATIO, INDEX_TOPK = 4, 2048
GROUPS_SELECTED = INDEX_TOPK // RATIO          # 512: 511 best complete groups + the query's own group
THETA, NORM_EPS = 1e7, 1e-5
HEAD_SCALE = HEADS ** -0.5 * DIM ** -0.5

# checkpoint name (relative to the layer's `self_attn.compressed_indexer.`) -> the name the task uses
NAMES = {
    "query_projection.weight": "wq",              # [2048, 1024] bf16
    "head_weight_projection.weight": "wh",        # [16, 3072] bf16
    "token_key_projection.weight": "wk",          # [128, 3072] bf16
    "token_key_norm.weight": "k_norm",            # [128] bf16
    "key_value_projection.weight": "wv",          # [128, 128] fp32
    "key_gate_projection.weight": "wg",           # [128, 128] fp32
    "intra_group_ape": "ape",                     # [4, 128] fp32
    "key_norm.weight": "pool_norm",               # [128] fp32
}
# used only to make realistic inputs: x = RMSNorm_in(residual), c = RMSNorm_q(x Wqa^T)
INPUT_NAMES = {"input_layernorm.weight": "in_norm", "q_a_proj.weight": "wqa", "q_a_layernorm.weight": "qa_norm"}


def load_layer(path: str, device="cuda") -> tuple[dict, dict]:
    """(the indexer's weights by task name, the input-side weights), on `device`."""
    raw = load_file(path, device=str(device))
    w = {NAMES[k]: v for k, v in raw.items() if k in NAMES}
    inp = {INPUT_NAMES[k]: v for k, v in raw.items() if k in INPUT_NAMES}
    missing = (set(NAMES.values()) - set(w)) | (set(INPUT_NAMES.values()) - set(inp))
    if missing:
        raise RuntimeError(f"{path}: missing {sorted(missing)}")
    return w, inp


def fp32_matmul():
    """The reference's matmuls are true fp32 (no TF32)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def bf16_linear(a: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    """bf16 operands, fp32 accumulation, bf16 result."""
    return (a.float() @ wt.float().t()).to(torch.bfloat16)


def rmsnorm(h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hf = h.float()
    hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + NORM_EPS)
    return weight * hf.to(h.dtype)


def inv_freq(device="cuda") -> torch.Tensor:
    return 1.0 / (THETA ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device=device) / ROPE_DIM))


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """x [..., n, (heads,) 128] bf16, pos [n] int: GPT-J rope on the last 64 channels (see the module docstring)."""
    ang = pos.float()[:, None] * inv_freq(x.device)                 # [n, 32]
    c, s = ang.cos().to(torch.bfloat16).float(), ang.sin().to(torch.bfloat16).float()
    if x.dim() == 3:                                                 # [n, heads, 128]
        c, s = c[:, None, :], s[:, None, :]
    r = x[..., DIM - ROPE_DIM:].float()
    a, b = r[..., 0::2], r[..., 1::2]
    out = torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)
    return torch.cat((x[..., :DIM - ROPE_DIM], out.to(torch.bfloat16)), dim=-1)


def token_keys(w, x: torch.Tensor) -> torch.Tensor:
    """[n, 3072] bf16 -> [n, 128] bf16 token keys."""
    return rmsnorm(bf16_linear(x, w["wk"]), w["k_norm"])


def group_keys(w, tk: torch.Tensor, first_group: int = 0) -> torch.Tensor:
    """Token keys of whole groups [4 G, 128] bf16 (groups first_group, first_group+1, ...) -> [G, 128] bf16 group
    keys, rope'd at each group's first slot."""
    g = tk.view(-1, RATIO, DIM).float()
    v = g @ w["wv"].t()
    a = g @ w["wg"].t() + w["ape"]
    p = (v * a.softmax(dim=1)).sum(dim=1)
    key = rmsnorm(p, w["pool_norm"]).to(torch.bfloat16)
    pos = (torch.arange(key.shape[0], device=tk.device) + first_group) * RATIO
    return rope(key, pos)


def queries(w, c: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """[n, 1024] bf16 query latents at slots pos -> [n, 16, 128] bf16 rope'd queries."""
    q = bf16_linear(c, w["wq"]).view(-1, HEADS, DIM)
    return rope(q, pos)


def head_weights(w, x: torch.Tensor) -> torch.Tensor:
    return bf16_linear(x, w["wh"]).float() * HEAD_SCALE


@torch.no_grad()
def scores(q: torch.Tensor, keys: torch.Tensor, hw: torch.Tensor) -> torch.Tensor:
    """q [n, 16, 128] bf16, keys [G, 128] bf16, hw [n, 16] fp32 -> [n, G] fp32 = sum_h hw_h relu(q_h . K_g)."""
    fp32_matmul()
    s = torch.relu(torch.matmul(q.float(), keys.float().t()))      # [n, 16, G]
    return torch.matmul(hw.unsqueeze(1), s).squeeze(1)


@torch.no_grad()
def reference(w, tk_all: torch.Tensor, x: torch.Tensor, c: torch.Tensor, slots: torch.Tensor,
              keys_all: torch.Tensor | None = None, chunk: int = 64):
    """The exact selection for queries at `slots` of one sequence.

    tk_all [L, 128] bf16: the sequence's token keys up to (at least) the last query; x [n, 3072], c [n, 1024] bf16
    are the queries' inputs; slots [n]. Returns (selected [n, 512] int64 sorted, s511 [n] the 511th-best score,
    the full scores [n, G] fp32 with invalid groups at -inf). keys_all: precomputed group_keys(w, tk_all) to reuse."""
    fp32_matmul()
    G = tk_all.shape[0] // RATIO
    if keys_all is None:
        keys_all = group_keys(w, tk_all[:G * RATIO])
    q = queries(w, c, slots)
    hw = head_weights(w, x)
    own = slots // RATIO
    sel, kth, full = [], [], []
    for i in range(0, len(slots), chunk):
        sc = scores(q[i:i + chunk], keys_all, hw[i:i + chunk])
        valid = torch.arange(G, device=sc.device)[None, :] < own[i:i + chunk, None]
        sc = sc.masked_fill(~valid, float("-inf"))
        top = sc.topk(GROUPS_SELECTED - 1, dim=-1)
        sel.append(torch.cat((top.indices, own[i:i + chunk, None]), dim=-1).sort(dim=-1).values)
        kth.append(top.values[:, -1])
        full.append(sc)
    return torch.cat(sel), torch.cat(kth), torch.cat(full)


def roofline_ms(new_tokens: list[int], contexts: list[int]) -> float:
    """The least time one call can take on an L40: the larger of what it must move and what it must compute, each
    at the card's peak, with the precision the task allows (FP8 e4m3 queries and group keys, one fp32 scale per
    128-vector; see the brief).

    * Bytes (864 GB/s): every complete group key of every sequence once (128 B + a 4 B scale), the new tokens'
      inputs (x and c, bf16), the selections (512 int32 per query), the weights (bf16 / fp32 as stored), and the
      new tokens' keys written back (128 B each).
    * Arithmetic: the scores' dot products, 2 * 16 * 128 per (query, valid group), at the e4m3 tensor peak
      (362 TFLOPS); the weighted sum over heads, 2 * 16 per (query, group), on fp32 CUDA cores (90.5 TFLOPS); the
      projections (Wq, Wk, Wh) at the bf16 tensor peak (181 TFLOPS); the pooling of new groups at fp32 (90.5).
    The top-k selection is not counted: the roofline is the bound, not a target."""
    BW, FP8, BF16, FP32 = 864e9, 362e12, 181e12, 90.5e12
    weights_b = 2048 * 1024 * 2 + 16 * 3072 * 2 + 128 * 3072 * 2 + 2 * 128 * 128 * 4 + 4 * 128 * 4 + 128 * 6
    nbytes = weights_b
    flop_fp8 = flop_fp32 = flop_bf16 = 0.0
    for n, L in zip(new_tokens, contexts):
        groups_end = (L + n) // RATIO
        nbytes += groups_end * (DIM + 4) + n * (HIDDEN + QLORA) * 2 + n * GROUPS_SELECTED * 4 + n * DIM * 2
        # query at slot t has t // 4 complete groups: sum over the n new slots L .. L+n-1
        pairs = sum((L + i) // RATIO for i in range(n)) if n <= 64 else n * ((2 * L + n - 1) / 2) / RATIO
        flop_fp8 += 2 * HEADS * DIM * pairs
        flop_fp32 += 2 * HEADS * pairs + (n / RATIO) * RATIO * 2 * 2 * DIM * DIM
        flop_bf16 += n * 2 * (QLORA * HEADS * DIM + HIDDEN * (DIM + HEADS))
    t = max(nbytes / BW, flop_fp8 / FP8 + flop_fp32 / FP32 + flop_bf16 / BF16)
    return t * 1e3


def recall(selected: torch.Tensor, reference_sel: torch.Tensor) -> torch.Tensor:
    """Per query: the share of the reference's 511 best groups (its own group excluded) that `selected` contains."""
    ref = reference_sel.sort(dim=-1).values
    hit = torch.zeros(ref.shape, dtype=torch.bool, device=ref.device)
    s = selected.sort(dim=-1).values
    pos = torch.searchsorted(s, ref).clamp(max=s.shape[1] - 1)
    hit = s.gather(1, pos) == ref
    return (hit.sum(-1).float() - 1) / (GROUPS_SELECTED - 1)        # the own group always matches (checked apart)


def math_check():
    assert GROUPS_SELECTED == 512 and math.isclose(HEAD_SCALE, 1 / math.sqrt(16 * 128))
