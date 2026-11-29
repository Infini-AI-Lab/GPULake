"""The starter: Hy4-flash's compressed lightning indexer in plain PyTorch. Correct and slow.

It keeps, per sequence, the token keys and the rope'd group keys (bf16), scores every query against every
complete group in fp32 (true fp32 matmuls, in chunks of 64 queries), and picks the 511 best with torch.topk, one
sequence at a time. Replace it with something fast; keep the interface:

    ix = Indexer(weights)                 # weights: the layer's indexer tensors (see /opt/hy4idx/spec.py NAMES)
    seq = ix.new_sequence(token_keys)     # [L, 128] bf16: the first L slots of a sequence (positions 0..L-1)
    sel = ix(seqs, x, c, new)             # x [N, 3072], c [N, 1024] bf16 for new[b] tokens of each seqs[b]
                                          # -> [N, 512] int32 group ids per new token (any order)
"""
import torch

HEADS, DIM, ROPE_DIM, RATIO, SELECT = 16, 128, 64, 4, 512
THETA, EPS = 1e7, 1e-5
HEAD_SCALE = HEADS ** -0.5 * DIM ** -0.5
CHUNK = 64


def _linear(a, wt):
    return (a.float() @ wt.float().t()).to(torch.bfloat16)


def _rms(h, weight):
    hf = h.float()
    hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + EPS)
    return weight * hf.to(h.dtype)


class _Sequence:
    def __init__(self, token_keys, group_keys):
        self.tk = token_keys            # [L, 128] bf16
        self.keys = group_keys          # [L // 4, 128] bf16, rope'd


class Indexer:
    def __init__(self, weights):
        self.w = weights
        torch.backends.cuda.matmul.allow_tf32 = False
        self.inv_freq = 1.0 / (THETA ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device="cuda") / ROPE_DIM))

    def _rope(self, x, pos):
        ang = pos.float()[:, None] * self.inv_freq
        c, s = ang.cos().to(torch.bfloat16).float(), ang.sin().to(torch.bfloat16).float()
        if x.dim() == 3:
            c, s = c[:, None, :], s[:, None, :]
        r = x[..., DIM - ROPE_DIM:].float()
        a, b = r[..., 0::2], r[..., 1::2]
        out = torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)
        return torch.cat((x[..., :DIM - ROPE_DIM], out.to(torch.bfloat16)), dim=-1)

    def _group_keys(self, tk, first_group):
        w = self.w
        g = tk.view(-1, RATIO, DIM).float()
        v = g @ w["wv"].t()
        a = g @ w["wg"].t() + w["ape"]
        p = (v * a.softmax(dim=1)).sum(dim=1)
        key = _rms(p, w["pool_norm"]).to(torch.bfloat16)
        pos = (torch.arange(key.shape[0], device=tk.device) + first_group) * RATIO
        return self._rope(key, pos)

    def new_sequence(self, token_keys):
        G = token_keys.shape[0] // RATIO
        return _Sequence(token_keys, self._group_keys(token_keys[:G * RATIO], 0))

    @torch.no_grad()
    def __call__(self, seqs, x, c, new):
        w = self.w
        out, off = [], 0
        for s, n in zip(seqs, new):
            xs, cs = x[off:off + n], c[off:off + n]
            off += n
            L = s.tk.shape[0]
            s.tk = torch.cat((s.tk, _rms(_linear(xs, w["wk"]), w["k_norm"])))
            g_old, g_new = s.keys.shape[0], (L + n) // RATIO
            if g_new > g_old:
                s.keys = torch.cat((s.keys, self._group_keys(s.tk[g_old * RATIO:g_new * RATIO], g_old)))
            slots = torch.arange(L, L + n, device=x.device)
            q = self._rope(_linear(cs, w["wq"]).view(n, HEADS, DIM), slots)
            hw = _linear(xs, w["wh"]).float() * HEAD_SCALE
            own = slots // RATIO
            keys = s.keys.float()
            groups = torch.arange(keys.shape[0], device=x.device)
            for i in range(0, n, CHUNK):
                sc = torch.relu(torch.matmul(q[i:i + CHUNK].float(), keys.t()))          # [chunk, 16, G]
                sc = torch.matmul(hw[i:i + CHUNK].unsqueeze(1), sc).squeeze(1)          # [chunk, G]
                sc = sc.masked_fill(groups[None, :] >= own[i:i + CHUNK, None], float("-inf"))
                top = sc.topk(SELECT - 1, dim=-1).indices
                out.append(torch.cat((top, own[i:i + CHUNK, None]), dim=-1).to(torch.int32))
        return torch.cat(out)
