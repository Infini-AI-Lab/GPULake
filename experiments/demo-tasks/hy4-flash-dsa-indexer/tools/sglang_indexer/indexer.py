"""The 'for scale' reference arm (not shipped to agents): SGLang's own Hy4-flash IndexPool indexer kernels
(`python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`, the commit in SGLANG_COMMIT), behind this
task's interface, in the lmsysorg/sglang:v0.5.19 image (Triton 3.7, FlashInfer 0.6).

It follows SGLang's `FlashIndexPool.forward` (python/sglang/srt/models/hunyuan_v4_flash.py) with text positions:
* the cache: 64-token pages; raw (normed) token keys in bf16, and one pooled FP8 key per group (after rope and a
  Hadamard rotation, power-of-two scale) at the slot of the group's first token;
* decode: `indexpool_decode_update` (normalize and store the new key, pool any group it completes), the whole
  step replayed from a CUDA graph per (batch, page-table width, padded group count), as SGLang runs decode;
* prefill: the normed keys stored, then `indexpool_pool_write` for the groups the chunk completes;
* `indexpool_query` (rope, Hadamard, FP8 queries; head weights folded with their scales), `indexpool_logits`
  (rows chunked to SGLang's 512 MB logits budget), and FlashInfer's `top_k` for the 511 best groups.
The only change from SGLang is what the interface needs: its own page allocator instead of SGLang's KV pool, and
the query's own group appended to the 511 (SGLang expands groups to token indices instead).
"""
import os
import sys
import weakref

import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy4_flash_indexpool as K  # noqa: E402

PAGE, DIM, HEADS, RATIO, BUDGET = 64, 128, 16, 4, 511
EPS = 1e-5
LOGITS_BUDGET = 512 << 20
SPARE = 8192 + 2 * PAGE        # slots reserved past a sequence's context when it is created


class _Pool:
    """Pages of 64 slots: raw bf16 keys [slots, 128] and the FP8 index cache [pages, 64 * 132] bytes."""

    def __init__(self, pages=1 << 15, device="cuda"):
        self.device = device
        self.raw = torch.zeros(pages * PAGE + 1, DIM, dtype=torch.bfloat16, device=device)
        self.index = torch.zeros(pages, PAGE * (DIM + 4), dtype=torch.uint8, device=device)
        self.free = list(range(pages - 1, -1, -1))
        self.grown = False

    def alloc(self, n):
        if len(self.free) < n:
            self._grow(max(n, self.index.shape[0]))
        return [self.free.pop() for _ in range(n)]

    def _grow(self, extra):
        self.grown = True
        old = self.index.shape[0]
        raw = torch.zeros((old + extra) * PAGE + 1, DIM, dtype=torch.bfloat16, device=self.device)
        raw[: old * PAGE] = self.raw[: old * PAGE]
        index = torch.zeros(old + extra, PAGE * (DIM + 4), dtype=torch.uint8, device=self.device)
        index[:old] = self.index
        self.raw, self.index = raw, index
        self.free.extend(range(old + extra - 1, old - 1, -1))


class _Seq:
    def __init__(self, pool, length, pages):
        self.length = length
        self.pages = pages                         # python list of page ids
        self.table = torch.tensor(pages, dtype=torch.int32, device="cuda")
        weakref.finalize(self, pool.free.extend, list(pages))

    def slots(self, t):
        """slot of logical token(s) t (a tensor)."""
        return self.table[t // PAGE].to(torch.int64) * PAGE + t % PAGE


class Indexer:
    def __init__(self, weights):
        w = weights
        self.wq = w["wq"].contiguous()
        self.wkh = torch.cat([w["wk"], w["wh"]]).contiguous()          # one GEMM for the raw key and head weights
        self.k_norm = w["k_norm"].contiguous()
        self.wv_t = w["wv"].t().contiguous()
        self.wg_t = w["wg"].t().contiguous()
        self.ape = w["ape"].contiguous()
        self.pool_norm = w["pool_norm"].float().contiguous()
        self.inv_freq = (1e7 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)).cuda()
        self.pool = _Pool()
        self.scratch = self.pool.alloc(1)[0]        # the page graph capture writes to
        self.graphs = {}
        self.graph_pool = torch.cuda.graph_pool_handle()

    def _norm(self, raw):
        h = raw.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
        return self.k_norm * h.to(torch.bfloat16)

    def _ensure(self, s, length):
        need = -(-length // PAGE)
        if need > len(s.pages):
            more = self.pool.alloc(need - len(s.pages) + SPARE // PAGE)
            s.pages += more
            s.table = torch.tensor(s.pages, dtype=torch.int32, device="cuda")
            weakref.finalize(s, self.pool.free.extend, list(more))

    def _pool_groups(self, s, g0, g1):
        if g1 <= g0:
            return
        g = torch.arange(g0, g1, device="cuda", dtype=torch.int64)
        members = s.slots(g[:, None] * RATIO + torch.arange(RATIO, device="cuda"))
        K.indexpool_pool_write(self.pool.raw, members, g * RATIO, members[:, 0], self.wv_t, self.wg_t, self.ape,
                               self.pool_norm, EPS, self.inv_freq, self.pool.index, PAGE)

    def new_sequence(self, token_keys):
        L = token_keys.shape[0]
        s = _Seq(self.pool, L, self.pool.alloc(-(-(L + SPARE) // PAGE)))
        self.pool.raw[s.slots(torch.arange(L, device="cuda"))] = token_keys
        self._pool_groups(s, 0, L // RATIO)
        return s

    def _decode_core(self, x, c, table, positions, rtb, num_groups):
        import flashinfer
        kh = F.linear(x, self.wkh)
        raw, hw = kh[:, :DIM], kh[:, DIM:]
        out_loc = table[rtb.long(), positions // PAGE].to(torch.int64) * PAGE + positions % PAGE
        K.indexpool_decode_update(raw, self.k_norm, EPS, out_loc, (positions + 1).to(torch.int32), table,
                                  self.pool.raw, self.wv_t, self.wg_t, self.ape, self.pool_norm, EPS, self.inv_freq,
                                  self.pool.index, PAGE)
        q_fp8, weights = K.indexpool_query(F.linear(c, self.wq), positions, hw, self.inv_freq, HEADS)
        logits = K.indexpool_logits(q_fp8, weights, table, rtb, positions, self.pool.index, PAGE, num_groups)
        _, idx = flashinfer.top_k(logits, BUDGET)
        return torch.cat((idx.to(torch.int64), (positions // RATIO)[:, None]), dim=1).to(torch.int32)

    def _capture(self, B, W, NG):
        g = {"x": torch.zeros(B, self.wkh.shape[1], dtype=torch.bfloat16, device="cuda"),
             "c": torch.zeros(B, self.wq.shape[1], dtype=torch.bfloat16, device="cuda"),
             "table": torch.full((B, W), self.scratch, dtype=torch.int32, device="cuda"),
             "pos": torch.zeros(B, dtype=torch.int64, device="cuda"),
             "rtb": torch.arange(B, dtype=torch.int32, device="cuda"), "sig": None}
        args = (g["x"], g["c"], g["table"], g["pos"], g["rtb"], NG)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):                       # compile and warm up on the scratch page
            self._decode_core(*args)
        torch.cuda.current_stream().wait_stream(side)
        g["graph"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g["graph"], pool=self.graph_pool):
            g["out"] = self._decode_core(*args)
        return g

    def _decode_graphed(self, seqs, x, c):
        if self.pool.grown:                                 # the cache moved: every graph points at the old one
            self.graphs.clear()
            self.pool.grown = False
        B = len(seqs)
        W = max(len(s.pages) for s in seqs)
        NG = triton.cdiv((max(s.length for s in seqs) + 1) // RATIO, 128) * 128
        for key in ((B, W, NG), (B, W, NG + 128)):          # and the next group count, before a step needs it
            if key not in self.graphs:
                self.graphs[key] = self._capture(*key)
        g = self.graphs[(B, W, NG)]
        sig = tuple((id(s), s.table.data_ptr()) for s in seqs)
        if g["sig"] != sig:
            g["table"].fill_(self.scratch)
            for b, s in enumerate(seqs):
                g["table"][b, : len(s.pages)] = s.table
            g["sig"] = sig
        g["x"].copy_(x)
        g["c"].copy_(c)
        g["pos"].copy_(torch.tensor([s.length for s in seqs], dtype=torch.int64), non_blocking=True)
        g["graph"].replay()
        for s in seqs:
            s.length += 1
        return g["out"].clone()

    @torch.no_grad()
    def __call__(self, seqs, x, c, new):
        N = x.shape[0]
        for s, n in zip(seqs, new):
            self._ensure(s, s.length + n)
        if all(n == 1 for n in new):
            return self._decode_graphed(seqs, x, c)
        kh = F.linear(x, self.wkh)
        raw, hw = kh[:, :DIM], kh[:, DIM:]
        for s, n in zip(seqs, new):
            self._ensure(s, s.length + n)
        width = max(len(s.pages) for s in seqs)
        table = torch.zeros(len(seqs), width, dtype=torch.int32, device="cuda")
        for b, s in enumerate(seqs):
            table[b, : len(s.pages)] = s.table
        lengths = torch.tensor([s.length for s in seqs], dtype=torch.int64, device="cuda")
        counts = torch.tensor(new, dtype=torch.int64, device="cuda")
        row_to_batch = torch.repeat_interleave(torch.arange(len(seqs), device="cuda"), counts, output_size=N)
        offsets = torch.cumsum(counts, 0) - counts
        positions = lengths[row_to_batch] + torch.arange(N, device="cuda") - offsets[row_to_batch]
        decode = all(n == 1 for n in new)
        if decode:
            out_loc = table[row_to_batch, positions // PAGE].to(torch.int64) * PAGE + positions % PAGE
            K.indexpool_decode_update(raw, self.k_norm, EPS, out_loc, (positions + 1).to(torch.int32), table,
                                      self.pool.raw, self.wv_t, self.wg_t, self.ape, self.pool_norm, EPS,
                                      self.inv_freq, self.pool.index, PAGE)
        else:
            keys = self._norm(raw)
            off = 0
            for s, n in zip(seqs, new):
                t = torch.arange(s.length, s.length + n, device="cuda")
                self.pool.raw[s.slots(t)] = keys[off:off + n]
                self._pool_groups(s, s.length // RATIO, (s.length + n) // RATIO)
                off += n
        for s, n in zip(seqs, new):
            s.length += n
        q_fp8, weights = K.indexpool_query(F.linear(c, self.wq), positions, hw, self.inv_freq, HEADS)
        if decode:
            num_groups = max(s.length for s in seqs) // RATIO
        else:
            num_groups = max((max(s.length for s in seqs) - 1) // RATIO, 1)
        num_groups = triton.cdiv(num_groups, 128) * 128
        rtb = row_to_batch.to(torch.int32).contiguous()
        chunk = N if decode else max(1, LOGITS_BUDGET // (4 * num_groups))
        import flashinfer
        picked = []
        for i in range(0, N, chunk):
            logits = K.indexpool_logits(q_fp8[i:i + chunk], weights[i:i + chunk], table, rtb[i:i + chunk],
                                        positions[i:i + chunk], self.pool.index, PAGE, num_groups)
            _, idx = flashinfer.top_k(logits, BUDGET)
            picked.append(idx)
        own = (positions // RATIO)[:, None]
        return torch.cat((torch.cat(picked).to(torch.int64), own), dim=1).to(torch.int32)
