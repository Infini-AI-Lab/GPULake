"""Calibration (not shipped): how far implementations at other precisions select from the exact reference. Sets
harness.RECALL_MIN / RECALL_MEAN: a precision the task allows (FP8 e4m3 with one scale per 128-vector, optionally
after a Hadamard rotation, as SGLang and vLLM serve it) must pass with margin; coarser shortcuts must fail.

    python3 calib_recall.py LAYER.safetensors [OUT.json]       # on a GPU, in the task image

For contexts of 8K, 32K and 128K tokens it draws queries (decode: the last slot; prefill: 256 slots spread over a
4K chunk) and computes every variant's selection from the same rope'd queries and group keys.
"""
import json
import math
import sys

import torch

sys.path.insert(0, "/opt/hy4idx")
from hy4idx import spec, workload  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
w, inp = spec.load_layer(sys.argv[1])
inputs = workload.Inputs(inp, 1009)


def hadamard(n=128, device="cuda"):
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h / math.sqrt(n)


H = hadamard()


def quant(x, fmt, per="vector", pow2=False):
    """Fake-quantize the last dim (128) of x (fp32) to `fmt`, one scale per vector (or per tensor)."""
    mx = {"e4m3": 448.0, "e5m2": 57344.0, "e2m1": 6.0}[fmt]
    amax = x.abs().amax(-1, keepdim=True) if per == "vector" else x.abs().amax().reshape(1)
    scale = amax.clamp_min(1e-4) / mx
    if pow2:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    y = (x / scale).clamp(-mx, mx)
    if fmt == "e2m1":                         # FP4: values {0, .5, 1, 1.5, 2, 3, 4, 6}
        grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=x.device)
        idx = (y.abs()[..., None] - grid).abs().argmin(-1)
        y = grid[idx] * y.sign()
    else:
        y = y.to(torch.float8_e4m3fn if fmt == "e4m3" else torch.float8_e5m2).float()
    return y * scale


def select(qf, kf, hw, own, heads=None):
    s = torch.relu(torch.matmul(qf, kf.t()))
    if heads is not None:
        s, hw = s[:, :heads], hw[:, :heads]
    sc = torch.matmul(hw.unsqueeze(1), s).squeeze(1)
    G = kf.shape[0]
    sc = sc.masked_fill(torch.arange(G, device=sc.device)[None] >= own[:, None], float("-inf"))
    return torch.cat((sc.topk(spec.GROUPS_SELECTED - 1, -1).indices, own[:, None]), -1)


VARIANTS = {
    "exact (fp32 scores of the bf16 values)": lambda q, k: (q, k),
    "bf16-rounded dot products": "bf16dot",
    "FP8 e4m3, scale per vector": lambda q, k: (quant(q, "e4m3"), quant(k, "e4m3")),
    "FP8 e4m3 after Hadamard, pow2 scale per vector (SGLang)": lambda q, k: (quant(q @ H, "e4m3", pow2=True),
                                                                             quant(k @ H, "e4m3", pow2=True)),
    "FP8 e4m3, one scale per tensor": lambda q, k: (quant(q, "e4m3", per="tensor"), quant(k, "e4m3", per="tensor")),
    "FP8 e5m2, scale per vector": lambda q, k: (quant(q, "e5m2"), quant(k, "e5m2")),
    "FP4 e2m1 after Hadamard, scale per vector": lambda q, k: (quant(q @ H, "e2m1"), quant(k @ H, "e2m1")),
    "15 of 16 heads": "heads15",
    "keys from bf16 pooling (no fp32)": "bf16pool",
}

out = {}
for L in (8192, 32768, 131072):
    for kind in ("decode", "prefill"):
        n = 1 if kind == "decode" else 4096
        tk = inputs.context(w, L, 17 + L)
        x, c = inputs.draw(n, 23 + L)
        tk_all = torch.cat((tk, spec.token_keys(w, x)))
        rows = torch.arange(n, device="cuda") if n == 1 else torch.linspace(0, n - 1, 256, device="cuda").long()
        slots = rows + L
        keys = spec.group_keys(w, tk_all[: (tk_all.shape[0] // 4) * 4])
        ref, kth, _ = spec.reference(w, tk_all, x[rows], c[rows], slots, keys_all=keys)
        q = spec.queries(w, c[rows], slots).float()
        hw = spec.head_weights(w, x[rows])
        own = slots // 4
        for name, f in VARIANTS.items():
            sels = []
            for i in range(0, len(rows), 32):
                qi, hwi, owni = q[i:i + 32], hw[i:i + 32], own[i:i + 32]
                if f == "bf16dot":
                    s = torch.relu(torch.matmul(qi.bfloat16(), keys.t()).float())
                    sc = torch.matmul(hwi.unsqueeze(1), s).squeeze(1)
                    sc = sc.masked_fill(torch.arange(keys.shape[0], device="cuda")[None] >= owni[:, None], float("-inf"))
                    sels.append(torch.cat((sc.topk(511, -1).indices, owni[:, None]), -1))
                elif f == "heads15":
                    sels.append(select(qi, keys.float(), hwi, owni, heads=15))
                elif f == "bf16pool":
                    g = tk_all[: (tk_all.shape[0] // 4) * 4].view(-1, 4, 128)
                    v = g @ w["wv"].t().bfloat16()
                    a = (g @ w["wg"].t().bfloat16() + w["ape"].bfloat16()).softmax(1)
                    p = (v * a).sum(1)
                    kb = spec.rope(spec.rmsnorm(p.float(), w["pool_norm"]).bfloat16(),
                                   torch.arange(p.shape[0], device="cuda") * 4)
                    sels.append(select(qi, kb.float(), hwi, owni))
                else:
                    qf, kf = f(qi, keys.float())
                    sels.append(select(qf, kf, hwi, owni))
            r = spec.recall(torch.cat(sels), ref)
            key = f"{kind} L={L}"
            out.setdefault(name, {})[key] = {"min": round(float(r.min()), 4), "mean": round(float(r.mean()), 5),
                                             "p1": round(float(r.quantile(0.01)), 4) if len(r) > 1 else None}
        print(f"done {kind} L={L}", flush=True)
for name, d in out.items():
    print(f"{name:58s} " + "  ".join(f"{k}: min {v['min']:.3f} mean {v['mean']:.4f}" for k, v in d.items()))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
