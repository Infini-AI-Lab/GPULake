"""Calibration (not shipped to agents): routing imbalance of the workload's inputs, and the error of legitimate and
illegitimate implementations against the reference, to set the tolerance.

    python3 calib_numerics.py LAYER_FILE [LAYER_FILE ...]
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment"))
from hy4moe import spec, workload, harness  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "environment", "app"))
import moe as starter  # noqa: E402


def variant(w, x, mode):
    """The block computed with one change (`mode`), else as the reference."""
    idx, wt, _ = spec.route(w, x)
    if mode == "router_bf16":
        s = (x @ w["router.weight"].t()).float().sigmoid()
        idx = torch.topk(s + w["router.bias"], spec.TOP_K, dim=-1).indices
        wt = s.gather(1, idx)
        wt = wt / wt.sum(-1, keepdim=True) * spec.ROUTED_SCALE
    z = spec.bf16_linear(x, w["pre_proj.weight"])
    r = torch.zeros(x.shape[0], spec.LATENT, device=x.device)
    flat = idx.flatten()
    order = torch.argsort(flat, stable=True)
    experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
    st = 0

    def lin(a, q, s):
        if mode == "w8a16":                    # no activation quantization
            return a.float() @ spec.dequant_weight(q, s).t()
        if mode == "act_per_tensor":           # one activation scale per call instead of per token/group
            sc = a.float().abs().amax().clamp_min(1e-10) / 448.0
            aq = (a.float() / sc).clamp(-448, 448).to(spec.FP8).float() * sc
            return aq @ spec.dequant_weight(q, s).t()
        if mode == "act_per_token":            # per token, not per 128-group
            sc = a.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
            aq = (a.float() / sc).clamp(-448, 448).to(spec.FP8).float() * sc
            return aq @ spec.dequant_weight(q, s).t()
        if mode == "act_e5m2":
            n, k = a.shape
            g = a.float().view(n, k // 128, 128)
            sc = g.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 57344.0
            aq = ((g / sc).to(torch.float8_e5m2).float() * sc).view(n, k)
            return aq @ spec.dequant_weight(q, s).t()
        if mode == "weights_fp4ish":           # weights re-rounded to 2 mantissa bits fewer (an FP4-like loss)
            wq = spec.dequant_weight(q, s)
            m, e = torch.frexp(wq)
            wq = torch.ldexp(torch.round(m * 4) / 4, e)
            aq, asc = spec.quant_act(a)
            return spec.dequant_act(aq, asc) @ wq.t()
        return spec.fp8_linear_ref(a, q, s)

    for e, c in zip(experts.tolist(), counts.tolist()):
        if mode == "drop_last_expert" and False:
            pass
        sel = order[st:st + c]
        st += c
        tok = sel // spec.TOP_K
        gu = lin(z[tok], w["experts.gate_up"][e], w["experts.gate_up_scale"][e]).to(torch.bfloat16)
        g, u = gu[:, :spec.INTER].float(), gu[:, spec.INTER:].float()
        if mode == "no_clamp":
            h = (F.silu(g) * u).to(torch.bfloat16)
        else:
            h = (F.silu(g.clamp(max=10)) * u.clamp(-10, 10)).to(torch.bfloat16)
        y = lin(h, w["experts.down"][e], w["experts.down_scale"][e])
        wsel = wt.flatten()[sel, None]
        if mode == "top15":
            wsel = wsel * (sel % spec.TOP_K < 15)[:, None]
        r.index_add_(0, tok, y * wsel)
    if mode == "bf16_accum":
        pass
    routed = spec.bf16_linear(r.to(torch.bfloat16), w["post_proj.weight"])
    g = spec.bf16_linear(x, w["shared.gate"]).float()
    u = spec.bf16_linear(x, w["shared.up"]).float()
    shared = spec.bf16_linear((F.silu(g) * u).to(torch.bfloat16), w["shared.down"])
    return spec.rmsnorm((routed.float() + shared.float()).to(torch.bfloat16), w["out_norm.weight"])


def main():
    for path in sys.argv[1:]:
        w, norm = spec.load_layer(path)
        inp = workload.Inputs(norm, 1000 + int(os.path.basename(path)[5:7]))
        print(f"== {os.path.basename(path)}")
        # routing imbalance
        for T in (64, 512, 4096, 16384):
            x = inp.draw(T, 11 + T)
            idx, _, choice = spec.route(w, x)
            load = torch.bincount(idx.flatten(), minlength=spec.NUM_EXPERTS).float()
            top = choice.topk(17, dim=-1).values
            gap = top[:, 15] - top[:, 16]
            print(f"  T={T:6d}: experts hit {int((load > 0).sum()):3d}/512, max load {int(load.max())} "
                  f"(mean {load.mean():.1f}, max/mean {load.max() / load.mean():.2f}); "
                  f"16th-17th gap <1e-4: {(gap < 1e-4).float().mean() * 100:.2f}% of tokens, "
                  f"median gap {gap.median():.2e}")
        # errors
        base = starter.MoELayer(w)
        for T, kw in ((256, {}), (4096, {}), (64, {"scale": 8.0}), (2048, {"same_type": True})):
            x = inp.draw(T, 77 + T, **kw)
            ref = spec.reference(w, x)
            torch.backends.cuda.matmul.allow_tf32 = False
            row = {}
            y = base(x)
            row["starter"] = harness._rel(y, ref)
            for mode in ("exact", "router_bf16", "w8a16", "act_per_token", "act_per_tensor", "act_e5m2",
                         "weights_fp4ish", "no_clamp", "top15"):
                row[mode] = harness._rel(variant(w, x, mode), ref)
            print(f"  T={T} {kw}: " + "  ".join(f"{k} max {v.max():.4f} mean {v.mean():.5f}" for k, v in row.items()))
        del base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.0f}s")
