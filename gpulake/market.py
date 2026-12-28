"""GPU types: matching what a lease asks for against the names providers use, and what is on offer.

The same card has many names: "RTX 5090" (Vast.ai), "NVIDIA GeForce RTX 5090" (RunPod, nvidia-smi), "RTX-5090"
(Daytona). A lease may ask for one type or for several in order of preference ("RTX 5090,RTX 4090"), each a model
name (or a part of one) or a compute capability ("8.9", "sm_89").

An offer (one GPU type a backend may rent or has) is a dict:
  gpu_type       the provider's name of the type (what a lease's gpu_type may name)
  available      True: machines were on offer a moment ago; False: none; None: the provider does not say
  usd_per_hour   the cheapest matching machine's price now (all its GPUs), None: unknown
  usd_typical    the median price of the matching machines (marketplaces)
  count          matching machines on offer (marketplaces)
  once_usd       a one-time charge of the cheapest one (Vast.ai hosts: $ per TB downloaded)
  vram_gb, compute_capability, note
"""
from __future__ import annotations

import re

# type (normalised name) -> memory GB, compute capability: for providers that do not say
CARDS = {
    "t4": (16, "7.5"), "rtx3060": (12, "8.6"), "rtx3090": (24, "8.6"), "a10": (24, "8.6"), "a10g": (24, "8.6"),
    "a40": (48, "8.6"), "rtxa5000": (24, "8.6"), "rtxa6000": (48, "8.6"), "l4": (24, "8.9"), "l40": (48, "8.9"),
    "l40s": (48, "8.9"), "rtx4080": (16, "8.9"), "rtx4090": (24, "8.9"), "rtx5000ada": (32, "8.9"),
    "rtx6000ada": (48, "8.9"), "rtx5080": (16, "12.0"), "rtx5090": (32, "12.0"), "rtxpro4000": (24, "12.0"),
    "rtxpro4500": (32, "12.0"), "rtxpro5000": (48, "12.0"), "rtxpro6000": (96, "12.0"), "a100": (None, "8.0"),
    "a10040gb": (40, "8.0"), "a10080gb": (80, "8.0"), "h100": (80, "9.0"), "h200": (141, "9.0"),
    "b200": (180, "10.0"),
}
_CC = re.compile(r"^(?:sm_?)?(\d{1,2})\.?(\d)$")


def norm(name) -> str:
    """'NVIDIA GeForce RTX 5090' and 'RTX-5090' -> 'rtx5090'"""
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower().replace("nvidia", "").replace("geforce", ""))


def card(name) -> tuple:
    """(memory GB, compute capability) of a type as far as known, by the longest name in CARDS it starts with"""
    n = norm(name)
    k = max((k for k in CARDS if n.startswith(k)), key=len, default=None)
    return CARDS[k] if k else (None, "")


def wanted(v) -> list[str]:
    """a lease's gpu_type (a name, 'A,B', or a list of names) as a list, in order of preference"""
    if not v:
        return []
    out = []
    for x in (v if isinstance(v, (list, tuple)) else [v]):
        out += [t.strip() for t in str(x).split(",") if t.strip()]
    return list(dict.fromkeys(out))


def _cc_of(want: str) -> str | None:
    """'8.9' / 'sm_89' -> '8.9' (a bare number such as '4090' or '89' is a name)"""
    w = want.strip().lower()
    m = _CC.match(w) if ("." in w or w.startswith("sm")) else None
    return f"{m.group(1)}.{m.group(2)}" if m else None


def matches(want: str, name, cc: str = "") -> bool:
    c = _cc_of(want)
    if c:
        return c == (cc or card(name)[1])
    w = norm(want)
    return bool(w) and w in norm(name)


def choose(types, want) -> list[str]:
    """the backend's types that a lease's gpu_type means, in the lease's order of preference; an exact name wins over
    a part of one ('L40' is the L40 where there is one, not the L40S). No preference: all of them, in their order"""
    ws = wanted(want)
    if not ws:
        return list(types)
    out = []
    for w in ws:
        exact = [t for t in types if norm(t) == norm(w)]
        out += [t for t in (exact or [t for t in types if matches(w, t)]) if t not in out]
    return out


def ram_need(min_ram_gb, vram_gb) -> float:
    """the host memory a machine needs. min_ram_gb: a number, or {card memory GB: host GB}: a server that keeps in
    host memory what does not fit on the card needs more of it with a small card ({24: 96}: cards up to 24 GB need
    96 GB; larger ones: no limit)"""
    if isinstance(min_ram_gb, dict):
        return max((float(r) for v, r in min_ram_gb.items() if vram_gb is not None and float(vram_gb) <= float(v) + .9),
                   default=0.0)
    return float(min_ram_gb or 0)


def label(types) -> str:
    """how a GPU slot that is not rented yet is called"""
    types = [str(t) for t in types]
    return " or ".join(types) if len(types) < 3 else f"{types[0]} or {len(types) - 1} other types"
