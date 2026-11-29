#!/usr/bin/env python3
"""Fetch the MoE block of some decoder layers of tencent/Hy4-flash-FP8 at a pinned revision, without the rest of
the 287 GB checkpoint: each tensor's bytes are read from its safetensors shard with HTTP range requests, and every
layer is written to its own safetensors file (names relative to the layer's `mlp.`, plus the layer's
`post_attention_layernorm.weight`, the norm that produces the block's input).

    fetch_layers.py OUT_DIR LAYER [LAYER ...]
"""
import json
import os
import struct
import sys
import time
import urllib.request

REPO = "tencent/Hy4-flash-FP8"
REV = "8ae0de2741c06143d5f6132f980c52cc46abf287"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
CHUNK = 64 << 20


def get(url, lo=None, hi=None, tries=6):
    for i in range(tries):
        try:
            h = {"Range": f"bytes={lo}-{hi}"} if lo is not None else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read()
        except Exception as e:   # transient network errors: retry with backoff
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} for {url.rsplit('/', 1)[-1]} [{lo}-{hi}]: {e}", flush=True)
            time.sleep(5 * (i + 1))


def header(shard, cache={}):
    if shard not in cache:
        n = struct.unpack("<Q", get(BASE + shard, 0, 7))[0]
        cache[shard] = (8 + n, json.loads(get(BASE + shard, 8, 8 + n - 1)))
    return cache[shard]


def fetch_layer(out_dir, layer, index):
    pre = f"model.layers.{layer}."
    names = sorted(k for k in index if k.startswith(pre + "mlp.")) + [pre + "post_attention_layernorm.weight"]
    if not any(".experts." in k for k in names):
        raise SystemExit(f"layer {layer} has no routed experts (a dense layer)")
    out = os.path.join(out_dir, f"layer{layer:02d}.safetensors")
    meta, blobs, off = {}, [], 0
    for k in names:
        start, hdr = header(index[k])
        t = hdr[k]
        a, b = t["data_offsets"]
        rel = k[len(pre):]
        rel = rel[len("mlp."):] if rel.startswith("mlp.") else rel
        meta[rel] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [off, off + b - a]}
        blobs.append((index[k], start + a, start + b))
        off += b - a
    meta["__metadata__"] = {"source": f"{REPO}@{REV}", "layer": str(layer)}
    h = json.dumps(meta, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    tmp = out + ".part"
    t0 = time.time()
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for shard, a, b in blobs:
            for lo in range(a, b, CHUNK):
                f.write(get(BASE + shard, lo, min(lo + CHUNK, b) - 1))
    if os.path.getsize(tmp) != 8 + len(h) + off:
        raise SystemExit(f"layer {layer}: size mismatch")
    os.replace(tmp, out)
    print(f"layer {layer}: {len(names)} tensors, {off / 1e9:.2f} GB in {time.time() - t0:.0f}s -> {out}", flush=True)


def main():
    out_dir, layers = sys.argv[1], [int(x) for x in sys.argv[2:]]
    os.makedirs(out_dir, exist_ok=True)
    index = json.loads(get(BASE + "model.safetensors.index.json"))["weight_map"]
    for layer in layers:
        fetch_layer(out_dir, layer, index)


if __name__ == "__main__":
    main()
