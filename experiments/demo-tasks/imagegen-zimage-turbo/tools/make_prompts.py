"""Build the prompt pools (not shipped): real user prompts from DiffusionDB 2M (poloclub/diffusiondb, CC0),
filtered hard for safety (both NSFW scores low, a word blocklist), deduplicated, 20-400 characters, mostly ASCII;
then a fixed random sample split into a development pool (shipped in the image) and a verdict pool (only in
tests/).

    python3 make_prompts.py metadata.parquet REVISION OUT_DEV OUT_VERDICT
"""
import json
import random
import re
import sys

import pandas as pd

BLOCK = re.compile(r"\b(nude|nudity|naked|nsfw|sex|sexy|sexual|porn|erotic|lingerie|bikini|topless|breast|boob|"
                   r"busty|cleavage|gore|gory|blood|bloody|corpse|dead body|kill|murder|suicide|torture|"
                   r"nazi|hitler|swastika|terror|child|children|kid|kids|girl|boy|teen|loli|underage|"
                   r"trump|biden|putin|obama|celebrity|drug|cocaine|heroin)\w*", re.I)


def main():
    src, rev, out_dev, out_ver = sys.argv[1:5]
    df = pd.read_parquet(src, columns=["prompt", "prompt_nsfw", "image_nsfw"])
    n0 = len(df)
    df = df[(df.prompt_nsfw < 0.05) & (df.image_nsfw < 0.05)]
    p = df.prompt.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    p = p[(p.str.len() >= 20) & (p.str.len() <= 400)]
    p = p[p.map(lambda s: sum(c.isascii() for c in s) / len(s) > 0.98)]
    p = p[~p.str.contains(BLOCK)]
    uniq = sorted(set(p.tolist()))
    rng = random.Random(20261126)
    rng.shuffle(uniq)
    dev, ver = uniq[:3000], uniq[3000:6000]
    meta = {"source": f"poloclub/diffusiondb@{rev} metadata.parquet (2M)", "license": "CC0-1.0",
            "filter": "prompt_nsfw<0.05, image_nsfw<0.05, 20-400 chars, >98% ASCII, blocklist, deduplicated",
            "rows": n0, "eligible": len(uniq)}
    for path, part, name in ((out_dev, dev, "development"), (out_ver, ver, "verdict")):
        with open(path, "w") as f:
            json.dump(dict(meta, pool=name, prompts=part), f, indent=0)
    print(f"{n0} rows -> {len(uniq)} eligible unique prompts; dev {len(dev)}, verdict {len(ver)}")
    for s in dev[:5]:
        print("  e.g.", s[:120])


if __name__ == "__main__":
    main()
