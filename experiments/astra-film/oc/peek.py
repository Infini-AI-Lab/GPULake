#!/usr/bin/env python3
"""peek.py RUN [N]: event counts, spend and the last N actions of an astra-oc run (all agent*.jsonl logs)."""
import json, sys, glob, os, collections
run = sys.argv[1] if "/" in sys.argv[1] else os.path.expanduser(f"~/astra-oc/runs/{sys.argv[1]}")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
c = collections.Counter(); cost = 0.0; last = []
for f in sorted(glob.glob(os.path.join(run, "logs", "agent*.jsonl")), key=os.path.getmtime):
    for l in open(f):
        try: d = json.loads(l)
        except Exception: continue
        t = d.get("type"); p = d.get("part") or {}; c[t] += 1
        if t == "step_finish": cost += p.get("cost") or 0
        elif t == "tool_use": last.append(f"TOOL {p.get('tool')} {json.dumps((p.get('state') or {}).get('input'))[:150]}")
        elif t == "text": last.append("TEXT " + p.get("text", "")[:240].replace("\n", " "))
        elif t == "error": last.append("ERROR " + json.dumps(d.get("error"))[:240])
        elif t == "harness": last.append("HARNESS " + json.dumps(d)[:200])
print(dict(c), "spend $%.3f" % cost)
print("\n".join(last[-n:]))
