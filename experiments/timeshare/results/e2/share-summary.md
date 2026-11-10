8 trials (claude-code, codex), 1 GPU (GPU 2), 5.8 min from first agent start to last verification; up to 8 agents at once
GPU: lease held 67%, running jobs 65%, held but idle 2%, SM util while leased 8% (active in 14% of samples)

| task | agent | reward | session | GPU jobs (submitted / on leases) | GPU job time | lease held | queue wait mean / max |
|---|---|---|---|---|---|---|---|
| cuda-linear-recurrence | claude-code | 1.0 | 4.7 min | 5 (5 / 0) | 53 s | 53 s | 18 / 54 s |
| cuda-radix-partition | claude-code | 1.0 | 1.7 min | 3 (3 / 0) | 35 s | 35 s | 8 / 15 s |
| cuda-topk-indices | claude-code | 1.0 | 0.6 min | 1 (1 / 0) | 10 s | 10 s | 0 / 0 s |
| cuda-warp-scan-segmented | claude-code | 1.0 | 0.4 min | 1 (1 / 0) | 3 s | 3 s | 0 / 0 s |
| cuda-blockwise-softmax | codex | 1.0 | 1.9 min | 2 (2 / 0) | 4 s | 5 s | 20 / 22 s |
| cuda-fp8-cast-pack | codex | 1.0 | 2.9 min | 4 (4 / 0) | 15 s | 15 s | 14 / 23 s |
| cuda-histogram-atomics | codex | 1.0 | 2.9 min | 4 (4 / 0) | 6 s | 6 s | 13 / 20 s |
| cuda-relu2-aggregation | codex | 1.0 | 5.5 min | 6 (6 / 0), 1 cancelled | 38 s | 38 s | 9 / 23 s |
