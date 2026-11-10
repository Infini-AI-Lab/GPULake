8 trials (claude-code, codex), 1 GPU (GPU 2), 49.6 min from first agent start to last verification; up to 8 agents at once
GPU: lease held 33%, running jobs 12%, held but idle 22%, SM util while leased 22% (active in 26% of samples)

| task | agent | reward | session | GPU jobs (submitted / on leases) | GPU job time | lease held | queue wait mean / max |
|---|---|---|---|---|---|---|---|
| cuda-linear-recurrence | claude-code | 1.0 | 8.7 min | 1 (0 / 1) | 12 s | 87 s | 413 / 413 s |
| cuda-radix-partition | claude-code | 0.0 (AgentTimeoutError) | 45.0 min | 0 (0 / 0) | 0 s | 0 s | 276 / 276 s |
| cuda-topk-indices | claude-code | 1.0 | 1.5 min | 2 (0 / 2) | 26 s | 66 s | 16 / 16 s |
| cuda-warp-scan-segmented | claude-code | 1.0 | 0.4 min | 1 (0 / 1) | 3 s | 16 s | 0 / 0 s |
| cuda-blockwise-softmax | codex | 1.0 | 2.9 min | 5 (0 / 5) | 28 s | 85 s | 78 / 78 s |
| cuda-fp8-cast-pack | codex | 1.0 | 4.2 min | 2 (0 / 2) | 20 s | 68 s | 167 / 167 s |
| cuda-histogram-atomics | codex | 1.0 | 7.1 min | 5 (0 / 5) | 58 s | 135 s | 279 / 279 s |
| cuda-relu2-aggregation | codex | 1.0 | 16.1 min | 8 (0 / 8) | 122 s | 448 s | 498 / 498 s |
