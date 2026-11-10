All 8 agents:

| | share | hold |
|---|---|---|
| agents compared | 8 | 8 |
| solved (reward 1.0) | 8 | 7 |
| all agent sessions done after | 5.6 min | 45.0 min |
| mean agent session | 2.6 min | 10.8 min |
| longest session | 5.5 min | 45.0 min |
| mean wait for first GPU | 5 s | 550 s |
| max wait for first GPU | 18 s | 2952 s |
| GPU time held by agents' leases | 165 s | 905 s |
| GPU time agents' jobs ran | 164 s | 269 s |
| held but idle (share of held) | 0% | 70% |

Excluding cuda-radix-partition (in the hold run, another user's job took the GPU while it was queued):

| | share | hold |
|---|---|---|
| agents compared | 7 | 7 |
| solved (reward 1.0) | 7 | 7 |
| all agent sessions done after | 5.6 min | 16.1 min |
| mean agent session | 2.7 min | 5.9 min |
| longest session | 5.5 min | 16.1 min |
| mean wait for first GPU | 4 s | 207 s |
| max wait for first GPU | 18 s | 498 s |
| GPU time held by agents' leases | 130 s | 905 s |
| GPU time agents' jobs ran | 129 s | 269 s |
| held but idle (share of held) | 0% | 70% |
