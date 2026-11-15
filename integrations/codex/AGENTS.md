## GPUs (gpucoord)

This sandbox has no GPUs; it shares GPUs with other agents through the `gpucoord` skill
($CODEX_HOME/skills/gpucoord/SKILL.md; full guide in guide.md next to it). Hold a GPU only
while something runs on it:

- Do CPU work (edits, builds, `nvcc`, CPU checks) without any GPU. Compile for the GPU that
  `gpurun gpus` reports (e.g. `nvcc -arch=sm_90`), never `-arch=native` (no GPU here: it silently builds
  for a default architecture); submit the built binary, not a script that compiles and runs.
- Run each GPU step as a short job and keep working meanwhile:
  `J=$(gpurun submit -q -g 1 -t 3m -p "<purpose>" -- <cmd>)` → `gpurun job $J --wait 600` → `gpurun logs $J`
  (`last` also names your newest job: `gpurun job last --wait 600`). Nothing else to do meanwhile? One call:
  `gpurun submit -g 1 -t 3m --wait-end 900 -- <cmd>` waits, prints the end of the output, and exits with
  the job's exit code.
  (or the `gpu_submit` / `gpu_logs` MCP tools). `-t` is an honest time limit: `3m`, `90s`, `1h`.
- Copy the candidate to its own directory before submitting; the job reads files when it starts.
- Put several measurements in one job.
- Waiting: one blocking `--wait` call, not a loop of sleeps and status checks. A queued or starting job's
  `waiting_for` says why (requests ahead of yours, a GPU busy with another user's work, a rented machine
  booting).
- Run what you can on the CPU first (imports, model construction, tiny shapes): most failed GPU jobs in
  measured runs were Python errors a CPU run would have shown.
- Your limit on jobs in flight is in `gpurun status`; when a submit is denied for it, add
  `--retry-denied -w 1800` and it is queued as soon as your running job ends.
- Need a GPU interactively (server, debugger)? `gpurun request` / `gpurun <lease> -- <cmd>` /
  `gpurun release <lease>` as soon as you are done.
- Keep files, venvs, caches and weights under the mounted workspace; plain jobs only see that. After
  editing installed libraries or `pip install` outside it, add `--snapshot`.
- Your command tool returns long commands to the background: run `gpurun job <J> --wait 600` with a
  long enough timeout / yield time (e.g. 600000 ms) so the one call covers the wait, rather than sleeping and
  polling (exit 124 = still queued or running).
- Before finishing a task, run `gpurun status` and release anything still open.

