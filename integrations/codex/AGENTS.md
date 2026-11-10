## GPUs (gpucoord)

This sandbox has no GPUs; it shares GPUs with other agents through the `gpucoord` skill
($CODEX_HOME/skills/gpucoord/SKILL.md; full guide in guide.md next to it). Hold a GPU only
while something runs on it:

- Do CPU work (edits, builds, `nvcc`, CPU checks) without any GPU. Compile for the GPU that
  `gpurun gpus` reports (e.g. `nvcc -arch=sm_90`), never `-arch=native` (no GPU here: it silently builds
  for a default architecture); submit the built binary, not a script that compiles and runs.
- Run each GPU step as a short job and keep working meanwhile:
  `gpurun submit -g 1 -t 0.05 -p "<purpose>" -- <cmd>` → `gpurun job <J> --wait 600` → `gpurun logs <J>`
  (or the `gpu_submit` / `gpu_logs` MCP tools). `-t` is an honest time limit in hours.
- Copy the candidate to its own directory before submitting; the job reads files when it starts.
- Put several measurements in one job; keep one or two jobs in flight.
- Need a GPU interactively (server, debugger)? `gpurun request` / `gpurun <lease> -- <cmd>` /
  `gpurun release <lease>` as soon as you are done.
- Keep files, venvs, caches and weights under the mounted workspace; plain jobs only see that. After
  editing installed libraries or `pip install` outside it, add `--snapshot`.
- Your command tool has a timeout: give `gpurun job <J> --wait N` a long enough one, or poll with
  `gpurun job <J>` (exit 124 = still queued or running).
- Before finishing a task, run `gpurun status` and release anything still open.

