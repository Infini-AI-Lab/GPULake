## GPUs (gpucoord)

This sandbox has no GPUs. For anything that needs a GPU, follow the `gpucoord` skill
($CODEX_HOME/skills/gpucoord/SKILL.md; full guide in guide.md next to it).

- Lease GPUs: `gpurun request <gpus> <hours> -p "<purpose>" -w 300`. Exit 0 granted, 3 queued, 4 denied.
- Run on them: `gpurun <lease> -- <cmd>`. You can also use the `gpu_*` MCP tools.
- Release them as soon as you are done: `gpurun release <lease>`.
- Do CPU work (edits, installs, builds) before requesting.
- Your command tool has a timeout. If it kills a foreground `gpurun`, the job is stopped too. For
  anything longer than about a minute, give the command a long enough timeout, or use
  `gpurun --detach <lease> -- <cmd>` and poll with `gpurun logs --tail 50 <job>`.
- Keep files, venvs, caches and weights under the mounted workspace; plain jobs only see that. After
  editing installed libraries or `pip install` outside it, run jobs with `gpurun --snapshot …`.
- Before finishing a task, run `gpurun status` and `gpurun release --all` if anything is still open.
