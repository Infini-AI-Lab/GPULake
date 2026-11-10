## GPUs (gpucoord)

This sandbox has no GPUs. For anything that needs a GPU, use the `gpucoord` skill: lease GPUs with
`gpurun request`, run GPU commands with `gpurun <lease> -- <cmd>` (or the `mcp__gpu__*` tools), and
release them with `gpurun release <lease>` as soon as you are done.

- Do CPU work (edits, installs, builds) before requesting.
- Use `--detach` for anything longer than a minute, or start long waits with `run_in_background`.
- Keep files, venvs, caches and weights under the mounted workspace; plain jobs only see that. After
  editing installed libraries or `pip install` outside it, run jobs with `gpurun --snapshot …`.
- Before finishing a task, run `gpurun status` and release anything still open.

Full guide: ~/.claude/skills/gpucoord/guide.md
