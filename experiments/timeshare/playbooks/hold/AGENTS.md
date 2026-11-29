## GPUs (gpulake)

This sandbox has no GPUs. Follow the `gpulake` skill ($CODEX_HOME/skills/gpulake/SKILL.md): at the
start, request one GPU lease for your whole session (`gpurun request 1 1 -p "<task>" -w 3600
--retry-denied`), run every GPU command on it with `gpurun <lease> -- <cmd>`, and release it with
`gpurun release <lease>` when the task is done. Your command tool has a timeout: give the request a long
enough one, or poll with `gpurun wait <lease> -t 300`.
