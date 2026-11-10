## GPUs (gpucoord)

This sandbox has no GPUs. Use the `gpucoord` skill: at the start, request one GPU lease for your whole
session (`gpurun request 1 1 -p "<task>" -w 3600 --retry-denied`), run every GPU command on it with
`gpurun <lease> -- <cmd>`, and release it with `gpurun release <lease>` when the task is done. Your Bash
tool can wait up to an hour: give the request command a long enough timeout.
