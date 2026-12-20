# astra-film: agents that make films on GPUs scheduled by gpulake

An experiment that uses gpulake as the GPU layer for long-running creative agents. A coding agent (Codex + gpt-astra,
or OpenCode + an OpenRouter model) writes, shoots, reviews and edits a short or long film in a Docker sandbox. Every
heavy job leaves the sandbox: Blender renders and encodes run as `gpurun` jobs, H3 video and FLUX images run on a GPU
pool, and audio models run on a GPU service. The sandbox CPUs belong to a shared cluster, so heavy work on them is
blocked.

| Path | What it is |
|---|---|
| `native/harness/` | the playbook (`AGENTS.md`), skills, add-ons (`h3`, `photoreal`, `show`, `segment`, `edit`), the `film` tools (review, critics, finish gate, H3/FLUX client, speech, voice, edit assembler), and the host-side companion `host.py` (resume, disk guard, CPU watchdog) |
| `native/Dockerfile`, `native/image/` | the Codex sandbox image (Blender 4.5 locked to GPU by the startup module `zz_gpu_only.py`). gpulake's SSH backend also uses it for jobs |
| `native/stories/` | film briefs used in the runs |
| `oc/film-oc.sh`, `oc/inner-oc.sh`, `oc/oc_config.py` | the same harness on OpenCode (launcher, agent loop, model config) |
| `oc/long.py` | long films: a showrunner plans the film, segment crews make it in parallel, an editor cuts it together and asks for remakes (`--dialogue` for speaking characters) |
| `native/harness/studio/`, `oc/studio_run.py` | the studio: a scheduler (`studio.py`) that runs a film as stages (development, book, storyboard, shoot, review) with one OpenCode session per task (director, set, plate, key, shoot, pick), must-fix physics and cause-and-effect scans, and a blind final critic. Design notes and run results: `oc/DESIGN-studio.md` |
| `oc/director.py`, `oc/DESIGN-director.md` | an earlier design: one director running segments as subagents |
| `oc/media/` | astra-media, a GPU service for the audio models: whisper, htdemucs, ECAPA / WavLM speaker embeddings, Seed-VC, MeanVC2 |
| `oc/blender/` | the Blender GPU-only startup module and its CPU-refusal test |

## How the pieces use gpulake
- The launchers give each sandbox a gpulake token for the `astra` instance. The agent uses `gpurun submit` (or the MCP
  tool) for Blender renders, simulations and the final encode, which runs `film assemble` with NVENC on an L40
  through the SSH backend. Job containers are capped at 4 CPUs (`runner.extra_args`, `docker_args`).
- `respect_foreign: true`: the pool only takes idle GPUs.

## Dialogue and the voice gate (`film voice`)
Each speaking character has a reference voice in `bible/voices/<id>.wav`, made from an H3 take of them alone
(`film voice ref`). Every take and segment cut is checked against these references (`film voice check`). The score is
the mean of the ECAPA and WavLM cosine similarities to the reference. It was calibrated on 6 H3 takes with 3
characters:

| Case | Score | Rule |
|---|---|---|
| A character's own lines in one file | 0.40-0.70 | pass at 0.36 or more |
| The same voices pitched ±4 semitones | 0.28 or less | all caught |
| The same voices pitched ±2 semitones | 0.13-0.44 | 15 of 18 caught |
| A line against its own reference vs the closest other character's | own ahead by 0.12 or more on all 22 lines | own must lead by 0.05 or more |

`film voice fix` converts the lines that fail to the reference voice with Seed-VC. Their timing stays exactly the same,
so lip sync is kept, and the rest of the sound and the picture are left untouched. On a test take pitched +4
semitones, it raised the scores from 0.19 and 0.14 to 0.70 and 0.73, with all lines still transcribed. The segment
gate needs a passing check of the current cut. The plan gate needs a reference voice for every speaking character,
with no two scoring above 0.40 against each other.

## Not included
- Model weights:
  - OpenCV Zoo `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` go in
    `native/harness/models/`.
  - astra-media needs `models/MeanVC2` (ASLP-lab) and `models/seed-vc` (Plachtaa; add an empty
    `modules/__init__.py`). Its Dockerfile lists every source and license.
- Runs, logs, the asset library, and keys. The OpenRouter key is read from a file at run time and never put on a
  command line or in the environment.

The scripts assume they live at `~/astra-native` and `~/astra-oc`, as on the machine they ran on.
