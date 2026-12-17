# astra-oc: the astra-native film harness on OpenCode

Same harness as `~/astra-native` (playbook `AGENTS.md`, skills, add-ons `h3` / `photoreal`, the `film` tools, blind
critics and finish gate are read from `~/astra-native/harness` into a per-run snapshot), with OpenCode 1.19.6 as the
agent CLI and the model from OpenRouter (or OpenCode Go) instead of Codex + gpt-astra.

    film-oc.sh STORY -n NAME [-s 15] [-H 6] [-m openrouter/deepseek/deepseek-v4.1-flash-1214] [-e high] [-C CRITIC_MODEL] \
               [-x h3] [-x photoreal] [-L none] ...        # same options as film.sh
    film-oc.sh -n NAME -c                                    # resume

| Piece | Codex harness | This harness |
|---|---|---|
| image | astra-native:latest | astra-oc:latest (+ opencode-ai 1.19.6) |
| loop | harness/inner.sh (`codex exec`, thread id) | inner-oc.sh (`opencode run --format json`, session id) |
| playbook / skills | ~/.codex/AGENTS.md, ~/.codex/skills | ~/.config/opencode/AGENTS.md, ~/.config/opencode/skills |
| image viewer | view_image | read (wording rewritten in the snapshot; `film` hints via FILM_AGENT=opencode) |
| web | web_search live | websearch (OPENCODE_ENABLE_EXA=1) + webfetch, and `film refs` |
| GPU | gpulake MCP + gpurun | the same (remote MCP with {env:GPULAKE_TOKEN}) |
| critic | separate Codex home | separate OpenCode config home (~/.critic-config, `critic` agent, no playbook, no web) |
| limits | Codex usage limit -> pause | 402/429 -> pause and probe; 401/403 (bad key) -> stop with a message |

Keys: `~/.openrouter_api_key` (or FILM_OPENROUTER_KEY_FILE) is copied into runs/NAME/oc/openrouter.key (600) and read by
OpenCode through `{file:...}`; OpenCode Go: the host's ~/.local/share/opencode/auth.json is copied when it exists.
Models with image input are declared in oc_config.py (VISION).
GPUs: add idle GPUs to the gpulake instance "astra" first (`gpuctl -c ~/.gpulake/astra/coord.yaml pool add N`).
Shared-code changes for this (backups *.pre-oc): harness/bin/film (FILM_AGENT, viewer wording, _run_critic_opencode),
harness/host.py (FILM_LAUNCHER for the disk-guard resume).
