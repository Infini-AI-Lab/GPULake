#!/bin/bash
# OpenCode filmmaking harness: the astra-native harness (same playbook, skills, add-ons, `film` tools, critic prompts and
# finish gate, from ~/astra-native/harness) with OpenCode as the agent CLI and the model from OpenRouter (or OpenCode Go)
# instead of Codex + gpt-astra. The blind critic is a separate OpenCode session with its own config (no playbook).
#
#   new film:  film-oc.sh STORY -n NAME [-s SECONDS] [-H HOURS] [-q MIN_SCORE] [-m PROVIDER/MODEL] [-e VARIANT]
#              [-C CRITIC_PROVIDER/MODEL] [-r GATE_ROUNDS] [-w WRAP_MIN] [-x h3] [-x photoreal] [-P N] [-V N] [-O N]
#              [-S STORY_MIN] [-M MOTION_MIN] [-D DISK_GB] [-L LIBRARY | -L none]      (as film.sh)
#   continue:  film-oc.sh -n NAME -c
#   -> runs/NAME/work/{film.mp4, notes.md, review/}; runs/NAME/logs/agent*.jsonl; runs/NAME/critic-log/
# Defaults: openrouter/deepseek/deepseek-v4.1-flash-1214 (text + image input), variant high, critic = the same model.
# Keys: OpenRouter from ~/.openrouter_api_key (or FILM_OPENROUTER_KEY_FILE); OpenCode Go from the host's
# ~/.local/share/opencode/auth.json (`opencode auth login`), copied into the run when present. Keys are passed as files
# (mode 600), never on a command line or in the sandbox environment.
# GPU: the gpulake instance "astra" (~/.gpulake/astra/coord.yaml); add idle GPUs to its pool before a run.
# Stop: docker stop film-NAME
set -eu
OC=$(cd "$(dirname "$0")" && pwd); H=$HOME/astra-native/harness
GPUCTL="$HOME/gpulake/.venv/bin/gpuctl -c $HOME/.gpulake/astra/coord.yaml"
IMG=${FILM_IMAGE:-astra-oc:latest}
KEYFILE=${FILM_OPENROUTER_KEY_FILE:-$HOME/.openrouter_api_key}
STORY=""
if [ $# -gt 0 ] && [ "${1:0:1}" != "-" ]; then STORY=$1; shift; fi
NAME=oc-$(date +%m%d-%H%M); SECS=15; HOURS=""; MIN=""; MODEL=openrouter/deepseek/deepseek-v4.1-flash-1214; EFFORT=high
CMODEL=""; ROUNDS=8; WRAP=45; CONT=""; ADDONS=""; MODE=film; MMIN=8; DISK=""; LIB=""; PMIN=8; SMIN=8; OMIN=""; VMIN=""
while getopts "n:s:H:q:m:e:C:r:w:x:M:D:L:P:S:V:O:c" o; do case $o in x) ADDONS="$ADDONS $OPTARG";; n) NAME=$OPTARG;;
  s) SECS=$OPTARG;; H) HOURS=$OPTARG;; q) MIN=$OPTARG;; w) WRAP=$OPTARG;; m) MODEL=$OPTARG;; e) EFFORT=$OPTARG;;
  C) CMODEL=$OPTARG;; r) ROUNDS=$OPTARG;; M) MMIN=$OPTARG;; D) DISK=$OPTARG;; L) LIB=$OPTARG;; P) PMIN=$OPTARG;;
  S) SMIN=$OPTARG;; V) VMIN=$OPTARG;; O) OMIN=$OPTARG;; c) CONT=1;; *) exit 1;; esac; done
: ${HOURS:=8} ${MIN:=7} ${DISK:=30} ${CMODEL:=$MODEL}
[ "$LIB" = none ] && LIB=""
[ -z "$LIB" ] || [ -f "$LIB/manifest.json" ] || { echo "library $LIB has no manifest.json"; exit 1; }
RUN=${FILM_RUN_DIR:-$OC/runs/$NAME}; C=film-$NAME   # director shows put their runs under the show (FILM_RUN_DIR)
mkdir -p $RUN/work $RUN/oc/config/opencode $RUN/oc/critic-config/opencode $RUN/oc/data/opencode $RUN/oc/state $RUN/logs
gl_up() { for t in 1 2 3 4; do timeout 90 $GPUCTL status > /dev/null 2>&1 && return 0; sleep 20; done; return 1; }
gl_up || { echo "the gpulake instance 'astra' is not running (start: cd ~/gpulake && .venv/bin/gpu-coordinatord -c ~/.gpulake/astra/coord.yaml)"; exit 1; }

if [ -n "$CONT" ]; then
  SID=$(head -1 $RUN/work/.film/session 2>/dev/null || true)
  [ -n "$SID" ] || SID=$(grep -m1 -h -o '"sessionID":"ses_[^"]*"' $RUN/logs/agent.jsonl 2>/dev/null | head -1 | cut -d'"' -f4)
  [ -n "$SID" ] || { echo "no session to resume in $RUN"; exit 1; }
  echo "$SID" > $RUN/work/.film/session
  N=$(ls $RUN/logs/agent*.jsonl | wc -l); LOG=agent-c$N
  PROMPT="Your session was interrupted (nothing you did). Continue exactly where you left off, following AGENTS.md: check which render jobs finished (gpurun status) and what is in /work, then go on. Work autonomously until film gate --check reports it complete; do not ask questions."
  [ -n "${FILM_NOTE:-}" ] && PROMPT="$PROMPT

Note from the operator: $FILM_NOTE"
  [ "$(docker inspect -f '{{.State.Running}}' $C 2>/dev/null)" = true ] || docker start $C > /dev/null
  ENVS=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $C)
  SECS=$(echo "$ENVS" | sed -n 's/^FILM_SECONDS=//p'); HOURS=$(echo "$ENVS" | sed -n 's/^FILM_HOURS=//p')
  MIN=$(echo "$ENVS" | sed -n 's/^FILM_MIN_SCORE=//p'); MMIN=$(echo "$ENVS" | sed -n 's/^FILM_MOTION_MIN=//p')
  MODEL=$(echo "$ENVS" | sed -n 's/^FILM_MODEL=//p'); EFFORT=$(echo "$ENVS" | sed -n 's/^FILM_VARIANT=//p')
  LIB=$(echo "$ENVS" | sed -n 's/^FILM_LIBRARY=//p'); [ "$LIB" = none ] && LIB=""
else
  [ -n "$STORY" ] || { echo "usage: film-oc.sh STORY -n NAME [-s SECONDS] [-H HOURS] | film-oc.sh -n NAME -c"; exit 1; }
  docker inspect $C > /dev/null 2>&1 && { echo "sandbox $C exists; use -c or another -n"; exit 1; }
  if [ -f "$STORY" ]; then cp "$STORY" $RUN/work/story.md; else printf '%s\n' "$STORY" > $RUN/work/story.md; fi
  # long films: the orchestrator seeds the work dir (cast sheets, bible, handoff, script) before the start
  [ -n "${FILM_SEED_DIR:-}" ] && cp -a "$FILM_SEED_DIR"/. $RUN/work/
  SID=""; LOG=agent
  [ -n "${FILM_PROMPT:-}" ] && PROMPT="$FILM_PROMPT" || PROMPT="You are the filmmaker. Your playbook is AGENTS.md (in your instructions, also at /harness/AGENTS.md) and the story is /work/story.md. Make the film: /work/film.mp4 ($SECS seconds) and /work/notes.md, following the playbook. You have $HOURS hours: a first complete film.mp4 by about 40% of that, then improve it.${ADDONS:+ This film has the add-ons:$ADDONS (see their sections in AGENTS.md and their skills); use them as asked there.}${LIB:+ The cast and motion library is in /library: use it as AGENTS.md asks.} Look at images with your read tool (it shows you the picture). Work autonomously until film gate --check reports it complete; do not ask questions."

  # harness snapshot for this run, read-only: playbook (+ add-ons + the gpulake block), skills, tools, models, the loop
  SNAP=$OC/snapshots/$NAME
  [ -d $SNAP ] && chmod -R u+w $SNAP; rm -rf $SNAP; mkdir -p $OC/snapshots; cp -r $H $SNAP
  rm -f $SNAP/*.pre-* $SNAP/bin/*.pre-* $SNAP/CAST.md; rm -rf $SNAP/bin/__pycache__
  if [ -n "$LIB" ]; then cat $H/library.md >> $SNAP/AGENTS.md; fi; rm -f $SNAP/library.md
  H3ENV=""
  for x in $ADDONS; do
    [ -d $H/addons/$x ] || { echo "unknown add-on $x"; exit 1; }
    cat $H/addons/$x/AGENTS.md >> $SNAP/AGENTS.md
    [ -d $H/addons/$x/skills ] && cp -r $H/addons/$x/skills/* $SNAP/skills/
    [ $x = h3 ] && H3ENV="$H3ENV -e FILM_H3_URL=http://10.100.0.1:8870 -e FILM_PLATE_GATE=${FILM_PLATE_GATE:-1} -e FILM_SHOT_GATE=${FILM_SHOT_GATE:-1}"
    [ $x = photoreal ] && H3ENV="$H3ENV -e FILM_PHOTOREAL_MIN=$PMIN -e FILM_VFX_MIN=${VMIN:-$PMIN}"; [ $x = photoreal ] && OMIN=${OMIN:-$PMIN}
  done
  rm -rf $SNAP/addons
  { echo; sed 's#(\$CODEX_HOME/skills/gpulake/SKILL.md; full guide in guide.md next to it)#(~/.config/opencode/skills/gpulake/SKILL.md; full guide in guide.md next to it)#' \
      $HOME/gpulake/integrations/codex/AGENTS.md; } >> $SNAP/AGENTS.md
  mkdir -p $SNAP/skills/gpulake
  cp $HOME/gpulake/integrations/skill/gpulake/SKILL.md $SNAP/skills/gpulake/SKILL.md
  cp $HOME/gpulake/docs/AGENT_GUIDE.md $SNAP/skills/gpulake/guide.md
  # OpenCode's image viewer is its read tool
  grep -rl 'view_image' $SNAP/AGENTS.md $SNAP/skills | xargs -r sed -i 's/`view_image`/the `read` tool/g; s/view_image/the read tool/g'
  cat >> $SNAP/AGENTS.md <<'EOF'

## Working in OpenCode
- `film critic` is slow here: a story or motion review takes 2-6 minutes and a full film review up to 15 minutes. It is
  not stuck while its process lives: never kill, stop or restart a critic; start it in the background and do other work
  (renders, plates, notes) while it runs, then read its result.
- No heavy compute on this sandbox's CPUs (the hard rule at the top of AGENTS.md): Blender, models, simulations and
  long number-crunching run on GPUs (gpurun jobs, film speech, film stems, film h3). A watchdog stops CPU hogs, and
  film gate reports each one.
- Review each new cut once per focus. Do not re-run a critic on an unchanged file or an unchanged story plan: the scores
  only move with the work.
EOF
  cp $OC/inner-oc.sh $SNAP/inner.sh
  chmod -R a-w $SNAP

  # keys, as files only the agent user can read
  if [ -f "$KEYFILE" ]; then install -m 600 "$KEYFILE" $RUN/oc/openrouter.key; else : > $RUN/oc/openrouter.key; chmod 600 $RUN/oc/openrouter.key; fi
  [ -f $HOME/.local/share/opencode/auth.json ] && install -m 600 $HOME/.local/share/opencode/auth.json $RUN/oc/data/opencode/auth.json
  URL=$($GPUCTL docker-args --user zhuominc --agent $NAME --container $C | grep -o -- '--env-file [^ ]*' | cut -d' ' -f2 | xargs grep -h '^GPULAKE_URL=' | cut -d= -f2-)
  python3 $OC/oc_config.py --model "$MODEL" --critic-model "$CMODEL" --gpulake-url "$URL" \
    --out $RUN/oc/config/opencode/opencode.json --critic-out $RUN/oc/critic-config/opencode/opencode.json
  docker run -d --init $($GPUCTL docker-args --user zhuominc --agent $NAME --container $C) \
    --cpus ${FILM_CPUS:-4} --memory 64g --pids-limit 4096 --cap-drop ALL --security-opt no-new-privileges \
    -v $RUN/work:/work ${FILM_EXTRA_MOUNTS:-} -v $OC/cuda-cache:/cuda-cache -v $SNAP:/harness:ro ${LIB:+-v $LIB:/library:ro} \
    -v $RUN/oc/config:/home/agent/.config -v $RUN/oc/critic-config:/home/agent/.critic-config \
    -v $RUN/oc/data:/home/agent/.local/share -v $RUN/oc/state:/home/agent/.local/state \
    -v $SNAP/AGENTS.md:/home/agent/.config/opencode/AGENTS.md:ro -v $SNAP/skills:/home/agent/.config/opencode/skills:ro \
    -v $RUN/oc/openrouter.key:/home/agent/.keys/openrouter.key:ro \
    -e FILM_AGENT=opencode -e FILM_MODEL=$MODEL -e FILM_VARIANT=$EFFORT -e FILM_CRITIC_MODEL=$CMODEL \
    -e OPENCODE_ENABLE_EXA=1 -e OPENCODE_DISABLE_AUTOUPDATE=1 -e OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS=1200000 \
    -e OPENCODE_DISABLE_EXTERNAL_SKILLS=1 -e OPENCODE_DISABLE_CLAUDE_CODE=1 \
    -e FILM_SECONDS=$SECS -e FILM_HOURS=$HOURS -e FILM_MIN_SCORE=$MIN -e FILM_WRAP_MIN=$WRAP -e FILM_RUN=$NAME $H3ENV \
    -e FILM_MODE=${FILM_MODE:-film} -e FILM_MEDIA_URL=${FILM_MEDIA_URL:-http://10.100.0.1:8890} -e FILM_DIALOGUE=${FILM_DIALOGUE:-0} -e FILM_H3_MAX_PENDING=${FILM_H3_MAX_PENDING:-0} \
    -e FILM_MAX_MBPS=${FILM_MAX_MBPS:-20} -e FILM_MAX_REDOS=${FILM_MAX_REDOS:-6} $(for kv in ${FILM_EXTRA_ENV:-}; do printf -- '-e %s ' "$kv"; done) -e FILM_MOTION_MIN=$MMIN -e FILM_STORY_MIN=$SMIN -e FILM_OBJECTS_MIN=${OMIN:-$MIN} -e FILM_DISK_GB=$DISK \
    -e FILM_LIBRARY=${LIB:-none} $IMG sleep infinity > /dev/null
  # gpurun reads URL and token from this file
  docker exec $C bash -c 'mkdir -p ~/.config/gpulake && umask 077 && printf "GPULAKE_URL=%s\nGPULAKE_TOKEN=%s\n" "$GPULAKE_URL" "$GPULAKE_TOKEN" > ~/.config/gpulake/env'
fi
mkdir -p $RUN/work/.film; printf '%s' "$PROMPT" > $RUN/work/.film/prompt-$LOG.md
cat > $RUN/logs/$LOG.sh <<LAUNCH
docker exec $C bash /harness/inner.sh $LOG "$SID" $ROUNDS > $RUN/logs/$LOG.jsonl 2> $RUN/logs/$LOG.err
echo "exit \$?" > $RUN/logs/$LOG.exit
docker exec $C bash -lc 'gpurun release --all' > /dev/null 2>&1
LAUNCH
nohup bash $RUN/logs/$LOG.sh > /dev/null 2>&1 &
pgrep -f "astra-native/harness/host.py $RUN " > /dev/null || FILM_LAUNCHER=$OC/film-oc.sh nohup python3 $H/host.py $RUN $C >> $RUN/logs/host.log 2>&1 &
echo "$C: $LOG started (OpenCode, $MODEL, variant $EFFORT, critic $CMODEL, ${SECS}s, ${HOURS}h, critic >= $MIN, motion >= $MMIN, library ${LIB:-none}) -> $RUN"
