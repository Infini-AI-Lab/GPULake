#!/bin/bash
# Native filmmaking harness (Codex): an OpenAI gpt-astra model makes a short live-action-style film by itself, with code
# (Blender, Python, ffmpeg) and no video model, rendering on a lovelace L40 through gpulake. Self-contained: playbook
# and skills (/harness), review tools and an independent Codex critic (`film`), and a finish gate.
#
#   new film:  film.sh STORY -n NAME [-s SECONDS] [-H HOURS] [-q MIN_SCORE] [-m MODEL] [-e EFFORT] [-r GATE_ROUNDS]
#              [-w WRAP_MIN]   (at start + HOURS the session is interrupted and gets WRAP_MIN minutes to deliver)
#              [-x h3]         add-on: MiniMax-H3 Ref2VA/FL2VA + FLUX from the GPU pool (film h3), required in the film
#              [-x photoreal]  add-on: photorealism required; film critic photoreal + look >= PHOTOREAL_MIN [-P N] (8),
#                              and the vfx critic (explosions, fire, damage, vehicles, people in vehicles, period) >= [-V N] (= -P)
#              [-O OBJECTS_MIN] film critic 'objects' and 'scale' bars (real things and size ratios; default = the
#                              critic bar -q, or -P with -x photoreal; not scored when the film shows none)
#              [-S STORY_MIN]  story bar (default 8): story-plan review + story/readability on screen
#              [-M MOTION_MIN] motion-critic bar (default 8)   [-D DISK_GB] /work budget (default 30)
#              [-L LIBRARY | -L none]  cast library mounted at /library (default: library/current when it exists)
#   casting:   film.sh BRIEF -n NAME -K cast [-H HOURS] [-q MIN]  -> runs/NAME/work/library/ (CAST.md playbook; a
#              BRIEF.required.json next to the brief lists the required ids); publish with publish_library.sh NAME
#   continue:  film.sh -n NAME -c        (resume an interrupted run where it stopped)
#   -> runs/NAME/work/{film.mp4, notes.md, review/}; runs/NAME/logs/agent*.jsonl; runs/NAME/critic-log/
# Defaults: gpt-6.3-astra, effort persistent, 15 s, 8 h, critic 7 (overall, faces), motion critic 8; cast: 12 h, 8.
# GPU: the gpulake instance "astra" (~/.gpulake/astra/coord.yaml): lovelace GPU 4, taken out of the H3 pool router
# (drain + park its server) before use. The sandbox sees no GPU; it submits render jobs with gpurun.
# Stop: docker stop film-NAME
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd); H=$HERE/harness
GPUCTL="$HOME/gpulake/.venv/bin/gpuctl -c $HOME/.gpulake/astra/coord.yaml"
IMG=${FILM_IMAGE:-astra-native:latest}
STORY=""
if [ $# -gt 0 ] && [ "${1:0:1}" != "-" ]; then STORY=$1; shift; fi
NAME=film-$(date +%m%d-%H%M); SECS=15; HOURS=""; MIN=""; MODEL=gpt-6.3-astra; EFFORT=persistent; ROUNDS=8; WRAP=45; CONT=""; ADDONS=""
MODE=film; MMIN=8; DISK=""; LIB=""; PMIN=8; SMIN=8; OMIN=""; VMIN=""
while getopts "n:s:H:q:m:e:r:w:x:K:M:D:L:P:S:V:O:c" o; do case $o in x) ADDONS="$ADDONS $OPTARG";; n) NAME=$OPTARG;; s) SECS=$OPTARG;; H) HOURS=$OPTARG;; q) MIN=$OPTARG;; w) WRAP=$OPTARG;;
  m) MODEL=$OPTARG;; e) EFFORT=$OPTARG;; r) ROUNDS=$OPTARG;; K) MODE=$OPTARG;; M) MMIN=$OPTARG;; D) DISK=$OPTARG;; L) LIB=$OPTARG;; P) PMIN=$OPTARG;; S) SMIN=$OPTARG;; V) VMIN=$OPTARG;; O) OMIN=$OPTARG;; c) CONT=1;; esac; done
case $MODE in film) : ${HOURS:=8} ${MIN:=7} ${DISK:=30};; cast) : ${HOURS:=12} ${MIN:=8} ${DISK:=25};; *) echo "-K film|cast"; exit 1;; esac
# the cast library: films (and casting runs, as the version to improve) get the current one read-only at /library
[ -z "$LIB" ] && [ -e $HERE/library/current ] && LIB=$(readlink -f $HERE/library/current)
[ "$LIB" = none ] && LIB=""
[ -z "$LIB" ] || [ -f "$LIB/manifest.json" ] || { echo "library $LIB has no manifest.json"; exit 1; }
RUN=$HERE/runs/$NAME; C=film-$NAME
mkdir -p $RUN/work $RUN/codex-home $RUN/logs
$GPUCTL status > /dev/null 2>&1 || { echo "the gpulake instance 'astra' is not running (start: cd ~/gpulake && .venv/bin/gpu-coordinatord -c ~/.gpulake/astra/coord.yaml)"; exit 1; }

if [ -n "$CONT" ]; then
  TID=$(cat $RUN/work/.film/thread 2>/dev/null || true)
  # a first session writes .film/thread only when its turn ends: take the id from its log if it was cut short
  [ -n "$TID" ] || TID=$(grep -m1 -h -o '"thread.started","thread_id":"[^"]*"' $RUN/logs/agent.jsonl 2>/dev/null | sed 's/.*"thread_id":"//; s/"$//')
  [ -n "$TID" ] && echo "$TID" > $RUN/work/.film/thread
  [ -n "$TID" ] || { echo "no thread to resume in $RUN"; exit 1; }
  N=$(ls $RUN/logs/agent*.jsonl | wc -l); LOG=agent-c$N
  PROMPT="Your session was interrupted (nothing you did). Continue exactly where you left off, following AGENTS.md: check which render jobs finished (gpurun status) and what is in /work, then go on. Work autonomously until film gate --check reports it complete; do not ask questions."
  [ -n "${FILM_NOTE:-}" ] && PROMPT="$PROMPT

Note from the operator: $FILM_NOTE"
  [ "$(docker inspect -f '{{.State.Running}}' $C 2>/dev/null)" = true ] || docker start $C > /dev/null
  ENVS=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' $C)
  SECS=$(echo "$ENVS" | sed -n 's/^FILM_SECONDS=//p'); HOURS=$(echo "$ENVS" | sed -n 's/^FILM_HOURS=//p')
  MODE=$(echo "$ENVS" | sed -n 's/^FILM_MODE=//p'); MODE=${MODE:-film}; MMIN=$(echo "$ENVS" | sed -n 's/^FILM_MOTION_MIN=//p')
  LIB=$(echo "$ENVS" | sed -n 's/^FILM_LIBRARY=//p'); [ "$LIB" = none ] && LIB=""
  MIN=$(echo "$ENVS" | sed -n 's/^FILM_MIN_SCORE=//p'); MODEL=$(sed -n 's/^model = "\(.*\)"/\1/p' $RUN/codex-home/config.toml | head -1)
  EFFORT=$(sed -n 's/^model_reasoning_effort = "\(.*\)"/\1/p' $RUN/codex-home/config.toml | head -1)
else
  [ -n "$STORY" ] || { echo "usage: film.sh STORY -n NAME [-s SECONDS] [-H HOURS] | film.sh -n NAME -c"; exit 1; }
  docker inspect $C > /dev/null 2>&1 && { echo "sandbox $C exists; use -c or another -n"; exit 1; }
  if [ -f "$STORY" ]; then cp "$STORY" $RUN/work/story.md; else printf '%s\n' "$STORY" > $RUN/work/story.md; fi
  TID=""; LOG=agent
  if [ $MODE = cast ]; then
    REQ="${STORY%.md}.required.json"; [ -f "$REQ" ] && { mkdir -p $RUN/work/.film; cp "$REQ" $RUN/work/.film/required.json; }
    PROMPT="You are the casting, character and animation lead. Your playbook is AGENTS.md (in your instructions, also at /harness/AGENTS.md) and the casting brief is /work/story.md. Build the library in /work/library following the playbook.${LIB:+ The previous version of the library is in /library (read-only): start from it and improve it.} You have $HOURS hours. Work autonomously until film gate --check reports it complete; do not ask questions."
  else
  PROMPT="You are the filmmaker. Your playbook is AGENTS.md (in your instructions, also at /harness/AGENTS.md) and the story is /work/story.md. Make the film: /work/film.mp4 ($SECS seconds) and /work/notes.md, following the playbook. You have $HOURS hours: a first complete film.mp4 by about 40% of that, then improve it.${ADDONS:+ This film has the add-ons:$ADDONS (see their sections in AGENTS.md and their skills); use them as asked there.}${LIB:+ The cast and motion library is in /library: use it as AGENTS.md asks.} Work autonomously until film gate --check reports it complete; do not ask questions."
  fi
  # harness snapshot for this run, read-only: playbook (+ the gpulake block), skills, tools, models
  SNAP=$HERE/snapshots/$NAME
  [ -d $SNAP ] && chmod -R u+w $SNAP; rm -rf $SNAP; mkdir -p $HERE/snapshots; cp -r $H $SNAP
  rm -f $SNAP/*.pre-* $SNAP/bin/*.pre-*
  if [ $MODE = cast ]; then cp $H/CAST.md $SNAP/AGENTS.md; elif [ -n "$LIB" ]; then cat $H/library.md >> $SNAP/AGENTS.md; fi
  rm -f $SNAP/CAST.md $SNAP/library.md
  H3ENV=""
  for x in $ADDONS; do
    [ -d $H/addons/$x ] || { echo "unknown add-on $x"; exit 1; }
    if [ $MODE = cast ] && [ -f $H/addons/$x/CAST.md ]; then cat $H/addons/$x/CAST.md >> $SNAP/AGENTS.md
    else cat $H/addons/$x/AGENTS.md >> $SNAP/AGENTS.md; fi
    [ -d $H/addons/$x/skills ] && cp -r $H/addons/$x/skills/* $SNAP/skills/
    [ $x = h3 ] && H3ENV="$H3ENV -e FILM_H3_URL=http://10.100.0.1:8870"
    [ $x = photoreal ] && H3ENV="$H3ENV -e FILM_PHOTOREAL_MIN=$PMIN -e FILM_VFX_MIN=${VMIN:-$PMIN}"; [ $x = photoreal ] && OMIN=${OMIN:-$PMIN}
  done
  rm -rf $SNAP/addons
  { echo; cat $HOME/gpulake/integrations/codex/AGENTS.md; } >> $SNAP/AGENTS.md
  chmod -R a-w $SNAP
  # the run's Codex home: login copy, config (model, effort, web search, gpulake MCP), the gpulake skill
  install -m 600 $HOME/.codex/auth.json $RUN/codex-home/auth.json
  mkdir -p $RUN/codex-home/skills/gpulake
  cp $HOME/gpulake/integrations/skill/gpulake/SKILL.md $RUN/codex-home/skills/gpulake/SKILL.md
  cp $HOME/gpulake/docs/AGENT_GUIDE.md $RUN/codex-home/skills/gpulake/guide.md
  URL=$($GPUCTL docker-args --user zhuominc --agent $NAME --container $C | grep -o -- '--env-file [^ ]*' | cut -d' ' -f2 | xargs grep -h '^GPULAKE_URL=' | cut -d= -f2-)
  cat > $RUN/codex-home/config.toml <<CFG
model = "$MODEL"
model_reasoning_effort = "$EFFORT"
web_search = "live"
check_for_update_on_startup = false
sandbox_mode = "danger-full-access"
approval_policy = "never"

[mcp_servers.gpu]
url = "$URL/mcp"
bearer_token_env_var = "GPULAKE_TOKEN"
startup_timeout_sec = 20
tool_timeout_sec = 360
CFG
  SKM=""
  for d in $SNAP/skills/*/; do s=$(basename $d); mkdir -p $RUN/codex-home/skills/$s; SKM="$SKM -v $SNAP/skills/$s:/home/agent/.codex/skills/$s:ro"; done
  touch $RUN/codex-home/AGENTS.md
  docker run -d --init $($GPUCTL docker-args --user zhuominc --agent $NAME --container $C) \
    --cpus ${FILM_CPUS:-8} --memory 64g --pids-limit 4096 --cap-drop ALL --security-opt no-new-privileges \
    -v $RUN/work:/work -v $RUN/codex-home:/home/agent/.codex -v $SNAP:/harness:ro \
    -v $SNAP/AGENTS.md:/home/agent/.codex/AGENTS.md:ro $SKM ${LIB:+-v $LIB:/library:ro} \
    -e CODEX_HOME=/home/agent/.codex -e FILM_SECONDS=$SECS -e FILM_HOURS=$HOURS -e FILM_MIN_SCORE=$MIN -e FILM_WRAP_MIN=$WRAP -e FILM_RUN=$NAME $H3ENV \
    -e FILM_MODE=$MODE -e FILM_MOTION_MIN=$MMIN -e FILM_STORY_MIN=$SMIN -e FILM_OBJECTS_MIN=${OMIN:-$MIN} -e FILM_DISK_GB=$DISK -e FILM_LIBRARY=${LIB:-none} \
    -e FILM_CRITIC_MODEL=$MODEL $IMG sleep infinity > /dev/null
  # gpurun reads URL and token from this file (Codex hides *TOKEN* variables from its shell)
  docker exec $C bash -c 'mkdir -p ~/.config/gpulake && umask 077 && printf "GPULAKE_URL=%s\nGPULAKE_TOKEN=%s\n" "$GPULAKE_URL" "$GPULAKE_TOKEN" > ~/.config/gpulake/env'
fi
mkdir -p $RUN/work/.film; printf '%s' "$PROMPT" > $RUN/work/.film/prompt-$LOG.md
cat > $RUN/logs/$LOG.sh <<LAUNCH
docker exec $C bash /harness/inner.sh $LOG "$TID" $ROUNDS > $RUN/logs/$LOG.jsonl 2> $RUN/logs/$LOG.err
echo "exit \$?" > $RUN/logs/$LOG.exit
docker exec $C bash -lc 'gpurun release --all' > /dev/null 2>&1
LAUNCH
nohup bash $RUN/logs/$LOG.sh > /dev/null 2>&1 &
pgrep -f "astra-native/harness/host.py $RUN " > /dev/null || nohup python3 $H/host.py $RUN $C >> $RUN/logs/host.log 2>&1 &
echo "$C: $LOG started ($MODE, $MODEL, effort $EFFORT, ${SECS}s, ${HOURS}h, critic >= $MIN, motion >= $MMIN, library ${LIB:-none}) -> $RUN"
