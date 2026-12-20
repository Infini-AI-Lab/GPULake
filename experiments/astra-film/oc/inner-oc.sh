#!/bin/bash
# Inside the film sandbox (OpenCode version of astra-native's inner.sh): run (or resume) the filmmaker's OpenCode session
# until the deadline (start + FILM_HOURS), then the finish gate: while `film gate --check` is not complete, resume the
# same session with what is missing. At the deadline the session is interrupted and resumed with a wrap-up order
# (FILM_WRAP_MIN minutes to deliver what it has). The deadline follows /work/.film/start live.
# When the provider refuses for credits, quota or rate limits (402/429), the loop releases the GPUs, probes every
# FILM_LIMIT_PROBE_S seconds (default 900) until the model answers, moves the start by the time lost and resumes with a
# note. A rejected key (401/403) ends the run: it needs a new key, not waiting.
# All JSON events go to stdout.   inner.sh LOG SESSION_ID ROUNDS
set -u
LOG=$1; SID=$2; ROUNDS=$3
WRAP=${FILM_WRAP_MIN:-45}
PROBE_S=${FILM_LIMIT_PROBE_S:-900}
OCR="opencode run --format json --dir /work -m ${FILM_MODEL} ${FILM_VARIANT:+--variant $FILM_VARIANT}"
mkdir -p /work/.film; [ -f /work/.film/start ] || date +%s > /work/.film/start
deadline() { python3 -c "print(int($(cat /work/.film/start) + float('${FILM_HOURS:-8}') * 3600))"; }
left() { echo $(( $(deadline) - $(date +%s) )); }
ev() { echo "{\"type\":\"harness\",$1}"; }
NOTE=""
LAST=/tmp/last-$LOG.jsonl

hit_limit() { grep '"type":"error"' "$LAST" 2>/dev/null | grep -q -i -E '"statusCode":(402|429)|insufficient credits|rate limit|quota|usage limit'; }
bad_key() { grep '"type":"error"' "$LAST" 2>/dev/null | grep -q -E '"statusCode":(401|403)'; }

wait_limit() {
  local t0=$(date +%s) msg
  msg=$(grep -h '"type":"error"' "$LAST" | tail -1 | jq -r '.error.data.message // .error.name // "limit"' 2>/dev/null)
  ev "\"paused\":\"provider limit\",\"detail\":\"${msg//\"/}\""
  bash -lc 'gpurun release --all' > /dev/null 2>&1
  while :; do
    sleep $PROBE_S
    out=$(cd /tmp && timeout 300 opencode run --format json -m "$FILM_MODEL" "Reply with the single word OK." 2>&1 < /dev/null)
    echo "$out" | grep -q '"type":"error"' || { echo "$out" | grep -q -w OK && break; }
  done
  local lost=$(( $(date +%s) - t0 ))
  echo $(( $(cat /work/.film/start) + lost )) > /work/.film/start
  local dl=$(date -d @$(deadline) '+%b %d %H:%M %Z')
  ev "\"resumed\":\"model answers again\",\"lost_s\":$lost"
  NOTE="Your session was paused for $((lost / 60)) minutes because the model provider's limit was reached (nothing you
did; your work on disk is intact, but GPU leases were released). The clock was moved: your deadline is now $dl. Check
which jobs finished (gpurun status, film h3 get) and what is in /work, then continue.

"
}

# run opencode for at most $1 seconds (SIGINT, then killed); remaining args go to opencode run.
# returns 3 if the turn ended on a provider limit (after waiting it out), 4 on a rejected key, else 0
run_for() {
  local secs=$1; shift
  # the agent's pid is kept so the director show's supervisor can interrupt a turn to deliver an urgent message
  bash -c 'echo $$ > /work/.film/agent.pid; exec timeout --signal=INT --kill-after=90 "$@"' _ $secs $OCR "$@" < /dev/null | tee "$LAST"
  [ ${PIPESTATUS[0]} = 124 ] && ev "\"interrupted\":\"time limit of ${secs}s reached\""
  if bad_key; then ev '"error":"the provider rejected the API key (401/403): put a valid key in place and resume"'; return 4; fi
  if hit_limit; then wait_limit; return 3; fi
  return 0
}

# messages for this agent (director show): a crew's unread messages from the director
mail() {
  [ "${FILM_MODE:-}" = segment ] || return 0
  local m; m=$(film inbox --take 2>/dev/null)
  [ -n "$m" ] && printf '%s\n\n' "$m"
}

resume() {
  local secs=$1 msg=$2 rc
  while :; do
    local m="$NOTE$(mail)$msg"; NOTE=""
    run_for "$secs" -s "$SID" "$m"; rc=$?
    [ $rc = 4 ] && exit 4
    [ $rc = 3 ] && { secs=$(left); [ $secs -lt 300 ] && secs=300; continue; }
    return 0
  done
}

WRAPMSG="Time is up: the ${FILM_HOURS:-8} hours are over. Stop starting new work. Within $WRAP minutes: make sure
/work/film.mp4 is your best complete version to the spec in AGENTS.md (assemble it now from what you have rendered if
needed), run film critic /work/film.mp4 on it if the current file has no critic review yet, update notes.md (what you
made, what you checked, what still falls short, ## Sources), then finish. Do not start new renders longer than a few
minutes."
WHAT="The film is not finished yet"

if [ -z "$SID" ]; then
  L=$(left); [ $L -lt 300 ] && L=300
  run_for $L --title "film ${FILM_RUN:-}" "$(cat /work/.film/prompt-$LOG.md)"; rc=$?
  SID=$(grep -m1 -o '"sessionID":"ses_[^"]*"' "$LAST" | head -1 | cut -d'"' -f4)
  [ -n "$SID" ] && echo "$SID" > /work/.film/session
  [ $rc = 4 ] && exit 4
  [ -n "$SID" ] && [ $rc = 3 ] && resume $(left) "Continue following AGENTS.md, autonomously."
elif [ $(left) -gt 300 ]; then
  resume $(left) "$(cat /work/.film/prompt-$LOG.md)"
fi
[ -n "$SID" ] || { ev '"error":"no session id"'; exit 1; }

wraps=0; i=0
while [ $i -lt $ROUNDS ]; do
  i=$((i + 1))
  G=$(film gate --check 2>/dev/null)
  if [ "$(echo "$G" | jq -r .complete 2>/dev/null)" = "true" ]; then ev "\"gate\":\"complete\",\"round\":$i"; exit 0; fi
  PROBS=$(echo "$G" | jq -r '(.problems // ["film gate --check failed"]) | map("- " + .) | join("\n")' 2>/dev/null)
  if [ $(left) -le 300 ]; then
    wraps=$((wraps + 1)); [ $wraps -gt 2 ] && break
    ev "\"gate\":\"incomplete\",\"round\":$i,\"wrap_up\":$wraps"
    resume $(( (wraps == 1 ? WRAP : 20) * 60 )) "$WRAPMSG
What the finish gate still needs (film gate --check):
$PROBS"
  else
    ev "\"gate\":\"incomplete\",\"round\":$i"
    EVTS=""
    if [ "${FILM_MODE:-}" = director ]; then
      # the director's turn ended: sleep until something happens (a crew finishes, asks, fails) or a heartbeat
      EVTS=$(film director wait --timeout ${FILM_DIRECTOR_HEARTBEAT_S:-1800} 2>/dev/null)
      [ -n "$EVTS" ] && EVTS="$EVTS

"
      G=$(film gate --check 2>/dev/null)
      PROBS=$(echo "$G" | jq -r '(.problems // ["film gate --check failed"]) | map("- " + .) | join("\n")' 2>/dev/null)
    fi
    resume $(left) "$EVTS$WHAT (film gate --check):
$PROBS
Continue following AGENTS.md, autonomously, until film gate --check reports it complete. While renders run, review
earlier output or prepare the next step; wait for jobs with gpurun job J --wait 600 instead of stopping."
  fi
  # a turn cut short to deliver a director's message does not use up a round
  [ -f /work/.film/msg-interrupt ] && { rm -f /work/.film/msg-interrupt; i=$((i - 1)); }
done
G=$(film gate --check 2>/dev/null)
[ "$(echo "$G" | jq -r .complete 2>/dev/null)" = "true" ] && { ev '"gate":"complete","round":"final"'; exit 0; }
ev '"gate":"gave up"'
