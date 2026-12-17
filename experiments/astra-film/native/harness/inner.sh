#!/bin/bash
# Inside the film sandbox: run (or resume) the filmmaker's Codex thread until the deadline (start + FILM_HOURS), then the
# finish gate: while `film gate --check` is not complete, resume the same thread with what is missing. At the deadline
# the session is interrupted and resumed with a wrap-up order (FILM_WRAP_MIN minutes to deliver what it has).
# The deadline follows /work/.film/start live, so moving the start moves the deadline. When Codex reports its usage
# limit, the loop releases the GPUs, waits until Codex answers again (probe every FILM_LIMIT_PROBE_S seconds, default 900), moves
# the start by the time lost and resumes with a note; such rounds do not count against ROUNDS.
# All --json goes to stdout.   inner.sh LOG THREAD_ID ROUNDS
set -u
LOG=$1; TID=$2; ROUNDS=$3
WRAP=${FILM_WRAP_MIN:-45}
PROBE_S=${FILM_LIMIT_PROBE_S:-900}
CX="codex exec --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox -C /work"
mkdir -p /work/.film; [ -f /work/.film/start ] || date +%s > /work/.film/start
deadline() { python3 -c "print(int($(cat /work/.film/start) + float('${FILM_HOURS:-8}') * 3600))"; }
left() { echo $(( $(deadline) - $(date +%s) )); }
ev() { echo "{\"type\":\"harness\",$1}"; }
NOTE=""
LAST=/tmp/last-$LOG.jsonl

hit_limit() { grep -q -i -E '"type":"(turn\.failed|error)".*usage limit' "$LAST" 2>/dev/null; }

# wait out a Codex usage limit; on return the clock is moved by the time lost and NOTE tells the filmmaker
wait_limit() {
  local t0=$(date +%s) msg
  msg=$(grep -h -o -i -E 'usage limit[^"]*' "$LAST" | tail -1)
  ev "\"paused\":\"codex usage limit\",\"detail\":\"${msg//\"/}\""
  bash -lc 'gpurun release --all' > /dev/null 2>&1
  while :; do
    sleep $PROBE_S
    out=$(cd /tmp && timeout 300 codex exec --skip-git-repo-check "Reply with the single word OK." 2>&1 < /dev/null)
    echo "$out" | grep -q -i 'usage limit' || { echo "$out" | grep -q -w OK && break; }
  done
  local lost=$(( $(date +%s) - t0 ))
  echo $(( $(cat /work/.film/start) + lost )) > /work/.film/start
  local dl=$(date -d @$(deadline) '+%b %d %H:%M %Z')
  ev "\"resumed\":\"codex answers again\",\"lost_s\":$lost"
  NOTE="Your session was paused for $((lost / 60)) minutes because the Codex usage limit was reached (nothing you did; your
work on disk is intact, but GPU leases were released). The clock was moved: your deadline is now $dl. Check which jobs
finished (gpurun status, film h3 get) and what is in /work, then continue.

"
}

# run codex for at most $1 seconds (interrupted with SIGINT, then killed); remaining args go to codex exec.
# returns 3 if the turn ended on the usage limit (after waiting it out), else 0
run_for() {
  local secs=$1; shift
  timeout --signal=INT --kill-after=90 $secs $CX "$@" < /dev/null | tee "$LAST"
  [ ${PIPESTATUS[0]} = 124 ] && ev "\"interrupted\":\"time limit of ${secs}s reached\""
  if hit_limit; then wait_limit; return 3; fi
  return 0
}

# resume the thread with a message (and any pending note); repeat while it ends on the usage limit
resume() {
  local secs=$1 msg=$2
  while :; do
    local m="$NOTE$msg"; NOTE=""
    run_for "$secs" resume "$TID" "$m" || { secs=$(left); [ $secs -lt 300 ] && secs=300; continue; }
    return 0
  done
}

WRAPMSG="Time is up: the ${FILM_HOURS:-8} hours are over. Stop starting new work. Within $WRAP minutes: make sure
/work/film.mp4 is your best complete version to the spec in AGENTS.md (assemble it now from what you have rendered if
needed), run film critic /work/film.mp4 on it if the current file has no critic review yet, update notes.md (what you
made, what you checked, what still falls short, ## Sources), then finish. Do not start new renders longer than a few
minutes."
WHAT="The film is not finished yet"
if [ "${FILM_MODE:-film}" = cast ]; then
  WHAT="The cast library is not finished yet"
  WRAPMSG="Time is up: the ${FILM_HOURS:-8} hours are over. Stop starting new work. Within $WRAP minutes: make sure
/work/library is consistent and usable (manifest.json lists only items whose files exist; every reel is the current
version and has a critic review; every motion has its rig check), update library/README.md (## Use, ## Sources, and
## Limits: what still falls short, item by item), then finish. Do not start new renders longer than a few minutes."
fi

if [ -z "$TID" ]; then
  L=$(left); [ $L -lt 300 ] && L=300
  timeout --signal=INT --kill-after=90 $L $CX "$(cat /work/.film/prompt-$LOG.md)" < /dev/null | tee /tmp/events-$LOG.jsonl
  [ ${PIPESTATUS[0]} = 124 ] && ev "\"interrupted\":\"deadline\""
  TID=$(grep -m1 '"thread.started"' /tmp/events-$LOG.jsonl | jq -r .thread_id)
  [ -n "$TID" ] && echo "$TID" > /work/.film/thread
  cp /tmp/events-$LOG.jsonl "$LAST"
  if [ -n "$TID" ] && hit_limit; then wait_limit; resume $(left) "Continue following AGENTS.md, autonomously."; fi
elif [ $(left) -gt 300 ]; then
  resume $(left) "$(cat /work/.film/prompt-$LOG.md)"
fi
[ -n "$TID" ] || { ev '"error":"no thread id"'; exit 1; }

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
    resume $(left) "$WHAT (film gate --check):
$PROBS
Continue following AGENTS.md, autonomously, until film gate --check reports it complete. While renders run, review
earlier output or prepare the next step; wait for jobs with gpurun job J --wait 600 instead of stopping."
  fi
done
G=$(film gate --check 2>/dev/null)
[ "$(echo "$G" | jq -r .complete 2>/dev/null)" = "true" ] && { ev '"gate":"complete","round":"final"'; exit 0; }
ev '"gate":"gave up"'
