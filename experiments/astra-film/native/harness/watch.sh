#!/bin/bash
# Wait for a film run to end, stall (no log growth for STALL min) or hit HOURS; then summarize.
# Usage: watch.sh NAME [HOURS] [STALL_MIN]
N=$1; HRS=${2:-10}; ST=${3:-60}; R=$HOME/astra-native/runs/$N
t0=$(date +%s); last=0; lt=$t0; why=""
errs() { grep -h '"type":"turn.failed"\|"type":"error"' $R/logs/agent*.jsonl 2>/dev/null | grep -v -E 'Reconnecting|Falling back from WebSockets' | wc -l; }
e0=$(errs)
while :; do
  sz=$(cat $R/logs/agent*.jsonl 2>/dev/null | wc -c); now=$(date +%s)
  [ "$sz" != "$last" ] && { last=$sz; lt=$now; }
  [ -n "$(ls $R/logs/agent*.exit 2>/dev/null)" ] && [ "$(ls $R/logs/agent*.exit | wc -l)" -ge "$(ls $R/logs/agent*.sh | wc -l)" ] && { why="exited"; break; }
  [ "$(errs)" -gt "$e0" ] && { why="error event"; break; }
  [ $((now - lt)) -gt $((ST * 60)) ] && { why="no log growth for $ST min"; break; }
  [ $((now - t0)) -gt $(python3 -c "print(int(float($HRS) * 3600))") ] && { why="watch limit $HRS h"; break; }
  sleep 60
done
echo "== $N: $why at $(date +%T) after $(( ($(date +%s) - t0) / 60 )) min"
cat $R/logs/agent*.exit 2>/dev/null
grep -h '"type":"harness"\|"type":"turn.failed"\|"type":"error"' $R/logs/agent*.jsonl | tail -6 | cut -c1-300
ls -la $R/work/film.mp4 $R/work/notes.md 2>&1 | cut -c1-150
for f in $R/critic-log/critic-*.json; do [ -f "$f" ] && python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1].split('/')[-1], r.get('status'), r.get('scores'))" $f; done
docker exec film-$N bash -lc 'film gate --check' 2>/dev/null | head -12
jq -c 'select(.type=="item.completed" and .item.type=="agent_message") | .item.text[:400]' $R/logs/agent*.jsonl | tail -2
