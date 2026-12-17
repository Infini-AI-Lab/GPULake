#!/bin/bash
# One-shot status of running film/cast runs: progress, scores, CPU and GPU use.  status.sh [NAME...]
cd ~/astra-native/runs
NAMES=${*:-$(docker ps --format '{{.Names}}' | sed -n 's/^film-//p')}
echo "$(date '+%F %H:%M')  host load: $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc) cpus; /home free $(df -h --output=avail /home | tail -1 | tr -d ' ')"
docker stats --no-stream --format '{{.Name}} cpu {{.CPUPerc}} mem {{.MemUsage}}' $(printf 'film-%s ' $NAMES) 2>/dev/null
for n in $NAMES; do
  R=$n; L=$(ls -t $R/logs/agent*.jsonl | head -1); E=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' film-$n)
  H=$(echo "$E" | sed -n 's/^FILM_HOURS=//p'); s=$(cat $R/work/.film/start)
  echo "== $n: $(python3 -c "print(round(($s + $H*3600 - $(date +%s))/3600,1))") h left, deadline $(date -d @$((s + ${H%.*}*3600)) '+%m-%d %H:%M'); log $(basename $L) $(date -r $L +%H:%M); cpu cap $(docker inspect -f '{{.HostConfig.NanoCpus}}' film-$n | sed 's/000000000$//')"
  ls $R/logs/$(basename $L .jsonl).exit >/dev/null 2>&1 && echo "   loop EXITED: $(cat $R/logs/$(basename $L .jsonl).exit)"
  grep -h '"type":"harness"\|"type":"turn.failed"' $L | tail -1 | cut -c1-160
  for f in $(ls -t $R/critic-log/*.json 2>/dev/null | head -3); do python3 -c "import json,sys,os,time;r=json.load(open(sys.argv[1]));print('  ',time.strftime('%H:%M',time.localtime(os.path.getmtime(sys.argv[1]))),r.get('focus'),r.get('scores'))" $f; done
  [ -f $R/work/film.mp4 ] && echo "   film.mp4 $(date -r $R/work/film.mp4 '+%H:%M')"
  echo "   procs: $(docker exec film-$n ps -eo pcpu,args --sort=-pcpu 2>/dev/null | awk 'NR>1 && $1>20 {printf "%s%% %s | ", $1, substr($2" "$3" "$4,1,50)}' | head -c 400)"
  jq -r 'select(.type=="item.completed" and .item.type=="agent_message") | .item.text[:350]' $L | tail -1 | sed 's/^/   says: /'
done
~/gpulake/.venv/bin/gpuctl -c ~/.gpulake/astra/coord.yaml --json status 2>/dev/null | python3 -c "
import json,sys;d=json.load(sys.stdin)
print('gpu leases held:', [(l['lease_id'],l.get('agent') or l.get('user',''),l['gpu_uuids'],l.get('purpose','')[:35]) for l in d['leases'] if l['state'] in ('granted','active')])" 2>/dev/null
