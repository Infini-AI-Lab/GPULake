#!/bin/bash
# autoresume.sh NAME [MAX]: when the host's Docker daemon restarts and kills run NAME's sandbox, wait until Docker has
# been up for 10 minutes, then resume the run (film.sh -n NAME -c). Stops when the gate is complete, the run's time is up,
# or after MAX resumes.
# For the OpenCode harness: FILM_RUNS=~/astra-oc/runs FILM_LAUNCHER=~/astra-oc/film-oc.sh autoresume.sh NAME
N=$1; MAX=${2:-5}; R=${FILM_RUNS:-$HOME/astra-native/runs}/$N; C=film-$N; k=0
note="The host's Docker daemon was restarted by its administrators (a Docker upgrade) and killed your sandbox and any running job; files being written at that moment (for example *.inprogress.mp4) may be incomplete, so check them before use. Nothing else changed."
while [ $k -lt $MAX ]; do
  grep -q '"gate":"complete"' $R/logs/agent*.jsonl 2>/dev/null && { echo "$(date +%T) gate complete: done"; exit 0; }
  grep -q '"gate":"gave up"' $R/logs/agent*.jsonl 2>/dev/null && { echo "$(date +%T) gate gave up: done"; exit 0; }
  running=$(docker inspect -f '{{.State.Running}}' $C 2>/dev/null)
  if [ "$running" = true ]; then sleep 60; continue; fi
  ec=$(docker inspect -f '{{.State.ExitCode}}' $C 2>/dev/null)
  [ "$ec" = 137 ] || { echo "$(date +%T) sandbox exited with $ec (not a kill): stopping"; exit 0; }
  up=$(( $(date +%s) - $(date -d "$(systemctl show docker --property=ActiveEnterTimestamp --value)" +%s) ))
  if [ $up -lt 600 ]; then sleep 60; continue; fi
  k=$((k+1)); echo "$(date +%T) docker up ${up}s, resuming $N (resume $k of $MAX)"
  FILM_NOTE="$note" bash ${FILM_LAUNCHER:-$HOME/astra-native/harness/film.sh} -n $N -c
  sleep 120
done
echo "$(date +%T) gave up after $MAX resumes"
