#!/usr/bin/env bash
# scripts/queue/queue.sh JOBFILE N [PY]: runs the job file N at a time from the repository root; logs and FAILED in <jobfile dir>/q_<name>/.
# Exit status 1 if any job failed or an expected output is missing at the end.
set -uo pipefail
J=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); N=${2:-8}
export PY=${3:-${PY:-python}} QDIR=$(dirname $J)/q_$(basename $J .txt)
mkdir -p $QDIR; cd "$(dirname "$0")/../.."
# one queue per job file: a second one would move the first one's outputs aside while they are written
mkdir $QDIR/lock 2>/dev/null || { echo "another queue is running $J ($QDIR/lock; remove it only if none is)"; exit 2; }
trap 'rmdir $QDIR/lock' EXIT
echo "start N=$N $J $(date)"
while IFS= read -r line; do [ -z "$line" ] && continue
  while [ $(jobs -rp | wc -l) -ge $N ]; do sleep 2; done
  [ -e $QDIR/FAILED ] && break
  bash scripts/queue/job.sh "$line" & done < $J
wait
miss=0; while IFS='|' read -r n a w; do [ -z "$n" ] && continue; { [ -s "$w" ] && [ -e "$w.done" ]; } || miss=$((miss+1)); done < $J
touch $QDIR/done
if [ -e $QDIR/FAILED ] || [ $miss -gt 0 ]; then echo "FAILED stop ($miss outputs missing) $(date)"; exit 1; fi
echo "done $(date)"
