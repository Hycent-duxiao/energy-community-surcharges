#!/usr/bin/env bash
# One job "name|args|expected output" (paths relative to the repository root). Success = exit 0 and the output file; then the marker
# <output>.done is written. Done = output and marker (an output without marker was left by a killed or failed run, e.g. a
# collector's per-day save or a closed loop's partial json: it is moved aside to <output>.partial.<time>, never used and
# never overwritten, and the job runs again). One retry, then the name goes to $QDIR/FAILED and the queue starts nothing
# new. Env: PY (python), QDIR (queue dir for logs/FAILED).
set -uo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
IFS='|' read -r name args want <<< "$1"
[ -e $QDIR/FAILED ] && { echo "skip $name (queue stopped)"; exit 0; }
[ -s $want ] && [ -e $want.done ] && { echo "have $name"; exit 0; }
mkdir -p $(dirname $want) $QDIR/logs
for try in 1 2; do a=$(date +%s)
  if [ -e $want ]; then mv $want $want.partial.$a; echo "$name: unmarked $want moved to $want.partial.$a"; fi
  $PY $args > $QDIR/logs/$name.log 2>&1; e=$?
  echo "$name exit $e $(( $(date +%s)-a ))s try $try $(date +%H:%M)"
  if [ $e -eq 0 ] && [ -s $want ]; then echo "$name $(date)" > $want.done; exit 0; fi
done
echo "FAILED $name $(date)" | tee -a $QDIR/FAILED; exit 1
