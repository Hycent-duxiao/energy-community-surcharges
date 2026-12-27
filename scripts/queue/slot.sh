#!/usr/bin/env bash
# Stands in for python in queue.sh when several queues share one machine: waits for one of $SLOTS places in $SLOTDIR, keeps it
# (a file lock, freed by the system when the program ends in whatever way) and runs $REALPY with the given arguments.
# FIRST=1: goes first. While such a job waits (shared lock on $SLOTDIR/first), the others take no place; running jobs go on.
exec 8>"$SLOTDIR/first"; [ "${FIRST:-0}" = 1 ] && flock -s 8
while :; do
  if [ "${FIRST:-0}" = 1 ] || flock -n 8; then
    [ "${FIRST:-0}" = 1 ] || flock -u 8
    for i in $(seq "$SLOTS"); do exec 9>"$SLOTDIR/$i"; flock -n 9 && exec "$REALPY" "$@" 8>&-; done
  fi
  sleep 2
done
