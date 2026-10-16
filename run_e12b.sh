#!/bin/bash
# Unattended E12b run (multi-resolution GMM robustness follow-up, 16 Oct 2026):
# pneumoniamnist, covidct, isic2018 with run_e12b.py; results synced to the bucket; the VM
# shuts itself down on E12B_DONE / E12B_TIMEOUT.
#
# Launched by vm_startup.sh as:
#   nohup bash -c 'timeout --signal=TERM --kill-after=10m 6h ./run_e12b.sh; sudo shutdown -h now'
# Environment: DATASETS, EXTRA (passed to every python call), NO_SHUTDOWN=1 (laptop tests),
#              DRY_RUN=1 (exit path only), BUCKET, RESULTS.

cd "$(dirname "$0")"
source "$HOME/venv/bin/activate" 2>/dev/null || true

BUCKET=${BUCKET:-gs://project-4e7382b9-fv-data}
RESULTS=${RESULTS:-$HOME/data/results}
STATUS=$RESULTS/run_e12b.status
DATASETS=${DATASETS:-"pneumoniamnist covidct isic2018"}
EXTRA=${EXTRA:-""}
PER_RUN_TIMEOUT=${PER_RUN_TIMEOUT:-3h}
if [ -n "$DRY_RUN" ]; then DATASETS=""; fi
mkdir -p "$RESULTS"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STATUS"; }
sync_up() {
  gsutil -m -q rsync -r -x 'models/.*|preds/.*' "$RESULTS" "$BUCKET/results" 2>>"$RESULTS/sync_errors.log" || true
}
finish() {
  log "finishing with status $1"
  date -u +%FT%TZ > "$RESULTS/$1"
  sync_up
  [ -z "$NO_SHUTDOWN" ] && sudo shutdown -h now
}
CHILD=""
on_signal() {
  log "signal received, killing child $CHILD"
  [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null && wait "$CHILD" 2>/dev/null
  finish E12B_TIMEOUT
  exit 124
}
trap on_signal TERM INT

run() {
  local tag=$1; shift
  log "START $tag"
  timeout "$PER_RUN_TIMEOUT" "$@" > "$RESULTS/log_${tag}.txt" 2>&1 &
  CHILD=$!
  wait "$CHILD"; local rc=$?
  CHILD=""
  log "END   $tag rc=$rc"
  if [ $rc -ne 0 ]; then
    echo "$tag rc=$rc" >> "$RESULTS/failures_e12b.txt"
    tail -15 "$RESULTS/log_${tag}.txt" >> "$RESULTS/failures_e12b.txt"
  fi
  return $rc
}

log "run_e12b start; datasets=[$DATASETS] extra=[$EXTRA]"
rm -f "$RESULTS/E12B_DONE" "$RESULTS/E12B_TIMEOUT"
for d in $DATASETS; do
  run "e12b_$d" python run_e12b.py -d "$d" --seed 0 $EXTRA
  sync_up
done
finish E12B_DONE
