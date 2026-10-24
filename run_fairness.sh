#!/bin/bash
# Unattended demographic stratification run (ISIC 2018 test set and ISIC 2019 external set,
# by sex / age band / site, GAP vs FV, seeds 0-2) with run_fairness.py; results synced to the
# bucket; the VM shuts itself down on FAIRNESS_DONE / FAIRNESS_TIMEOUT.
#
# Launched by hand as:
#   nohup bash -c 'timeout --signal=TERM --kill-after=10m 3h ./run_fairness.sh; sudo shutdown -h now' &
# Environment: EXTRA (passed to the python call), NO_SHUTDOWN=1 (tests), DRY_RUN=1 (exit path
#              only), BUCKET, RESULTS.

cd "$(dirname "$0")"
source "$HOME/venv/bin/activate" 2>/dev/null || true

BUCKET=${BUCKET:-gs://project-4e7382b9-fv-data}
RESULTS=${RESULTS:-$HOME/data/results}
STATUS=$RESULTS/run_fairness.status
EXTRA=${EXTRA:-""}
PER_RUN_TIMEOUT=${PER_RUN_TIMEOUT:-2h}
mkdir -p "$RESULTS"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STATUS"; }
sync_up() {
  # fairness_preds/ is small (ids + scores) and is synced on purpose; preds/ and models/ are not.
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
  finish FAIRNESS_TIMEOUT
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
    echo "$tag rc=$rc" >> "$RESULTS/failures_fairness.txt"
    tail -15 "$RESULTS/log_${tag}.txt" >> "$RESULTS/failures_fairness.txt"
  fi
  return $rc
}

log "run_fairness start; extra=[$EXTRA]"
rm -f "$RESULTS/FAIRNESS_DONE" "$RESULTS/FAIRNESS_TIMEOUT"
if [ -z "$DRY_RUN" ]; then
  run "fairness_isic2018" python run_fairness.py -d isic2018 --seeds 0,1,2 --sets test,isic2019ext $EXTRA
  sync_up
fi
finish FAIRNESS_DONE
