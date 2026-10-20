#!/bin/bash
# Unattended GMM / Fisher-vector sweeps (E4, E5 + E5b, E8) on the cached frozen features.
# Order: E4 B, E5 B, E8 B, E4 A, E5 A, E8 A; small datasets first within each block.
# Results synced to GCS after every (experiment, regime, dataset); VM shuts itself down.
#
# Launched by vm_startup.sh as:
#   nohup bash -c 'timeout --signal=TERM --kill-after=10m 24h ./run_sweeps.sh; sudo shutdown -h now'
#
# Environment variables (optional): DATASETS, REGIMES="B A", EXPERIMENTS="E4 E5 E8",
# EXTRA="--head-epochs 20", BUCKET, NO_SHUTDOWN=1 (laptop tests), DRY_RUN=1 (exit/shutdown path only).

cd "$(dirname "$0")"
source "$HOME/venv/bin/activate" 2>/dev/null || true

BUCKET=${BUCKET:-gs://project-4e7382b9-fv-data}
RESULTS=$HOME/data/results
REGIMES=${REGIMES:-"B A"}
EXPERIMENTS=${EXPERIMENTS:-"E4 E5 E8"}
DATASETS=${DATASETS:-"breastmnist retinamnist fracturemnist3d organmnist3d vesselmnist3d synapsemnist3d pneumoniamnist isic2018"}
EXTRA=${EXTRA:-""}
PER_RUN_TIMEOUT=${PER_RUN_TIMEOUT:-5h}
STATUS=$RESULTS/run_sweeps.status
if [ -n "$DRY_RUN" ]; then REGIMES=""; fi
mkdir -p "$RESULTS"

sync_up() {
  gsutil -m -q rsync -r -x 'models/.*' "$RESULTS" "$BUCKET/results" 2>>"$RESULTS/sync_errors.log" || true
}

finish() {
  local status=$1
  echo "[$(date -u +%FT%TZ)] finishing with status $status" | tee -a "$STATUS"
  date -u +%FT%TZ > "$RESULTS/$status"
  sync_up
  if [ -z "$NO_SHUTDOWN" ]; then
    sudo shutdown -h now
  fi
}
CHILD=""
on_signal() {
  echo "[$(date -u +%FT%TZ)] signal received, killing child $CHILD" | tee -a "$STATUS"
  [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null
  [ -n "$CHILD" ] && wait "$CHILD" 2>/dev/null
  finish SWEEPS_TIMEOUT
  exit 124
}
trap on_signal TERM INT

echo "[$(date -u +%FT%TZ)] run_sweeps start; regimes=[$REGIMES] experiments=[$EXPERIMENTS] datasets=[$DATASETS] extra=[$EXTRA]" | tee -a "$STATUS"
rm -f "$RESULTS/SWEEPS_DONE" "$RESULTS/SWEEPS_TIMEOUT"

run_one() {
  local d=$1 r=$2 e=$3
  local tag="${e}_${r}_${d}"
  echo "[$(date -u +%FT%TZ)] START $tag" | tee -a "$STATUS"
  timeout "$PER_RUN_TIMEOUT" python run_sweeps.py -d "$d" --regime "$r" --experiment "$e" $EXTRA > "$RESULTS/log_sweeps_${tag}.txt" 2>&1 &
  CHILD=$!
  wait "$CHILD"
  local rc=$?
  CHILD=""
  echo "[$(date -u +%FT%TZ)] END   $tag rc=$rc" | tee -a "$STATUS"
  if [ $rc -ne 0 ]; then
    echo "$tag rc=$rc" >> "$RESULTS/failures_sweeps.txt"
    tail -20 "$RESULTS/log_sweeps_${tag}.txt" >> "$RESULTS/failures_sweeps.txt"
  fi
  sync_up
}

for r in $REGIMES; do
  for e in $EXPERIMENTS; do
    for d in $DATASETS; do
      if [ "$d" = "isic2018" ]; then
        python -c "from config import Config; from datasets import isic2018_available; import sys; sys.exit(0 if isic2018_available(Config('isic2018')) else 1)" 2>/dev/null || { echo "isic2018 not available: skipped" | tee -a "$STATUS"; continue; }
      fi
      run_one "$d" "$r" "$e"
    done
  done
done

finish SWEEPS_DONE
