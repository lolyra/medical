#!/bin/bash
# Unattended E0 run: seeds x datasets, results synced to GCS, VM shuts itself down.
#
# Launch on the VM with:
#   nohup timeout --signal=TERM --kill-after=10m 36h ./run_all.sh > ~/data/results/run_all.log 2>&1 &
# and the trailer `; sudo shutdown -h now` is executed by the wrapper below in every exit path.
#
# Environment variables (optional): SEEDS="0 1 2 3 4", DATASETS="...", EXTRA="--net-epochs 20",
# BUCKET=gs://project-4e7382b9-fv-data, NO_SHUTDOWN=1 (laptop tests), DRY_RUN=1 (no datasets).

cd "$(dirname "$0")"
source "$HOME/venv/bin/activate" 2>/dev/null || true

BUCKET=${BUCKET:-gs://project-4e7382b9-fv-data}
RESULTS=$HOME/data/results
MODELS=$HOME/data/models
SEEDS=${SEEDS:-"0 1 2 3 4"}
DATASETS=${DATASETS:-"breastmnist retinamnist pneumoniamnist dermamnist bloodmnist organmnist3d nodulemnist3d fracturemnist3d adrenalmnist3d vesselmnist3d synapsemnist3d organsmnist organcmnist organamnist chestmnist pathmnist octmnist tissuemnist"}
EXTRA=${EXTRA:-""}
PER_RUN_TIMEOUT=${PER_RUN_TIMEOUT:-6h}
if [ -n "$DRY_RUN" ]; then SEEDS=""; DATASETS=""; fi   # DRY_RUN=1: test the exit/shutdown path only
mkdir -p "$RESULTS" "$MODELS"

sync_up() {
  gsutil -m -q rsync -r "$RESULTS" "$BUCKET/results" 2>>"$RESULTS/sync_errors.log" || true
  gsutil -m -q rsync -r "$MODELS"  "$BUCKET/models"  2>>"$RESULTS/sync_errors.log" || true
}

finish() {
  local status=$1
  echo "[$(date -u +%FT%TZ)] finishing with status $status" | tee -a "$RESULTS/run_all.status"
  date -u +%FT%TZ > "$RESULTS/$status"
  sync_up
  if [ -z "$NO_SHUTDOWN" ]; then
    sudo shutdown -h now
  fi
}
CHILD=""
on_signal() {
  echo "[$(date -u +%FT%TZ)] signal received, killing child $CHILD" | tee -a "$RESULTS/run_all.status"
  [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null
  [ -n "$CHILD" ] && wait "$CHILD" 2>/dev/null
  finish RUN_TIMEOUT
  exit 124
}
trap on_signal TERM INT

echo "[$(date -u +%FT%TZ)] run_all start; seeds=[$SEEDS] datasets=[$DATASETS] extra=[$EXTRA]" | tee -a "$RESULTS/run_all.status"
rm -f "$RESULTS/RUN_DONE" "$RESULTS/RUN_TIMEOUT"

# ISIC2018 only if the official splits are on disk
if python -c "from config import Config; from datasets import isic2018_available; import sys; sys.exit(0 if isic2018_available(Config('isic2018')) else 1)" 2>/dev/null; then
  DATASETS="$DATASETS isic2018"
  echo "isic2018 available: appended" | tee -a "$RESULTS/run_all.status"
else
  echo "isic2018 not available: skipped" | tee -a "$RESULTS/run_all.status"
fi

# seed-major order: the complete seed-0 table is available first, later seeds add variance
for s in $SEEDS; do
  for d in $DATASETS; do
    tag="${d}_seed${s}"
    echo "[$(date -u +%FT%TZ)] START $tag" | tee -a "$RESULTS/run_all.status"
    # background + wait so that a TERM from the outer `timeout` is handled immediately
    timeout "$PER_RUN_TIMEOUT" python run_experiment.py -d "$d" --seed "$s" $EXTRA > "$RESULTS/log_${tag}.txt" 2>&1 &
    CHILD=$!
    wait "$CHILD"
    rc=$?
    CHILD=""
    echo "[$(date -u +%FT%TZ)] END   $tag rc=$rc" | tee -a "$RESULTS/run_all.status"
    if [ $rc -ne 0 ]; then
      echo "$tag rc=$rc" >> "$RESULTS/failures.txt"
      tail -20 "$RESULTS/log_${tag}.txt" >> "$RESULTS/failures.txt"
    fi
    sync_up
  done
done

finish RUN_DONE
