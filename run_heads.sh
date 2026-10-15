#!/bin/bash
# Unattended pooling-head ablation (E1 + E3): regimes x tiers x datasets, results
# synced to GCS after every dataset, VM shuts itself down.
#
# Launched by vm_startup.sh as:
#   nohup bash -c 'timeout --signal=TERM --kill-after=10m 30h ./run_heads.sh; sudo shutdown -h now'
#
# Environment variables (optional): TIER1_DATASETS, TIER2_DATASETS, REGIMES="A B",
# EXTRA="--head-epochs 20", BUCKET, NO_SHUTDOWN=1 (laptop tests), DRY_RUN=1 (exit/shutdown path only).

cd "$(dirname "$0")"
source "$HOME/venv/bin/activate" 2>/dev/null || true

BUCKET=${BUCKET:-gs://project-4e7382b9-fv-data}
RESULTS=$HOME/data/results
REGIMES=${REGIMES:-"A B"}
TIER1_DATASETS=${TIER1_DATASETS:-"breastmnist retinamnist pneumoniamnist organmnist3d nodulemnist3d fracturemnist3d adrenalmnist3d vesselmnist3d synapsemnist3d dermamnist bloodmnist organsmnist organcmnist organamnist"}
TIER2_DATASETS=${TIER2_DATASETS:-"chestmnist pathmnist octmnist tissuemnist"}
EXTRA=${EXTRA:-""}
PER_RUN_TIMEOUT=${PER_RUN_TIMEOUT:-4h}
STATUS=$RESULTS/run_heads.status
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
  finish HEADS_TIMEOUT
  exit 124
}
trap on_signal TERM INT

echo "[$(date -u +%FT%TZ)] run_heads start; regimes=[$REGIMES] tier1=[$TIER1_DATASETS] tier2=[$TIER2_DATASETS] extra=[$EXTRA]" | tee -a "$STATUS"
rm -f "$RESULTS/HEADS_DONE" "$RESULTS/HEADS_TIMEOUT"

if [ -n "$REGIMES" ]; then
  if python -c "from config import Config; from datasets import isic2018_available; import sys; sys.exit(0 if isic2018_available(Config('isic2018')) else 1)" 2>/dev/null; then
    TIER1_DATASETS="$TIER1_DATASETS isic2018"
    echo "isic2018 available: appended to tier 1" | tee -a "$STATUS"
  else
    echo "isic2018 not available: skipped" | tee -a "$STATUS"
  fi
fi

run_one() {
  local d=$1 r=$2 t=$3
  local tag="${d}_${r}_t${t}"
  echo "[$(date -u +%FT%TZ)] START $tag" | tee -a "$STATUS"
  timeout "$PER_RUN_TIMEOUT" python run_heads.py -d "$d" --regime "$r" --tier "$t" $EXTRA > "$RESULTS/log_heads_${tag}.txt" 2>&1 &
  CHILD=$!
  wait "$CHILD"
  local rc=$?
  CHILD=""
  echo "[$(date -u +%FT%TZ)] END   $tag rc=$rc" | tee -a "$STATUS"
  if [ $rc -ne 0 ]; then
    echo "$tag rc=$rc" >> "$RESULTS/failures_heads.txt"
    tail -20 "$RESULTS/log_heads_${tag}.txt" >> "$RESULTS/failures_heads.txt"
  fi
  sync_up
}

# order: regime A tier 1, regime B tier 1, then tier 2 A, tier 2 B
for r in $REGIMES; do
  for d in $TIER1_DATASETS; do run_one "$d" "$r" 1; done
done
for r in $REGIMES; do
  for d in $TIER2_DATASETS; do run_one "$d" "$r" 2; done
done

finish HEADS_DONE
