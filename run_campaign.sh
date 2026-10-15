#!/bin/bash
# Unattended campaign for the remaining ASOC-revision experiments (15 Oct 2026):
#   B1 E6a transformer-component ablation   B2 E6b other hybrid backbones (frozen)
#   B3 Table-4 baselines (validation-selected) B4 E7 cost accounting
#   B5 E9 interpretability / failure cases  B6 E12 robustness
#   B7 E0 seeds 1-2 + bootstrap CIs          B8 E11 external validation
# Every block is resumable (its scripts skip rows/artefacts that exist), logs to
# run_campaign.status and syncs ~/data/results to the bucket; the VM shuts itself down
# on CAMPAIGN_DONE / CAMPAIGN_TIMEOUT.
#
# Launched by vm_startup.sh as:
#   nohup bash -c 'timeout --signal=TERM --kill-after=10m 60h ./run_campaign.sh; sudo shutdown -h now'
# Environment: BLOCKS="B1 B2 ... B8", BUCKET, NO_SHUTDOWN=1 (laptop tests), DRY_RUN=1 (exit path only),
#              TIER1 (dataset list), EXTRA (passed to every python call).

cd "$(dirname "$0")"
source "$HOME/venv/bin/activate" 2>/dev/null || true

BUCKET=${BUCKET:-gs://project-4e7382b9-fv-data}
RESULTS=${RESULTS:-$HOME/data/results}
STATUS=$RESULTS/run_campaign.status
BLOCKS=${BLOCKS:-"B1 B2 B3 B4 B5 B6 B7 B8"}
EXTRA=${EXTRA:-""}
PER_RUN_TIMEOUT=${PER_RUN_TIMEOUT:-6h}
TIER1=${TIER1:-"breastmnist retinamnist pneumoniamnist dermamnist bloodmnist organmnist3d nodulemnist3d fracturemnist3d adrenalmnist3d vesselmnist3d synapsemnist3d organsmnist organcmnist organamnist isic2018 covidct"}
TIER1_2D=${TIER1_2D:-"breastmnist retinamnist pneumoniamnist dermamnist bloodmnist organsmnist organcmnist organamnist isic2018 covidct"}
E6A_REGIME_A=${E6A_REGIME_A:-"breastmnist retinamnist pneumoniamnist organmnist3d fracturemnist3d covidct"}
BACKBONES=${BACKBONES:-"efficientformer_l1.snap_dist_in1k maxvit_tiny_tf_224.in1k"}
BASELINE_MODELS=${BASELINE_MODELS:-"hiera_tiny_224.mae_in1k_ft_in1k mobilenetv4_hybrid_medium.e500_r224_in1k mambaout_tiny.in1k"}
if [ -n "$DRY_RUN" ]; then BLOCKS=""; fi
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
  finish CAMPAIGN_TIMEOUT
  exit 124
}
trap on_signal TERM INT

# run <tag> <command...>: one python call under a timeout, logged, failures recorded, loop continues
run() {
  local tag=$1; shift
  log "START $tag"
  timeout "$PER_RUN_TIMEOUT" "$@" > "$RESULTS/log_${tag}.txt" 2>&1 &
  CHILD=$!
  wait "$CHILD"; local rc=$?
  CHILD=""
  log "END   $tag rc=$rc"
  if [ $rc -ne 0 ]; then
    echo "$tag rc=$rc" >> "$RESULTS/failures_campaign.txt"
    tail -15 "$RESULTS/log_${tag}.txt" >> "$RESULTS/failures_campaign.txt"
  fi
  return $rc
}

log "run_campaign start; blocks=[$BLOCKS]"
rm -f "$RESULTS/CAMPAIGN_DONE" "$RESULTS/CAMPAIGN_TIMEOUT"

B1() {  # E6a
  for d in $TIER1; do run "e6a_B_$d" python run_e6a.py -d "$d" --regime B $EXTRA; sync_up; done
  for d in $E6A_REGIME_A; do run "e6a_A_$d" python run_e6a.py -d "$d" --regime A $EXTRA; sync_up; done
}
B2() {  # E6b other backbones, frozen regime, 2D datasets
  for bb in $BACKBONES; do
    for d in $TIER1_2D; do
      run "e6b_${bb%%.*}_$d" python run_heads.py -d "$d" --regime B --tier 1 --model "$bb" --results-file results_e6.jsonl --experiment E6b $EXTRA
      sync_up
    done
  done
}
B3() {  # Table-4 baselines
  for d in covidct isic2018; do
    for m in $BASELINE_MODELS; do
      for s in 0 1 2; do run "baseline_${m%%.*}_${d}_s$s" python run_baseline.py -d "$d" --model "$m" --seed "$s" $EXTRA; done
    done
    sync_up
  done
}
B4() { run "cost" python run_cost.py -d breastmnist $EXTRA; sync_up; }
B5() {  # E9
  for d in isic2018 covidct breastmnist pneumoniamnist; do run "interp_$d" python run_interp.py -d "$d" $EXTRA; done
  sync_up
}
B6() {  # E12
  for d in isic2018 covidct pneumoniamnist; do run "robust_$d" python run_robust.py -d "$d" $EXTRA; sync_up; done
}
B7() {  # E0 seeds 1-2 + bootstrap CIs
  for d in breastmnist retinamnist pneumoniamnist dermamnist; do run "e0_${d}_s2" python run_experiment.py -d "$d" --seed 2 $EXTRA; sync_up; done
  for d in bloodmnist organsmnist organcmnist organmnist3d nodulemnist3d fracturemnist3d adrenalmnist3d vesselmnist3d synapsemnist3d isic2018 organamnist; do
    for s in 1 2; do run "e0_${d}_s$s" python run_experiment.py -d "$d" --seed "$s" $EXTRA; done
    sync_up
  done
  for d in chestmnist pathmnist octmnist tissuemnist $TIER1; do run "ci_$d" python run_bootstrap.py -d "$d" --seed 0 $EXTRA; done
  sync_up
}
B8() {  # E11 external validation
  run "download_external" bash download_external.sh isic2019 covidctset
  if [ -f "$HOME/data/datasets/isic2019/.done" ]; then
    run "external_isic2018" python run_external.py -d isic2018 --external isic2019ext $EXTRA
    run "external_dermamnist" python run_external.py -d dermamnist --external isic2019ext28 $EXTRA
  else
    log "isic2019 not available: external ISIC pairs skipped"
  fi
  if [ -f "$HOME/data/datasets/covidctset/.done" ]; then
    run "external_covidct" python run_external.py -d covidct --external covidctset $EXTRA
  else
    log "covidctset not available: external COVID pair skipped"
  fi
  sync_up
}

for b in $BLOCKS; do
  log "BLOCK $b start"
  $b
  log "BLOCK $b end"
  sync_up
done

finish CAMPAIGN_DONE
