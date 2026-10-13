#!/bin/bash
# GCE startup script: relaunch the unattended pooling-head run (run_heads.sh)
# after every boot, or shut down immediately if that run already finished.
# Installed as instance metadata `startup-script`; runs as root, so we `su` to the user.
#
# Layers of shutdown protection:
#   1. run_heads.sh itself shuts the VM down on HEADS_DONE / HEADS_TIMEOUT.
#   2. the outer `timeout 30h` sends TERM, run_heads.sh traps it and shuts down.
#   3. `shutdown -h +1860` (31 h) is scheduled here as a last resort.
#   4. if a HEADS_DONE or HEADS_TIMEOUT marker exists in the bucket, shut down at
#      once (delete the marker in gs://.../results/ and start the VM to re-arm).
# The E0 campaign (run_all.sh, RUN_DONE / RUN_TIMEOUT markers) is NOT relaunched
# by this script any more.
USER_NAME=lolyra
HOME_DIR=/home/$USER_NAME
RESULTS=$HOME_DIR/data/results
BUCKET=gs://project-4e7382b9-fv-data
REPO=$HOME_DIR/medical-rev
LOG=$RESULTS/startup.log
mkdir -p "$RESULTS"; chown -R $USER_NAME:$USER_NAME "$HOME_DIR/data"

echo "[$(date -u +%FT%TZ)] startup-script boot (heads campaign)" >> "$LOG"
if gsutil -q stat "$BUCKET/results/HEADS_DONE" 2>/dev/null || gsutil -q stat "$BUCKET/results/HEADS_TIMEOUT" 2>/dev/null; then
  echo "[$(date -u +%FT%TZ)] HEADS_DONE/HEADS_TIMEOUT present -> shutdown" >> "$LOG"
  gcloud scheduler jobs delete fv-od-starter --location=us-central1 --quiet >> "$LOG" 2>&1 || true
  shutdown -h now
  exit 0
fi
if [ ! -x "$REPO/run_heads.sh" ]; then
  echo "[$(date -u +%FT%TZ)] no run_heads.sh at $REPO -> shutdown" >> "$LOG"
  shutdown -h now
  exit 0
fi
# last-resort hard stop 31 h after boot
shutdown -h +1860 "ASOC heads run hard limit" >> "$LOG" 2>&1
echo "[$(date -u +%FT%TZ)] launching run_heads.sh" >> "$LOG"
su - $USER_NAME -c "cd $REPO && nohup bash -c 'timeout --signal=TERM --kill-after=10m 30h ./run_heads.sh; sudo shutdown -h now' >> $RESULTS/run_heads.log 2>&1 &"
