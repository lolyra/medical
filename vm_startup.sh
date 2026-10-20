#!/bin/bash
# GCE startup script: relaunch the unattended E12b run (run_e12b.sh) after every boot, or
# shut down immediately if that run already finished.
# Installed as instance metadata `startup-script`; runs as root, so we `su` to the user.
#
# Layers of shutdown protection:
#   1. run_e12b.sh shuts the VM down on E12B_DONE / E12B_TIMEOUT.
#   2. the outer `timeout 6h` sends TERM, run_e12b.sh traps it and shuts down.
#   3. `shutdown -h +400` (6 h 40 min) is scheduled here as a last resort.
#   4. if an E12B_DONE or E12B_TIMEOUT marker exists in the bucket, shut down at once
#      (delete the marker in gs://.../results/ and start the VM to re-arm).
# Earlier campaigns (RUN_*, HEADS_*, SWEEPS_*, CAMPAIGN_* markers) are NOT relaunched here.
USER_NAME=lolyra
HOME_DIR=/home/$USER_NAME
RESULTS=$HOME_DIR/data/results
BUCKET=gs://project-4e7382b9-fv-data
REPO=$HOME_DIR/medical-rev2
LOG=$RESULTS/startup.log
mkdir -p "$RESULTS"; chown -R $USER_NAME:$USER_NAME "$HOME_DIR/data"

echo "[$(date -u +%FT%TZ)] startup-script boot (e12b)" >> "$LOG"
if gsutil -q stat "$BUCKET/results/E12B_DONE" 2>/dev/null || gsutil -q stat "$BUCKET/results/E12B_TIMEOUT" 2>/dev/null; then
  echo "[$(date -u +%FT%TZ)] E12B_DONE/E12B_TIMEOUT present -> shutdown" >> "$LOG"
  shutdown -h now
  exit 0
fi
if [ ! -x "$REPO/run_e12b.sh" ]; then
  echo "[$(date -u +%FT%TZ)] no run_e12b.sh at $REPO -> shutdown" >> "$LOG"
  shutdown -h now
  exit 0
fi
shutdown -h +400 "ASOC E12b hard limit" >> "$LOG" 2>&1
echo "[$(date -u +%FT%TZ)] launching run_e12b.sh" >> "$LOG"
su - $USER_NAME -c "cd $REPO && nohup bash -c 'timeout --signal=TERM --kill-after=10m 6h ./run_e12b.sh; sudo shutdown -h now' >> $RESULTS/run_e12b.log 2>&1 &"
