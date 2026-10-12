#!/bin/bash
# GCE startup script: relaunch the unattended run after every boot, or shut
# down immediately if the run already finished.  Installed as instance
# metadata `startup-script`; runs as root, so we `su` to the user.
#
# Layers of shutdown protection:
#   1. run_all.sh itself shuts the VM down on RUN_DONE / RUN_TIMEOUT.
#   2. the outer `timeout 36h` sends TERM, run_all.sh traps it and shuts down.
#   3. `shutdown -h +2220` (37 h) is scheduled here as a last resort.
#   4. if a RUN_DONE or RUN_TIMEOUT marker exists in the bucket, delete the
#      Cloud Scheduler retry job and shut down at once (delete the marker in
#      gs://.../results/ and start the VM to re-arm a relaunch).
USER_NAME=lolyra
HOME_DIR=/home/$USER_NAME
RESULTS=$HOME_DIR/data/results
BUCKET=gs://project-4e7382b9-fv-data
REPO=$HOME_DIR/medical-rev
LOG=$RESULTS/startup.log
mkdir -p "$RESULTS"; chown -R $USER_NAME:$USER_NAME "$HOME_DIR/data"

echo "[$(date -u +%FT%TZ)] startup-script boot" >> "$LOG"
# Markers in the bucket are authoritative.  RUN_DONE = finished; RUN_TIMEOUT = the
# 36 h cap was hit (relaunch manually after deleting the marker).  In both cases
# the Cloud Scheduler retry job is removed so the VM is never started again.
if gsutil -q stat "$BUCKET/results/RUN_DONE" 2>/dev/null || gsutil -q stat "$BUCKET/results/RUN_TIMEOUT" 2>/dev/null; then
  echo "[$(date -u +%FT%TZ)] RUN_DONE/RUN_TIMEOUT present -> delete scheduler job, shutdown" >> "$LOG"
  gcloud scheduler jobs delete fv-od-starter --location=us-central1 --quiet >> "$LOG" 2>&1 || true
  shutdown -h now
  exit 0
fi
if [ ! -x "$REPO/run_all.sh" ]; then
  echo "[$(date -u +%FT%TZ)] no run_all.sh at $REPO -> shutdown" >> "$LOG"
  shutdown -h now
  exit 0
fi
# last-resort hard stop 37 h after boot
shutdown -h +2220 "ASOC run hard limit" >> "$LOG" 2>&1
echo "[$(date -u +%FT%TZ)] launching run_all.sh" >> "$LOG"
su - $USER_NAME -c "cd $REPO && nohup bash -c 'timeout --signal=TERM --kill-after=10m 36h ./run_all.sh; sudo shutdown -h now' >> $RESULTS/run_all.log 2>&1 &"
