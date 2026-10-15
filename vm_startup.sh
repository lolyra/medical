#!/bin/bash
# GCE startup script: relaunch the unattended campaign (run_campaign.sh) after every
# boot, or shut down immediately if that campaign already finished.
# Installed as instance metadata `startup-script`; runs as root, so we `su` to the user.
#
# Layers of shutdown protection:
#   1. run_campaign.sh shuts the VM down on CAMPAIGN_DONE / CAMPAIGN_TIMEOUT.
#   2. the outer `timeout 60h` sends TERM, run_campaign.sh traps it and shuts down.
#   3. `shutdown -h +3720` (62 h) is scheduled here as a last resort.
#   4. if a CAMPAIGN_DONE or CAMPAIGN_TIMEOUT marker exists in the bucket, shut down at
#      once (delete the marker in gs://.../results/ and start the VM to re-arm).
# Earlier campaigns (RUN_*, HEADS_*, SWEEPS_* markers) are NOT relaunched by this script.
USER_NAME=lolyra
HOME_DIR=/home/$USER_NAME
RESULTS=$HOME_DIR/data/results
BUCKET=gs://project-4e7382b9-fv-data
REPO=$HOME_DIR/medical-rev2
LOG=$RESULTS/startup.log
mkdir -p "$RESULTS"; chown -R $USER_NAME:$USER_NAME "$HOME_DIR/data"

echo "[$(date -u +%FT%TZ)] startup-script boot (campaign)" >> "$LOG"
if gsutil -q stat "$BUCKET/results/CAMPAIGN_DONE" 2>/dev/null || gsutil -q stat "$BUCKET/results/CAMPAIGN_TIMEOUT" 2>/dev/null; then
  echo "[$(date -u +%FT%TZ)] CAMPAIGN_DONE/CAMPAIGN_TIMEOUT present -> shutdown" >> "$LOG"
  shutdown -h now
  exit 0
fi
if [ ! -x "$REPO/run_campaign.sh" ]; then
  echo "[$(date -u +%FT%TZ)] no run_campaign.sh at $REPO -> shutdown" >> "$LOG"
  shutdown -h now
  exit 0
fi
shutdown -h +3720 "ASOC campaign hard limit" >> "$LOG" 2>&1
echo "[$(date -u +%FT%TZ)] launching run_campaign.sh" >> "$LOG"
su - $USER_NAME -c "cd $REPO && nohup bash -c 'timeout --signal=TERM --kill-after=10m 60h ./run_campaign.sh; sudo shutdown -h now' >> $RESULTS/run_campaign.log 2>&1 &"
