#!/usr/bin/env bash
set -euo pipefail

# Run this script from Git Bash on the Windows thesis PC.
# It opens one reusable SSH connection, so the password is requested once.

HOST="${FURUTA_HOST:-neil@furuta-pi.local}"
ARCHIVE="/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/01_RPi_Implementations"

V8_SRC="$ARCHIVE/V8_Universal_Recalibrated"
V11_SRC="$ARCHIVE/V11_Delay_Aware"
V12_SRC="$ARCHIVE/V12_Smooth_Unweighted_45k_Candidate"

SOCKET="${TMPDIR:-/tmp}/furuta-deploy-${USER:-user}-$$"

close_master() {
  ssh -S "$SOCKET" -O exit "$HOST" >/dev/null 2>&1 || true
}
trap close_master EXIT

echo "Opening SSH master connection to $HOST (password should be requested once)..."
ssh -M -S "$SOCKET" -o ControlPersist=10m -fnNT "$HOST"

ssh -S "$SOCKET" "$HOST" \
  'mkdir -p /home/neil/raspberry_pi_5_v8 /home/neil/raspberry_pi_5_v11 /home/neil/raspberry_pi_5_v12'

echo "Uploading V8..."
scp -o ControlPath="$SOCKET" "$V8_SRC"/* \
  "${HOST}:/home/neil/raspberry_pi_5_v8/"

echo "Uploading V11..."
scp -o ControlPath="$SOCKET" "$V11_SRC"/* \
  "${HOST}:/home/neil/raspberry_pi_5_v11/"

echo "Uploading V12..."
scp -o ControlPath="$SOCKET" "$V12_SRC"/* \
  "${HOST}:/home/neil/raspberry_pi_5_v12/"

echo "Preparing Python environments when missing..."
ssh -S "$SOCKET" "$HOST" '
set -e
for directory in \
  /home/neil/raspberry_pi_5_v8 \
  /home/neil/raspberry_pi_5_v11 \
  /home/neil/raspberry_pi_5_v12
do
  if [ ! -x "$directory/.venv/bin/python" ]; then
    python3 -m venv "$directory/.venv"
    "$directory/.venv/bin/pip" install -r "$directory/requirements-rpi5.txt"
  fi
done
'

echo "Running motor-independent actor self-tests..."
ssh -S "$SOCKET" "$HOST" '
set -e
cd /home/neil/raspberry_pi_5_v8
.venv/bin/python rpi5_controller_v8.py \
  --config config_v8_unweighted_universal_stage1_100pwm_30deg_2s.json \
  --mode self-test

cd /home/neil/raspberry_pi_5_v11
.venv/bin/python rpi5_controller_v11.py \
  --config config_v11_stage1_100pwm_30deg_2s.json \
  --mode self-test

cd /home/neil/raspberry_pi_5_v12
.venv/bin/python rpi5_controller_v12.py \
  --config config_v12_stage1_100pwm_30deg_2s.json \
  --mode self-test
'

echo "V8, V11, and V12 uploaded and self-tested."
