#!/usr/bin/env bash
set -euo pipefail

HOST="${FURUTA_HOST:-neil@furuta-pi.local}"
SOURCE="/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/11_V13_Unweighted/Hysteresis_Identification"
DESTINATION="/home/neil/raspberry_pi_5_v13_hysteresis"
SOCKET="${TMPDIR:-/tmp}/furuta-v13-hysteresis-${USER:-user}-$$"

close_master() {
  ssh -S "$SOCKET" -O exit "$HOST" >/dev/null 2>&1 || true
}
trap close_master EXIT

echo "Opening reusable SSH connection to $HOST (password requested once)..."
ssh -M -S "$SOCKET" -o ControlPersist=10m -fnNT "$HOST"
ssh -S "$SOCKET" "$HOST" "mkdir -p '$DESTINATION'"
scp -o ControlPath="$SOCKET" \
  "$SOURCE/config_v13_hysteresis.json" \
  "$SOURCE/v13_hysteresis_identification.py" \
  "$SOURCE/requirements-rpi5.txt" \
  "$SOURCE/README.md" \
  "${HOST}:${DESTINATION}/"

ssh -S "$SOCKET" "$HOST" "
set -e
cd '$DESTINATION'
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements-rpi5.txt
fi
.venv/bin/python v13_hysteresis_identification.py self-test
"

echo "V13 hysteresis identification package uploaded and self-tested."
