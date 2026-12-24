#!/usr/bin/env bash
set -euo pipefail

SOURCE="/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/11_V13_Unweighted/Hysteresis_Identification/Validation_V2"
REMOTE="/home/neil/raspberry_pi_5_v13_hysteresis"

test -f "$SOURCE/v13_validation_v2.py"
test -f "$SOURCE/config_v13_validation_v2.json"

tar -C "$SOURCE" -cf - \
  v13_validation_v2.py \
  config_v13_validation_v2.json \
| ssh neil@furuta-pi.local "
    set -e
    test -f '$REMOTE/v13_hysteresis_identification.py'
    test -x '$REMOTE/.venv/bin/python'
    tar -C '$REMOTE' -xf -
    cd '$REMOTE'
    .venv/bin/python v13_validation_v2.py --config config_v13_validation_v2.json self-test
  "

echo "Validation V2 runner uploaded and self-tested."
