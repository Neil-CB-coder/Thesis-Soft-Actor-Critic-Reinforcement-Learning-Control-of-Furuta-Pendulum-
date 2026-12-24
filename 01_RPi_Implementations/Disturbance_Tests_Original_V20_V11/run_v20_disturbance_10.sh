#!/usr/bin/env bash

# Original-V20 unweighted disturbance dataset: ten valid +80 PWM pulses and
# ten valid -80 PWM pulses. Failed preflight/no-pulse attempts are retained in
# invalid_no_pulse and do not consume one of the ten valid trials.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"
CONTROLLER="$ROOT/raspberry_pi_5_v20_disturbance/rpi5_controller_v20_disturbance.py"
CONFIG="$ROOT/raspberry_pi_5_v20_disturbance/config_v20_disturbance_5x80pwm_100ms_25s.json"
LOG_DIR="$ROOT/raspberry_pi_5_v20_disturbance/hardware_logs"
SESSION_DIR="$LOG_DIR/disturbance_5x80pwm_100ms_25s_$(date +%Y%m%d_%H%M%S)"

if [[ ! -x "$PYTHON" ]]; then
    echo "Missing $PYTHON"
    echo "Create the shared environment first: python3 -m venv .venv"
    exit 1
fi

mkdir -p "$SESSION_DIR/positive_80pwm" "$SESSION_DIR/negative_80pwm" \
    "$SESSION_DIR/invalid_no_pulse"

attempt=0
for trial in $(seq 1 10); do
    for pulse in 80 -80; do
        valid=0
        while (( valid == 0 )); do
            attempt=$((attempt + 1))
            if (( pulse > 0 )); then
                direction="positive"
                destination="$SESSION_DIR/positive_80pwm"
            else
                direction="negative"
                destination="$SESSION_DIR/negative_80pwm"
            fi

            echo
            echo "========== V20 UNWEIGHTED ${direction^^} TRIAL $trial OF 10: ${pulse} PWM =========="
            echo "Attempt $attempt. The controller will wait for Enter before preflight."

            mkdir -p "$LOG_DIR"
            marker=$(mktemp "$ROOT/.v20_disturbance_marker.XXXXXX")
            "$PYTHON" "$CONTROLLER" \
                --config "$CONFIG" \
                --mode disturbance \
                --disturbance-pwm "$pulse" \
                --duration 25 \
                --enter-to-arm
            status=$?

            json=$(find "$LOG_DIR" -maxdepth 1 -type f \
                -name 'commissioning_*.json' -newer "$marker" -print | sort | tail -n 1)
            rm -f "$marker"

            if [[ -z "$json" ]]; then
                echo "No new JSON log was written (controller status $status)."
                echo "This did not count. Inspect, realign, and press Enter at the retry prompt."
                continue
            fi

            sequence_complete=$("$PYTHON" -c \
                'import json,sys; s=json.load(open(sys.argv[1])).get("disturbance_summary",{}); print(1 if s.get("complete",False) and int(s.get("completed_pulses",0)) >= 5 else 0)' \
                "$json")
            base="${json%.json}"
            timestamp="$(basename "$base")"
            timestamp="${timestamp#commissioning_}"
            trial_id=$(printf '%02d' "$trial")
            attempt_id=$(printf '%02d' "$attempt")

            if [[ "$sequence_complete" == "1" ]]; then
                newbase="$destination/v20_unweighted_${direction}_trial_${trial_id}_${timestamp}"
                valid=1
                echo "Valid ${direction} five-pulse sequence recorded."
            else
                newbase="$SESSION_DIR/invalid_no_pulse/v20_unweighted_${direction}_attempt_${attempt_id}_${timestamp}"
                echo "Fewer than five pulses completed; attempt retained as invalid and the same direction will retry."
            fi

            [[ -f "$base.csv" ]] && mv "$base.csv" "$newbase.csv"
            mv "$json" "$newbase.json"
            echo "Final log location: $newbase.csv and $newbase.json"
        done
    done
done

echo
echo "V20 dataset complete: 10 valid +80 PWM and 10 valid -80 PWM trials."
echo "Separated logs: $SESSION_DIR"
