# Reserved V13 validation V2

This package is tied to frozen development candidate
`memory_fit_20261115_143432`. Run the powered validation profile once only.
Do not use its result to refit this frozen candidate.

The Nano firmware remains `FURUTA_SAC_UNIVERSAL_GUARD_V1`. The software theta
cutoff is +/-30 degrees and the largest requested pulse is 95 PWM.

## Upload from Windows Git Bash

```bash
cd "/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/11_V13_Unweighted/Hysteresis_Identification/Validation_V2"
bash deploy_validation_v2.sh
```

## Motor-off check on the Raspberry Pi

```bash
cd ~/raspberry_pi_5_v13_hysteresis
.venv/bin/python v13_validation_v2.py --config config_v13_validation_v2.json monitor --duration 5
```

Proceed only if theta is near zero, alpha is near +/-180 degrees, PWM is zero,
and `fault=NONE`.

## One-time powered validation

```bash
.venv/bin/python v13_validation_v2.py --config config_v13_validation_v2.json record --profile validation_v2_reserved
```

Type `RUN V13 VALIDATION V2` when prompted. Keep the terminal focused and press
Enter for emergency stop.

## Retrieve from Windows Git Bash

```bash
cd "/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/11_V13_Unweighted/Hysteresis_Identification/Validation_V2"
mkdir -p Hardware_Logs
scp -r neil@furuta-pi.local:/home/neil/raspberry_pi_5_v13_hysteresis/validation_v2_logs/* Hardware_Logs/
```
