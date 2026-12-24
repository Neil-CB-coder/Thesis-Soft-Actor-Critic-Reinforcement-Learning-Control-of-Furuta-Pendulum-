# Authoritative V20 Ratio-1.60 Controller and Upright-Excitation Package

This is the go-to V20 package for subsequent thesis testing. It contains the
unchanged V20 ratio-1.60 single SAC actor and supports both ordinary
deterministic policy evaluation and the upright-excitation delay experiment.
The Nano universal-guard firmware is unchanged.

The experimental mode waits for 0.5 s of quiet upright operation before adding
one deterministic sequence of eight +/-6 PWM pulses. Each pulse lasts four
100-Hz control samples and is followed by 16 samples without excitation. The
normal policy remains active throughout.

Excitation is permanently disabled for the remainder of the episode if any of
these limits are exceeded: 12 deg alpha, 45 deg theta, 120 deg/s theta velocity,
or 120 deg/s alpha velocity. The ordinary 130/155/170 deg theta safety envelope
and Enter emergency stop remain active.

## Upload from Git Bash

```bash
cd "/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/15_V20_Ratio160_Unweighted/05_Upright_Excitation_and_Delay/HARDWARE_DEPLOYMENT_V20_UPRIGHT_EXCITATION"
scp -r raspberry_pi_5_v20_excitation neil@furuta-pi.local:/home/neil/
```

## Raspberry Pi verification

```bash
cd ~/raspberry_pi_5_v20_excitation

~/raspberry_pi_5/.venv/bin/python rpi5_controller_v20_excitation.py \
  --config config_v20_upright_excitation_255pwm_155deg_10s.json \
  --mode self-test

~/raspberry_pi_5/.venv/bin/python rpi5_controller_v20_excitation.py \
  --config config_v20_upright_excitation_255pwm_155deg_10s.json \
  --mode monitor \
  --duration 5
```

## Ordinary deterministic evaluation

Use `policy` mode for the ten-trial unweighted baseline. In this mode the
upright-excitation logic is disabled even though the same controller and
configuration file are used.

```bash
cd ~/raspberry_pi_5_v20_excitation

~/raspberry_pi_5/.venv/bin/python rpi5_controller_v20_excitation.py \
  --config config_v20_upright_excitation_255pwm_155deg_10s.json \
  --mode policy \
  --duration 10
```

At the prompt, type `RUN V20 COMMISSIONING`.

## One excitation episode

```bash
cd ~/raspberry_pi_5_v20_excitation

~/raspberry_pi_5/.venv/bin/python rpi5_controller_v20_excitation.py \
  --config config_v20_upright_excitation_255pwm_155deg_10s.json \
  --mode upright-excitation \
  --duration 10
```

At the prompt, type `RUN V20 UPRIGHT EXCITATION`. Start with one episode and
inspect its result before running the remaining four.

## Retrieve the latest episode with one password entry

```bash
DEST="/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/15_V20_Ratio160_Unweighted/05_Upright_Excitation_and_Delay/HARDWARE_DEPLOYMENT_V20_UPRIGHT_EXCITATION/hardware_logs"
mkdir -p "$DEST"
ssh neil@furuta-pi.local 'cd /home/neil/raspberry_pi_5_v20_excitation/hardware_logs && f=$(ls -1t commissioning_*.csv | head -n 1) && b=${f%.csv} && tar -cf - "$b.csv" "$b.json"' | tar -xf - -C "$DEST"
```

## Analyze retrieved excitation logs

```bash
cd "/c/Users/Neil Christian/Documents/Thesis 2026/Furuta Technical Archive/15_V20_Ratio160_Unweighted/05_Upright_Excitation_and_Delay/HARDWARE_DEPLOYMENT_V20_UPRIGHT_EXCITATION"
python analyze_upright_delay.py \
  --input-dir hardware_logs \
  --output upright_delay_analysis.json
```
