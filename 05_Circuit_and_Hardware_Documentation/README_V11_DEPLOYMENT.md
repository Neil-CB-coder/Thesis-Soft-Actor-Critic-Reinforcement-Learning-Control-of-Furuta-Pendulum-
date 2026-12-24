# Furuta V11 delay-aware hardware deployment

This package deploys the deterministic 240,000-step V11 single-SAC actor. It
does not add a balancing controller, action-slew hybrid, or policy switch.

## Validated plant condition

V11 was trained for the fitted 50 g payload mounted 250 mm from the pendulum
hinge. A 20-episode deterministic cross-model test on the nominal no-payload
plant produced 0% swing-up success. Therefore this package must currently be
treated as payload-specific; it is not validated for unloaded operation.

## Safety envelope

- The full policy logs entry into the training guard region at `|theta| >= 130 deg`.
- The Raspberry Pi sends `STOP` and verifies disarmed/PWM-zero telemetry at
  `|theta| >= 155 deg`.
- The Nano independently sets `FAULT_THETA_LIMIT`, disarms, and drives PWM to
  zero at `|theta| >= 170 deg`.
- The Nano also retains the 60 ms command watchdog, encoder-fault stop, command
  validation, safe-start check, and hard `+/-255` PWM clamp.

The 130-degree threshold is diagnostic only. It does not blend or replace the
SAC action. The 155- and 170-degree thresholds are independent stop layers.

## Delay-aware observation

The actor has seven inputs:

1. normalized theta
2. `sin(alpha)`
3. `cos(alpha)`
4. normalized theta velocity
5. normalized alpha velocity
6. oldest pending normalized command
7. newest pending normalized command

The Pi initializes both pending commands to zero and advances the two-command
queue after each command is sent, matching the V11 training environment.

## Files

- `raspberry_pi_5_v11/rpi5_controller_v11.py`: Pi runtime
- `raspberry_pi_5_v11/actor_v11_step240000.npz`: exported actor
- `raspberry_pi_5_v11/actor_v11_step240000.json`: actor metadata
- `nano_firmware_universal/firmware_furuta_sac_universal_guard/`: Nano sketch
- `universal_switching_configs/`: V8 configs that accept the same firmware
- `SHA256_MANIFEST.csv`: transfer-integrity hashes

## Commissioning stages

| Stage | PWM cap | Pi theta STOP | Duration |
|---|---:|---:|---:|
| 1 | 100 | 30 deg | 2 s |
| 2 | 150 | 60 deg | 3 s |
| 3 | 200 | 110 deg | 4 s |
| Full | 255 | 155 deg | 10 s |

The Nano hard cutoff remains 170 degrees in every stage.

## Required order

1. Upload `firmware_furuta_sac_universal_guard.ino` to the Nano once.
2. Transfer `raspberry_pi_5_v11` to `/home/neil/raspberry_pi_5_v11`.
3. Keep the motor PSU disconnected and run the self-test, monitor, and safety test.
4. Reconnect the PSU only after those tests pass, then begin at Stage 1.
5. Keep the terminal focused; pressing Enter requests and verifies an emergency stop.

## Git Bash transfer

```bash
scp -r "/c/Users/Neil Christian/Documents/Codex/2026-09-03/i-w/HARDWARE_DEPLOYMENT_V11/raspberry_pi_5_v11" neil@furuta-pi.local:/home/neil/
scp "/c/Users/Neil Christian/Documents/Codex/2026-09-03/i-w/HARDWARE_DEPLOYMENT_V11/universal_switching_configs/"*.json neil@furuta-pi.local:/home/neil/raspberry_pi_5/
```

## Raspberry Pi checks

```bash
cd ~/raspberry_pi_5_v11
python3 -m venv .venv
.venv/bin/pip install -r requirements-rpi5.txt
.venv/bin/python rpi5_controller_v11.py --config config_v11_stage1_100pwm_30deg_2s.json --mode self-test
.venv/bin/python rpi5_controller_v11.py --config config_v11_stage1_100pwm_30deg_2s.json --mode monitor --duration 5
.venv/bin/python rpi5_controller_v11.py --config config_v11_full_255pwm_155deg_10s.json --mode safety-test
```

The safety test explicitly requires the motor PSU to remain disconnected.

## First powered run

```bash
cd ~/raspberry_pi_5_v11
.venv/bin/python rpi5_controller_v11.py --config config_v11_stage1_100pwm_30deg_2s.json --mode policy
```

Type `RUN V11 COMMISSIONING` only after the apparatus and PSU are ready.

## Switching policies without reflashing the Nano

Use V8 only with the payload removed:

```bash
cd ~/raspberry_pi_5
.venv/bin/python rpi5_controller_v8.py --config config_v8_unweighted_universal_255pwm_100deg_4s.json --mode policy
```

Use V11 only with the 50 g payload installed 250 mm from the hinge:

```bash
cd ~/raspberry_pi_5_v11
.venv/bin/python rpi5_controller_v11.py --config config_v11_full_255pwm_155deg_10s.json --mode policy
```

After changing the payload, power down the motor, mechanically inspect and
realign the apparatus, and run monitor/preflight before the next powered run.
