# Raspberry Pi 5 actor deployment

The Raspberry Pi runs deterministic V8 actor inference at 100 Hz. The actor is exported to a 255 KB NumPy archive, so this runtime does not require PyTorch, MuJoCo, a replay buffer, or the SAC critics.

The small in-memory history consists only of the previous encoder sample and two filtered velocity values. CSV logs are written after commissioning runs. A large replay buffer will be added only for a later, separately reviewed hardware fine-tuning stage.

## Raspberry Pi OS preparation

Use Raspberry Pi OS 64-bit. Connect the flashed Arduino Nano to a Raspberry Pi USB port. The controller automatically uses a single device found under `/dev/serial/by-id`, `/dev/ttyUSB*`, or `/dev/ttyACM*`. If more than one USB serial device is attached, pass the persistent Nano path with `--port`.

Install runtime packages:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rpi5.txt
```

Run the actor/convention test without hardware:

```bash
.venv/bin/python rpi5_controller_v8.py --mode self-test
```

After `firmware_v8_sac.ino` is installed on the Nano and the motor PSU remains off, run:

```bash
.venv/bin/python rpi5_controller_v8.py --mode monitor --duration 5
```

After encoder monitoring passes, keep the motor PSU physically disconnected and run:

```bash
.venv/bin/python rpi5_controller_v8.py --mode safety-test
```

This interactive test checks that a single test command is cleared by the 60 ms
firmware watchdog, then sends only zero-PWM keepalives while the user moves theta
by hand beyond the 25-degree cutoff. Both checks require the Nano to disarm and
report zero applied PWM. This mode does not run the SAC policy.

After that passes, the isolated powered motor-direction check is:

```bash
.venv/bin/python rpi5_controller_v8.py --mode direction-test
```

Use `--direction-pwm -60` for the reverse check. The program requires the exact
phrase shown in its prompt, performs the normal settled preflight, applies the
selected PWM for 0.20 seconds, and sends `STOP`. A separate host
cutoff stops the test at 8 degrees, while the Nano's watchdog and 25-degree cutoff
remain active. The run is saved under `hardware_logs/direction_test_*.csv`.

The guarded two-second commissioning command is:

```bash
.venv/bin/python rpi5_controller_v8.py --mode policy
```

The controller requires the exact local phrase `RUN V8 COMMISSIONING` before it sends ARM. The Nano independently enforces its command watchdog, PWM cap, and theta cutoff.

During every policy run, pressing Enter in the focused Pi terminal sends `STOP`,
sets PWM to zero, and disarms the Nano. See `SIMULATION_ENVELOPE_DEPLOYMENT.md`
for the separate compiled envelope firmware and fixed `100`, `150`, `200`, and
`255` PWM ramp configurations. The original 60-PWM commissioning build remains
unchanged.
