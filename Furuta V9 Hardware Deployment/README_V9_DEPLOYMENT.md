# Furuta V9 Raspberry Pi deployment

This package deploys the completed V9 single-SAC policy without changing the
Arduino Nano protocol or safety firmware. Keep the existing V8 Pi directory as
a rollback; transfer `raspberry_pi_5_v9` to a new directory on the Pi.

## Nano firmware compatibility

No Nano reflash is required when the connected board reports
`V8_SAC_HW_ENVELOPE_V2`. V9 uses the same 115200-baud protocol, 100 Hz telemetry,
signed PWM range, encoder fields, ARM/STOP commands, and fault codes.

The unchanged reference image is
`nano_firmware_unchanged/firmware_v8_sac_envelope.ino` with SHA-256:

`67B8BB42F4EC26F3932D49544CDF9C9417A8772BB11B5717748CADCBBC104739`

It retains the 60 ms command watchdog, independent 110-degree theta cutoff,
255 PWM hardware limit, safe-start check, and STOP acknowledgement.

## V9 policy

- Checkpoint: step 180000
- Controller: one deterministic SAC actor; no capture controller or action slew
  postprocessor
- Observation: theta, sine/cosine of alpha, theta velocity, alpha velocity
- Normalization: 100 degrees, 400 degrees/s, and 1600 degrees/s
- Host safety cutoff: 80 degrees in stage 1, then 100 degrees
- Nano safety cutoff: 110 degrees

The trained simulation evaluation completed 10/10 swing-ups. The final policy
is exported as `actor_v9_step180000.npz` and does not require PyTorch on the Pi.

Follow `raspberry_pi_5_v9/README_RPI5_V9.md` for transfer, validation, and staged
commissioning commands.
