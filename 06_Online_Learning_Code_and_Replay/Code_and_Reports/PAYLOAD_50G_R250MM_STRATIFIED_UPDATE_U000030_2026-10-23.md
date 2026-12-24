# V8 Payload Stratified Update u000030 — 50 g at 250 mm

## Motivation

Seeds 13 and 15 reached within 7.82 and 8.09 degrees of upright, while the
u000020 deterministic policy remained 71.02 degrees away. The successful
stochastic runs generated 18 and 12 PWM sign reversals; u000020 generated only
two. Uniform replay gave scarce near-upright transitions too little exposure.

## Sampler

- Single SAC policy retained
- No runtime hybrid control added
- Simulation, nominal, payload, and failure transitions retained
- Overall batch size: 256
- Simulation allocation: 128
- Nominal allocation: 64
- Payload allocation: 64
- Payload near-upright quota: 32
- Payload uniform quota: 32
- Priority definition: transition next state within ±20 degrees upright
- Eligible payload priority pool: 90 of 1,941 transitions

The uniform payload half continues to represent theta-limit failures and other
payload behavior. Priority sampling changes training exposure only; it does not
change the hardware runtime, safety envelope, actor architecture, or firmware.

## Update

- Source checkpoint: `checkpoints/v8_online_payload_50g_r250mm_u000020.pt`
- Source SHA-256: `DDC874F0D9416681D203B84A49309BD02254B3D002282C18524AAB37AFA45C1A`
- Gradient updates: 10
- Effective learning rates: 3e-5
- Mean deterministic action change: 0.0092512
- Maximum deterministic action change: 0.0487040
- All reported losses and alpha values were finite

## Output

- Checkpoint: `checkpoints/v8_online_payload_50g_r250mm_u000030.pt`
- Checkpoint SHA-256: `22419918F5B7DE70E28179DC6228C81E5C2E201DD1F3308A96A320979AEE216B`
- Actor NPZ SHA-256: `A6CA824D5FB6E9AE393DB2AEBB04C84DC88018F6D4FB291DFF0796283A3EEA81`
- Actor JSON SHA-256: `A7CFFAAD36AB3BCBF4B30B483EE509079262F28BE1C5363E8C8852F92DD8B07A`
- Runtime config SHA-256: `49EE11F0F173F0BF93317982074CFB22336B591228B1A46B4B0B7A42ECBA3F22`
- Replay sampler and transition tests: PASS
- Local runtime self-test: PASS

## Deterministic hardware gate

The u000030 evaluation ended at the software theta limit after 1.052 seconds.
Theta ranged from -65.65 to +103.01 degrees, the closest approach to upright
was 71.37 degrees, and no sample entered the ±20 or ±10 degree upright regions.
The policy produced only two PWM sign reversals. The verified terminal sample
was logged without a firmware fault.

This did not improve on u000005, u000010, or u000020. Ten stratified updates
were insufficient to transfer the useful stochastic pumping sequence into the
deterministic mean action. Further immediate hardware collection is paused.
The next training step should be a longer offline stratified block with
intermediate checkpoints and regression checks before another hardware gate.
