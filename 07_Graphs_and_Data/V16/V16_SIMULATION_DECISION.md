# V16 simulation decision

Date: 2026-11-16

## Decision

Freeze `step_000030000.pt` as the V16 simulation-selected unweighted candidate. Do not use the 90k checkpoint, and do not resume this pilot blindly.

V16 remains **hardware validation pending**. The simulation results justify staged commissioning, not a claim of hardware improvement.

## Why V14 and V15 failed

The proven V8 step-260000 actor was tested under isolated plant-model changes using matched downward starts.

- V8 reference model: 100% swing-up.
- Full V13/V15 corrected model: 0% swing-up.
- Corrected motor map only: 100%.
- Corrected alpha passive dynamics only: 100%.
- Corrected theta passive dynamics only: 0%.
- Corrected actuator lag only: 0%.
- Full corrected model with actuator lag removed: 100%.
- Full corrected model with theta passive changes removed: 100%.

Focused tests showed that the increased theta damping was the harmful theta-passive term. The full corrected model recovered 100% swing-up when its actuator time constant was limited to 18, 36, or 54 ms, but failed at the fitted 72 ms value.

The development-fit profile supported the higher theta damping, but the lag estimate was weak: at the fitted damping, changing lag from 2 ms to 72 ms changed normalized development cost only from 2.7645 to 2.7183 (about 1.7%). Because 72 ms also crossed a sharp policy-failure boundary and the complete V13 model failed its held-out validation, V16 uses an 18 ms nominal lag and randomizes only from 2 to 54 ms.

## V16 design

- One five-state SAC policy; no runtime hybrid controller.
- Actor initialized from the hardware-proven V8 step-260000 checkpoint.
- Fresh replay buffer and fresh critics.
- Corrected motor map and higher identified arm damping retained.
- Nominal actuator lag: 18 ms.
- Randomized actuator lag: 2–54 ms.
- V11-style capture/stability and action-change reward terms target balance jitter.
- Actor updates delayed until step 20k.
- Conservative actor learning rate, anchor loss, and action-MSE projection preserve swing-up.
- Safety limits: 130° soft guard, 155° software termination, 170° Nano firmware cutoff.

## Preflight result

Before learning, the unchanged V8 actor was evaluated on the V16 plant:

| Condition | Episodes | Swing-up success | Mean swing-up | Mean balance |
|---|---:|---:|---:|---:|
| Nominal | 30 | 100% | 1.835 s | 5.325 s |
| Full narrow randomization | 100 | 98% | 1.791 s (successes) | 5.439 s |

This passed the required 95% nominal swing-up gate.

## Training stop and checkpoint selection

The pilot was stopped after the 90k evaluation because nominal balance fell to 2.74 s in the scheduled evaluation and theta-limit terminations rose to 30%. All numbered checkpoints were retained.

Matched-seed selection then compared V8 and V16 checkpoints on 15 nominal and 20 randomized downward starts per checkpoint. The selected 30k result was:

| Metric | V8 nominal | V16-30k nominal | Change |
|---|---:|---:|---:|
| Swing-up success | 100% | 100% | unchanged |
| Mean balance time | 5.620 s | 6.562 s | +16.8% |
| Theta-limit termination | 6.67% | 0% | improved |
| Mean maximum absolute theta | 106.90° | 90.42° | -15.4% |
| Post-swing alpha-error RMS | 3.293° | 2.675° | -18.8% |
| Post-swing alpha-dot RMS | 26.81°/s | 18.82°/s | -29.8% |
| Post-swing theta-dot RMS | 80.73°/s | 62.53°/s | -22.5% |
| Post-swing action-delta RMS | 0.04778 | 0.01778 | -62.8% |

The randomized comparison is a caution: V16-30k retained 100% swing-up but its mean balance time was 5.548 s versus V8's 6.066 s, and its post-swing motion/action metrics were worse. Therefore 30k is selected for the **current calibrated nominal plant**, while V8 remains the robustness reference.

## Next authorized step

Use the staged hardware package in `HARDWARE_DEPLOYMENT_V16`:

1. Upload and verify the current universal Nano firmware/calibration.
2. Run V16 self-test and a five-second motor-off monitor.
3. Stage 1: 100 PWM, ±30°, 2 s.
4. Stage 2: 150 PWM, ±60°, 3 s only if Stage 1 is normal.
5. Stage 3: 200 PWM, ±110°, 4 s only if Stage 2 is normal.
6. Full: 255 PWM, ±155°, 10 s only after all previous stages pass.
7. Compare hardware logs against the V8 baseline using swing-up success/time, balance time, alpha/alpha-dot RMS, theta excursion, action delta, and termination cause.

Do not skip directly to the full stage; V16 has not yet been observed on hardware.

