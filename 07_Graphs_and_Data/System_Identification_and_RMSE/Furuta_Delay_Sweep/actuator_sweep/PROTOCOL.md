# Free-pendulum actuator amplitude sweep

This sweep follows the failed frozen final validation. It is model-development data and must not be presented as an independent validation set.

Each run begins with theta near zero and alpha hanging downward. The pendulum remains free. The firmware applies one 0.15-second pulse and records four seconds at approximately 100 Hz. Absolute theta is limited to 30 degrees.

Collect these six profiles independently, resetting and settling the mechanism before every run:

1. `p60`
2. `n60`
3. `p80`
4. `n80`
5. `p100`
6. `n100`

Directions are interleaved at each amplitude to reduce the chance that temperature or elapsed test time is mistaken for a direction effect.

Use:

```powershell
python actuator_sweep.py collect --profile p60
```

Replace the profile name for each run. After collection, pass the six exact `trial.csv` paths to `python actuator_sweep.py analyze ...`.

If a profile is deliberately repeated, retain every repeat and pass all trial paths to the analysis. The analysis accepts repeats as long as every profile is represented at least once.

The sweep measures powered displacement, settled displacement, peak theta and alpha velocities, and alpha departure from downward. The three amplitudes per direction provide an initial estimate of gain slope and PWM dead zone. They do not by themselves uniquely identify electrical time constants, gearbox backlash, or pulse-history effects.
