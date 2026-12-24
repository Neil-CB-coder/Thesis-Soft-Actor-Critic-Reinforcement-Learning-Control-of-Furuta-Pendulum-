# V13 unweighted model fitting

This package fits the current unweighted Furuta plant from the November 2026
hardware calibration logs. Raw hardware logs remain read-only in the thesis
archive. The held-out `validation` profile is not used here.

The fit proceeds in three stages:

1. estimate pendulum damping from six valid motor-off passive-decay trials;
2. estimate direction-specific PWM dead zones from the repeatable 80/100 PWM
   displacement data;
3. jointly fit positive/negative torque gains, arm damping, arm restoring
   stiffness, and Coulomb friction for 0-, 1-, and 2-sample post-telemetry
   delay candidates.

The lowest development cost selects the candidate. It remains a development
model until it passes the reserved hardware validation sequence.

Run from the repository workspace:

```powershell
& "C:\Users\Neil Christian\AppData\Local\Python\bin\python.exe" `
  .\v13_model_fit\fit_v13_model.py
```

