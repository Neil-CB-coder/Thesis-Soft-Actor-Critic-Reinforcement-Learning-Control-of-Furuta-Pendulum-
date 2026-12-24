# V13 actuator-model refinement

This package fits a revised unweighted plant using only the original development data. The first held-out validation is permanently excluded from fitting.

The revised actuator model adds:

- separate rotary-arm friction during powered and zero-PWM periods;
- higher zero-PWM holding friction to represent stiction or electrical/mechanical holding;
- pendulum-joint friction loss in addition to viscous damping;
- a runtime friction-switching specification for later MuJoCo environment integration.

`reserved_validation_v2.json` defines the new unseen validation profile. Do not run it until the revised candidate is frozen.

Run the development fit with:

```powershell
python fit_v13_refined.py
```

Every result remains a development candidate until it passes the newly reserved validation profile.
