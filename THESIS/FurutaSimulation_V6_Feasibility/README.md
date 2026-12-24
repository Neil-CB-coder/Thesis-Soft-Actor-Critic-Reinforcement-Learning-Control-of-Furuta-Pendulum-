# Furuta V6 feasibility analysis

This folder preserves the V5 validated model and tests whether a safe command
sequence can swing the simulated pendulum from downward to upright before any
further SAC training.

The XML and actuator map are byte-for-byte copies of the V5 frozen artifacts.
Parameter sensitivity is applied in memory; the XML is never rewritten.

`furuta_env.py` corrects the V5 pendulum energy calculation by including the
pendulum centre-of-mass inertia specified in the XML.  For the validated model:

- hinge inertia: 0.00057624 kg m^2
- gravitational energy scale m g l: about 0.02884 J
- downward-to-upright potential-energy increase: about 0.05768 J
- small-angle natural frequency: about 7.07 rad/s (1.13 Hz)

`optimize_feasibility.py` uses a reproducible cross-entropy search over
piecewise-constant normalized PWM commands.  It enforces the existing 155
degree hard arm limit and penalizes motion approaching the guard.

Results are saved under `results/` as JSON summaries and CSV traces.  A result
from a modified parameter scale is diagnostic evidence only; it does not
replace the independently validated model.
