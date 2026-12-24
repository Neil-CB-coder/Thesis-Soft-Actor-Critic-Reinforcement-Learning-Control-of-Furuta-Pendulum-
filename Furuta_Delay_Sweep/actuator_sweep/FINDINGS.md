# Actuator amplitude-sweep findings

Seven independent single-pulse trials were collected with the pendulum free. The -60 profile was repeated because its first response was unusually small; the repeat produced no measurable theta motion. Both results are retained.

| PWM | Settled theta shift | Peak theta speed | Peak alpha speed |
|---:|---:|---:|---:|
| +60 | +2.725 deg | 21.152 deg/s | 20.277 deg/s |
| -60, trial 1 | -0.527 deg | 7.753 deg/s | 8.159 deg/s |
| -60, trial 2 | 0.000 deg | 0.000 deg/s | 2.133 deg/s |
| +80 | +6.328 deg | 42.663 deg/s | 43.495 deg/s |
| -80 | -5.801 deg | 43.059 deg/s | 47.991 deg/s |
| +100 | +11.514 deg | 70.060 deg/s | 77.143 deg/s |
| -100 | -10.457 deg | 72.099 deg/s | 81.178 deg/s |

Linear fits of direction-aligned settled displacement above the low-PWM region give:

- positive slope: 0.21973 deg/PWM; estimated zero-response intercept at 48.8 PWM; R-squared 0.9893
- negative slope: 0.25684 deg/PWM; estimated zero-response intercept at 58.7 PWM; R-squared 0.9962

The effective breakaway threshold is direction dependent, while the responses at 80 and 100 PWM are much closer between directions. A constant torque gain, or even two constant direction gains, cannot represent this behavior across amplitudes. The next actuator model should apply separate positive and negative dead zones before the torque gains and retain the coupled free-pendulum dynamics.

These trials are model-development data collected after the failed final validation. They cannot serve as the next final validation set.
