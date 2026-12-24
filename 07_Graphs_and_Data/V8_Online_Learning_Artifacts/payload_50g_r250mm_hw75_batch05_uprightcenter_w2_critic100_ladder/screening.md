# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.103570 | 0.029424 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.132994 |
| 10 | yes | 0.103191 | 0.029424 | 0.001619 | 0.003102 | 0.003064 | 2/2/3/3/3 | 0.133424 |
| 15 | yes | 0.103162 | 0.029424 | 0.003626 | 0.005745 | 0.005064 | 2/2/3/3/3 | 0.134399 |
| 20 | yes | 0.103497 | 0.029424 | 0.006683 | 0.008446 | 0.008947 | 2/2/3/3/3 | 0.136262 |
| 25 | yes | 0.104170 | 0.029424 | 0.010971 | 0.009519 | 0.007395 | 2/2/3/3/3 | 0.139079 |
| 30 | yes | 0.105035 | 0.029424 | 0.015003 | 0.010980 | 0.009144 | 2/2/3/3/5 | 0.141961 |

Selected for the next deterministic hardware gate: **u000020**.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
