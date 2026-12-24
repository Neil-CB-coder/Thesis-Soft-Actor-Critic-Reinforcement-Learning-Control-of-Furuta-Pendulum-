# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.091196 | 0.025563 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.116759 |
| 6 | yes | 0.091179 | 0.025543 | 0.000449 | 0.000113 | 0.000414 | 2/2/3/3/3/33 | 0.116947 |
| 7 | yes | 0.091164 | 0.025526 | 0.000853 | 0.000214 | 0.000787 | 2/2/3/3/3/33 | 0.117116 |
| 8 | yes | 0.091151 | 0.025512 | 0.001216 | 0.000305 | 0.001124 | 2/2/3/3/3/33 | 0.117271 |
| 9 | yes | 0.091143 | 0.025499 | 0.001543 | 0.000386 | 0.001427 | 2/2/3/3/3/33 | 0.117414 |
| 10 | yes | 0.091136 | 0.025488 | 0.001836 | 0.000460 | 0.001700 | 2/2/3/3/3/33 | 0.117542 |

Selected for the next deterministic hardware gate: **u000010**.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
