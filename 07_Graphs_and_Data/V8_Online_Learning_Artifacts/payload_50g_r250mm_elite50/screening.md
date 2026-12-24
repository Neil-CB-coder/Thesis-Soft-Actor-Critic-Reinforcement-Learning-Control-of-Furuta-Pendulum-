# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.103570 | 0.029424 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.132994 |
| 10 | yes | 0.103865 | 0.029424 | 0.002358 | 0.000649 | 0.006075 | 2/2/3/3/3 | 0.134468 |
| 15 | yes | 0.104765 | 0.029424 | 0.005454 | -0.000365 | 0.013350 | 2/2/3/3/3 | 0.136916 |
| 20 | yes | 0.104831 | 0.029424 | 0.008768 | 0.000873 | 0.021831 | 2/2/3/3/3 | 0.138638 |
| 25 | yes | 0.104603 | 0.029424 | 0.011327 | 0.003105 | 0.030898 | 2/2/3/3/3 | 0.139690 |
| 30 | yes | 0.104193 | 0.029424 | 0.013186 | 0.005687 | 0.038241 | 2/2/3/3/3 | 0.140209 |

**No checkpoint passed the promotion screen.** None improved both the full successful trajectories and their near-upright subset relative to u000005.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
