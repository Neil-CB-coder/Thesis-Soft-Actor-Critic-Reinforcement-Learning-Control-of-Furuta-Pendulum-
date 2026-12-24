# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.103570 | 0.029424 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.132994 |
| 6 | yes | 0.103493 | 0.029424 | 0.000573 | 0.000158 | 0.000952 | 2/2/3/3/3 | 0.133204 |
| 7 | yes | 0.103518 | 0.029424 | 0.001026 | 0.000440 | 0.002149 | 2/2/3/3/3 | 0.133455 |
| 8 | yes | 0.103493 | 0.029424 | 0.001477 | 0.000636 | 0.003266 | 2/2/3/3/3 | 0.133656 |
| 9 | yes | 0.103522 | 0.029424 | 0.001938 | 0.000743 | 0.004366 | 2/2/3/3/3 | 0.133915 |
| 10 | yes | 0.103865 | 0.029424 | 0.002358 | 0.000649 | 0.006075 | 2/2/3/3/3 | 0.134468 |

**No checkpoint passed the promotion screen.** None improved both the full successful trajectories and their near-upright subset relative to u000005.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
