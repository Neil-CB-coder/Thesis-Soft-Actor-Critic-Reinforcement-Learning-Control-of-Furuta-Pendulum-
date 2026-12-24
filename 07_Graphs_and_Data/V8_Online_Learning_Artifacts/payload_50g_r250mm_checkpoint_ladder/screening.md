# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.105745 | 0.053935 | 0.000000 | 2/2 | 0.159680 |
| 30 | yes | 0.106716 | 0.053935 | 0.006607 | 2/2 | 0.163954 |
| 50 | yes | 0.107499 | 0.053935 | 0.049348 | 2/4 | 0.186108 |
| 70 | yes | 0.115510 | 0.053935 | 0.089664 | 4/4 | 0.214278 |
| 90 | yes | 0.113092 | 0.053935 | 0.095037 | 4/4 | 0.214545 |
| 110 | yes | 0.110289 | 0.053935 | 0.094659 | 4/4 | 0.211554 |
| 130 | yes | 0.108892 | 0.053935 | 0.090059 | 4/4 | 0.207857 |

**No checkpoint passed the promotion screen.** None improved both the full successful trajectories and their near-upright subset relative to u000005.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
