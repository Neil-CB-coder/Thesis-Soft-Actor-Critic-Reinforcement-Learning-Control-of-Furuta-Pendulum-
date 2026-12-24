# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.105745 | 0.053935 | 0.000000 | 2/2 | 0.159680 |
| 25 | yes | 0.106184 | 0.053935 | 0.008930 | 2/2 | 0.164584 |
| 45 | yes | 0.109668 | 0.053936 | 0.050747 | 2/4 | 0.188978 |
| 65 | yes | 0.112144 | 0.053936 | 0.080739 | 4/4 | 0.206450 |
| 85 | yes | 0.112017 | 0.053939 | 0.093974 | 4/4 | 0.212943 |
| 105 | yes | 0.109491 | 0.053940 | 0.098529 | 4/4 | 0.212695 |

**No checkpoint passed the promotion screen.** None improved both the full successful trajectories and their near-upright subset relative to u000005.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
