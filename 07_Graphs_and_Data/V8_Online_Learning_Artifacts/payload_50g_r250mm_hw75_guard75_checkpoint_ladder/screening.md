# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.105745 | 0.053935 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.159680 |
| 25 | yes | 0.106320 | 0.053935 | 0.011117 | -0.002669 | 0.000189 | 2/2 | 0.165813 |
| 45 | yes | 0.110742 | 0.053935 | 0.053690 | -0.024193 | -0.040741 | 4/4 | 0.191523 |
| 65 | yes | 0.111874 | 0.053937 | 0.084194 | -0.040592 | -0.071589 | 4/4 | 0.207908 |
| 85 | yes | 0.111808 | 0.053938 | 0.097986 | -0.040294 | -0.079724 | 4/4 | 0.214740 |
| 105 | yes | 0.107947 | 0.053940 | 0.099730 | -0.022987 | -0.065659 | 4/4 | 0.211752 |

**No checkpoint passed the promotion screen.** None improved both the full successful trajectories and their near-upright subset relative to u000005.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
