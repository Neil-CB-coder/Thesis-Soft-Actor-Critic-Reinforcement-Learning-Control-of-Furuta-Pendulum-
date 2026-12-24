# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.105745 | 0.053935 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.159680 |
| 10 | yes | 0.105736 | 0.053935 | 0.002027 | -0.001679 | -0.001746 | 2/2 | 0.160685 |
| 15 | yes | 0.105610 | 0.053935 | 0.008986 | -0.006492 | -0.010043 | 2/2 | 0.164038 |
| 20 | yes | 0.106579 | 0.053935 | 0.017953 | -0.012909 | -0.019120 | 2/2 | 0.169490 |
| 25 | yes | 0.108626 | 0.053935 | 0.026806 | -0.017363 | -0.025968 | 2/4 | 0.175964 |
| 30 | yes | 0.110673 | 0.053935 | 0.034281 | -0.019939 | -0.031167 | 2/4 | 0.181749 |

**No checkpoint passed the promotion screen.** None improved both guard-region and near-upright guard centering within the nominal-drift bound.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
