# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.105745 | 0.053935 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.159680 |
| 25 | yes | 0.106125 | 0.053935 | 0.010419 | -0.003303 | -0.002725 | 2/2 | 0.165270 |
| 45 | yes | 0.109404 | 0.053936 | 0.054333 | -0.025128 | -0.046067 | 2/4 | 0.190506 |
| 65 | yes | 0.110147 | 0.053937 | 0.083857 | -0.038608 | -0.073627 | 4/4 | 0.206012 |
| 85 | yes | 0.109365 | 0.053939 | 0.097575 | -0.044217 | -0.085666 | 4/4 | 0.212091 |
| 105 | yes | 0.104632 | 0.053944 | 0.100535 | -0.038878 | -0.082645 | 4/4 | 0.208843 |

**No checkpoint passed the promotion screen.** None improved both guard-region and near-upright guard centering within the nominal-drift bound.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
