# V8 payload checkpoint ladder screening

This is an offline policy screen using retained real hardware states. It is not a simulated rollout and does not establish hardware success.

| Updates | Finite | Success MAE | Near-upright MAE | Nominal drift MAE | Guard centering delta | Near-upright guard delta | Reversals seed 13/15 | Screen score |
|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| 5 (reference) | yes | 0.103570 | 0.029424 | 0.000000 | 0.000000 | 0.000000 | 2/2 | 0.132994 |
| 6 | yes | 0.103509 | 0.029424 | 0.000626 | 0.000254 | 0.000973 | 2/2/3/3/3 | 0.133245 |
| 7 | yes | 0.103409 | 0.029424 | 0.001335 | 0.000841 | 0.002601 | 2/2/3/3/3 | 0.133501 |
| 8 | yes | 0.103219 | 0.029424 | 0.002048 | 0.001405 | 0.004047 | 2/2/3/3/3 | 0.133666 |
| 9 | yes | 0.103015 | 0.029424 | 0.002893 | 0.002006 | 0.005691 | 2/2/3/3/3 | 0.133885 |
| 10 | yes | 0.102809 | 0.029424 | 0.003687 | 0.002753 | 0.007224 | 2/2/3/3/3 | 0.134076 |

**No checkpoint passed the promotion screen.** None improved both the full successful trajectories and their near-upright subset relative to u000005.

The selection is a conservative screening result. The safety envelope and deterministic hardware evaluation remain mandatory.
