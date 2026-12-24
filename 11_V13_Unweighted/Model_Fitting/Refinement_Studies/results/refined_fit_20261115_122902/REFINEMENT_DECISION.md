# Idle-friction refinement decision

## Decision

Reject the separate powered/idle friction switch as the next V13 model structure.

## Evidence

- Powered theta RMSE worsened from 1.543 deg to 1.596 deg.
- Powered alpha RMSE improved from 3.602 deg to 3.215 deg.
- Passive theta RMSE worsened from 0.593 deg to 0.661 deg.
- Passive alpha RMSE worsened from 2.783 deg to 2.889 deg.
- The selected Jacobian condition increased from about 67 to about 539, indicating poorer parameter identifiability.
- A development-only sweep showed that increasing idle friction to 0.016 reduced passive theta RMSE to 0.032 deg but increased powered theta RMSE to 4.462 deg.

The added switch does not resolve the tradeoff. The next refinement should represent velocity-dependent stick-slip behavior rather than command-state-dependent friction alone.
