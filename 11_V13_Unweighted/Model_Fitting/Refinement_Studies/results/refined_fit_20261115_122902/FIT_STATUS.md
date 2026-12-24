# V13 idle-friction refinement — rejected

This model uses only development calibration records. The previous held-out trial was not used in the numerical fit, but its failure motivated the model structure; it cannot validate this revision.

- powered theta RMSE: 1.596 deg
- powered alpha RMSE: 3.215 deg
- passive theta RMSE: 0.661 deg
- passive alpha RMSE: 2.889 deg
- powered theta friction: 0.00002190
- idle theta friction: 0.00013190
- alpha friction: 0.00087070

Decision: reject this powered-versus-idle friction switch. It improves powered alpha RMSE but slightly worsens powered theta and passive angle RMSE, and its Jacobian condition is substantially poorer than the prior candidate. An explicit idle-friction sweep confirmed that raising the holding friction enough to suppress passive theta motion severely worsens powered theta response.

Next step: test a velocity-dependent Stribeck-style theta friction model using development data only. Keep validation_v2 reserved and unseen.
