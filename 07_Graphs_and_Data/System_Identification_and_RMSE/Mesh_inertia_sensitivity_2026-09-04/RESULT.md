# Mesh inertia sensitivity: not accepted

Uniform-density STL geometry, scaled to the measured masses, was tested as an alternative to the preliminary uniform-rod inertias. Four optimizer starts agreed, but the revised model performed worse on the reversed-pulse challenge.

- Predicted theta shift: -0.024 degrees; measured: +3.753 degrees.
- Theta RMSE: 3.063 degrees (original: 2.936).
- Alpha RMSE: 2.701 degrees (original: 2.086).

The STL-derived properties are assumptions about uniform density, not measured mass properties. No replacement of the original or Desktop V2 model was made. The next proposed diagnostic is to vary the second-pulse delay while holding pulse amplitude and duration fixed. This tests how the residual changes with the measured pendulum state; it does not by itself prove a unique physical cause.

The copied XML is an archival study artifact and retains its package-relative mesh path. Run the original study within the workspace V2 package, which contains the meshes.
