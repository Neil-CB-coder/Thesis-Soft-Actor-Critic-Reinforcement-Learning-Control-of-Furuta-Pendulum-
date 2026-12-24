# V5 SAC swing-up diagnostic

## What V4 proved

V4 completed 600,000 steps without runtime errors. It did not learn a
downward-start swing-up, but this does not mean the entire policy failed:

- Upright-start training episodes succeeded 94.85% overall and 100% in the
  final 200 episodes.
- Downward-start training episodes succeeded 0%.
- The final deterministic controller came no closer than about 75 degrees from
  upright.
- Mean absolute action was 0.79, 29.06% of actions were at or above 0.95, and
  only 3.38% were inside the conservative directional PWM dead-zone threshold.

The motor command and dead-zone mapping were therefore active. The learned
policy found a repeatable partial-energy oscillation.

## Likely causes addressed in V5

1. V4 fed the network a continuous, unwrapped alpha. Identical physical
   orientations could therefore appear as values separated by 2*pi. V5 wraps
   the physical angle and exposes sin(alpha) and cos(alpha).
2. V4 used cos(alpha) as the only positive swing-up signal. Its slope is zero
   at the exact downward start. V5 adds angular-distance and approximate-energy
   scores so partial progress is visible throughout the swing.
3. V4 jumped early between upright, fully uniform, and downward resets. V5
   expands the reset range gradually through near and middle angle bands.
4. V5 keeps explicit upright and low-velocity bonuses so the same actor is
   rewarded for both reaching and stabilizing the pendulum.
5. Angle and velocity inputs are normalized. The validated XML, asymmetric
   actuator mapping, PWM dead zones, +/-155 degree hard limit, and +/-130 degree
   guard remain unchanged.

## Why this is a diagnostic run

The first run is limited to 120,000 steps and evaluates every 10,000 steps. It
also evaluates upright and middle starts separately. Do not commit to another
600,000-step run until downward evaluation passes the staged gates:

- by 40,000 steps: at least one swing-up or mean closest approach below 65 deg;
- by 80,000 steps: at least 10% deterministic swing-up success;
- by 120,000 steps: at least 30% success and 0.5 s mean balance time;
- throughout: hard theta-limit activation no greater than 5%.

These are continuation gates, not the final thesis acceptance criteria.

## Run

First run the 1,200-step integration smoke test from this folder in the
configured VS Code terminal:

```powershell
& 'C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe' train_sac.py --config configs\sac_v5_smoke.json --output training_runs\v5_smoke_20260909
```

Confirm that the terminal prints `Training complete.` and that the run produces
the main downward evaluation plus upright and middle diagnostic evaluations.
Then start the 120,000-step acceptance-gated run:

```powershell
& 'C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\.venv\Scripts\python.exe' train_sac.py --config configs\sac_v5_diagnostic.json
```

The included VS Code setting points to the already configured interpreter in
the original project. You can instead create a fresh `.venv` here from
`requirements-lock.txt`.

Assess the latest checkpoint from a run directory with:

```powershell
python assess_v5.py <run-directory>
```

The main `evaluation_history.csv` remains a deterministic downward-start test.
`diagnostic_evaluation_history.csv` records upright and middle starts.

## Remaining physical feasibility check

A sinusoidal torque sweep was prepared, but Windows Application Control blocked
MuJoCo's DLL when invoked from the current Codex execution context. Run the
same check from the project VS Code terminal before a long experiment. This
does not invalidate the completed V4 data; it leaves open the separate question
of whether the validated actuator and +/-155 degree arm envelope can produce a
full swing-up under any admissible command sequence.

The same Windows policy blocked Codex's attempt to execute the V5 smoke test.
This is an execution-policy limitation rather than a Python exception produced
by the V5 environment or SAC logic.
