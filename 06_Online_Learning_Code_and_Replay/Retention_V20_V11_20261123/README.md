# V20/V11 Retention Package — 2026-11-23

## Purpose

This package implements the replay-retention foundation for thesis Objective 3. It retains prior simulated experience while protecting hardware transitions from both experimental conditions:

- `unweighted_v20`: 10 fresh deterministic V20 trials
- `weighted_v11`: 10 fresh deterministic V11 trials with the 50 g payload at approximately 250 mm from the pendulum hinge
- `v11_simulation`: 90,000 transitions retained from the selected V11 step-240,000 checkpoint

No SAC learning update has been applied in this package. The V20 and V11 deployment actors are unchanged. The `.pt` file is a research seed for the next controlled adaptation stage and is **not** an RPi deployment checkpoint.

## Why a seven-state replay schema is used

V11 was trained with two delayed-command observation entries, while V20 records one. The common replay representation is:

1. normalized theta
2. sine of policy alpha
3. cosine of policy alpha
4. normalized theta velocity
5. normalized policy-alpha velocity
6. pending command 1
7. pending command 2

V11 samples already contain both command-history entries. For V20, the first entry is reconstructed from the previous row's pending-command value and the second is the current row's value. This preserves V20 command history without discarding a V11 observation dimension.

## Retention allocation

The condition-aware replay memory contains:

| Replay group | Protected transitions | Expected samples per 256 batch |
|---|---:|---:|
| V11 simulation history | 90,000 | 128 |
| V20 unweighted hardware | 9,970 | 64 |
| V11 weighted hardware | 9,970 | 64 |

Hardware condition weights are equal. This prevents the more recent condition from replacing or dominating the earlier condition.

## Files

- `retained_hardware_replay_v20_v11.npz`: converted hardware transitions
- `retained_hardware_replay_v20_v11.manifest.json`: provenance, SHA-256 hashes, schema, rewards, and per-episode counts
- `retention_seed_v11_v20_u000000.pt`: no-update condition-aware replay seed based on V11 step 240,000
- `retention_seed_v11_v20_u000000.json`: seed audit and expected batch composition
- `Code/condition_replay.py`: protected condition-aware replay implementation
- `Code/build_retention_dataset.py`: hardware-log conversion and reward reconstruction
- `Code/create_retention_seed.py`: no-update seed builder
- `Code/test_retention_package.py`: package and sampling audit
- `validation_report.json`: independent package test result

## Reward reconstruction

Both hardware conditions use the V11 reward weights and thresholds so transitions have one comparable reward definition. Energy normalization uses each condition's own MuJoCo XML parameters: the nominal model for V20 and the 50 g / 250 mm payload model for V11.

The stored action is the requested policy command. It is not replaced by the applied motor command because the delay queue is explicitly included in the observation.

## Validation result

The package passed checks for:

- 19,940 finite hardware transitions across 20 episodes
- seven-state observations and one-dimensional actions
- exactly 9,970 transitions for each hardware condition
- 90,000 retained simulation transitions
- 100 randomly sampled condition-aware training batches
- zero actor or critic updates at seed creation

## Controlled adaptation result

The offline retention experiment was completed on 2026-11-23. After 2,000 critic-only warm-up updates, four sparse actor-update candidates were evaluated on both simulation conditions. `candidate_u001000_a0125.pt` won the initial five-episode-per-condition screen.

Expanded validation then used 60 candidate episodes and 60 same-seed baseline episodes. The candidate retained 100% capture and 0% theta-limit terminations, but failed the strict unweighted upright holding-time criterion: 6.786 s versus the required 8 s and a 7.157 s baseline. It is therefore not approved for RPi deployment.

See `ADAPTATION_SUMMARY.md`, `Offline_Adaptation_Run_20261123/adaptation_report.json`, and `Deterministic_Validation_20261123/VALIDATION_SUMMARY.md`.

## Targeted refinement result

A subsequent V20 upright behavior-distillation experiment improved expanded unweighted upright balance from 7.157 s to 7.648 s while preserving 100% success, zero theta-limit terminations, and weighted performance. It still failed the predefined 8-second requirement. A parameter line search confirmed that scaling the correction did not close the gap. See `TARGETED_REFINEMENT_SUMMARY.md`.

## Thesis wording boundary

This package is valid evidence that prior-condition transitions were explicitly retained and sampled alongside later-condition transitions. It does not, by itself, prove successful continual adaptation; that requires a documented update run and before/after deterministic evaluation under both conditions.
