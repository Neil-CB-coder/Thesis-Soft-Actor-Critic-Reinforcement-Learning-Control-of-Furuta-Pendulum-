from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from condition_replay import ConditionAwareReplay
from online_update import (
    build_agent,
    conservative_bc_update,
    load_behavior_pool,
)


CONFIG = {
    "environment": {
        "theta_limit_deg": 155.0,
        "theta_velocity_scale_deg_s": 400.0,
        "alpha_velocity_scale_deg_s": 800.0,
    },
    "agent": {
        "hidden_dim": 32,
        "learning_rate": 3e-4,
        "alpha_learning_rate": 3e-4,
        "gamma": 0.998,
        "tau": 0.005,
    },
}


def replay_arrays(count: int):
    rng = np.random.default_rng(9)
    states = rng.normal(0.0, 0.1, size=(count, 5)).astype(np.float32)
    states[:, 1] = 0.0
    states[:, 2] = 1.0
    next_states = states.copy()
    return {
        "states": states,
        "actions": rng.uniform(-0.5, 0.5, size=(count, 1)).astype(np.float32),
        "rewards": rng.normal(size=count).astype(np.float32),
        "next_states": next_states,
        "dones": np.zeros(count, dtype=np.bool_),
    }


class ConservativeUpdateTests(unittest.TestCase):
    def test_behavior_pool_excludes_fast_crossings_and_terminal_rows(self):
        test_temp_root = Path(__file__).resolve().parent / ".test_tmp"
        test_temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_temp_root) as raw_root:
            path = Path(raw_root) / "behavior.npz"
            arrays = replay_arrays(4)
            arrays["states"][1, 4] = 0.5
            arrays["next_states"][1, 4] = 0.5
            arrays["states"][2, 1:3] = [0.0, -1.0]
            arrays["next_states"][2, 1:3] = [0.0, -1.0]
            arrays["dones"][3] = True
            np.savez_compressed(path, **arrays)
            pool, report = load_behavior_pool(
                [path], CONFIG, 20.0, 80.0, 200.0, 200.0
            )
            self.assertEqual(len(pool["states"]), 1)
            self.assertEqual(report["selected_transition_count"], 1)

    def test_conservative_update_is_finite_and_changes_actor(self):
        seed_code_dir = Path(__file__).resolve().parent / "seed_v8_step260000"
        agent = build_agent(CONFIG, seed_code_dir)
        reference_actor = copy.deepcopy(agent.actor)
        reference_actor.requires_grad_(False)
        replay = ConditionAwareReplay(128, 128, 0.5, seed=5)
        arrays = replay_arrays(128)
        replay.simulation.add_arrays(arrays)
        replay.add_condition_arrays("nominal", arrays)
        before = [value.detach().clone() for value in agent.actor.parameters()]
        losses = conservative_bc_update(
            agent,
            replay,
            32,
            {"states": arrays["states"], "actions": arrays["actions"]},
            16,
            0.25,
            2.0,
            10.0,
            0.2,
            5.0,
            reference_actor,
            np.random.default_rng(7),
        )
        self.assertTrue(all(np.isfinite(value) for value in losses.values()))
        self.assertTrue(
            any(
                not np.array_equal(old.cpu().numpy(), new.detach().cpu().numpy())
                for old, new in zip(before, agent.actor.parameters())
            )
        )


if __name__ == "__main__":
    unittest.main()
