from __future__ import annotations

import unittest
import numpy as np

from condition_replay import ConditionAwareReplay


def arrays(start: int, count: int):
    values = np.arange(start, start + count, dtype=np.float32)
    return {
        "states": np.repeat(values[:, None], 5, axis=1),
        "actions": values[:, None],
        "rewards": values,
        "next_states": np.repeat((values + 1)[:, None], 5, axis=1),
        "dones": np.zeros(count, dtype=np.bool_),
    }


class ReplayTests(unittest.TestCase):
    def test_protected_conditions_and_mixed_sample(self):
        replay = ConditionAwareReplay(100, 10, 0.5, seed=7)
        replay.simulation.add_arrays(arrays(0, 100))
        replay.add_condition_arrays("nominal", arrays(1000, 30))
        replay.add_condition_arrays("payload_1", arrays(2000, 5))
        self.assertEqual(replay.condition_counts(), {"nominal": 10, "payload_1": 5})
        sample = replay.sample(20)
        self.assertEqual(sample[0].shape, (20, 5))
        rewards = sample[2]
        self.assertEqual(int(np.sum(rewards < 1000)), 10)
        self.assertEqual(int(np.sum((rewards >= 1000) & (rewards < 2000))), 5)
        self.assertEqual(int(np.sum(rewards >= 2000)), 5)
        restored = ConditionAwareReplay.from_state_dict(replay.state_dict())
        self.assertEqual(restored.condition_counts(), replay.condition_counts())

    def test_near_upright_priority_quota_retains_uniform_mixture(self):
        replay = ConditionAwareReplay(100, 100, 0.5, seed=11)
        replay.simulation.add_arrays(arrays(0, 100))
        nominal = arrays(1000, 20)
        payload = arrays(2000, 20)
        payload["next_states"][:, 1] = 0.0
        payload["next_states"][:, 2] = -1.0
        payload["next_states"][:3, 2] = 1.0
        replay.add_condition_arrays("nominal", nominal)
        replay.add_condition_arrays("payload", payload)
        details = replay.configure_near_upright_priority(
            "payload", fraction=0.5, upright_deg=20.0
        )
        self.assertEqual(details["priority_pool_count"], 3)
        sample = replay.sample(20)
        rewards = sample[2]
        payload_rewards = rewards[rewards >= 2000]
        priority_rewards = payload_rewards[payload_rewards < 2003]
        self.assertGreaterEqual(len(priority_rewards), 2)
        self.assertEqual(int(np.sum(rewards < 1000)), 10)
        self.assertEqual(int(np.sum((rewards >= 1000) & (rewards < 2000))), 5)
        self.assertEqual(len(payload_rewards), 5)

    def test_hardware_dominant_fraction_is_serialized_and_sampled(self):
        replay = ConditionAwareReplay(100, 100, 0.5, seed=17)
        replay.simulation.add_arrays(arrays(0, 100))
        replay.add_condition_arrays("nominal", arrays(1000, 20))
        replay.add_condition_arrays("payload", arrays(2000, 20))
        replay.set_simulation_batch_fraction(0.25)
        sample = replay.sample(20)
        rewards = sample[2]
        self.assertEqual(int(np.sum(rewards < 1000)), 5)
        self.assertEqual(int(np.sum((rewards >= 1000) & (rewards < 2000))), 8)
        self.assertEqual(int(np.sum(rewards >= 2000)), 7)
        restored = ConditionAwareReplay.from_state_dict(replay.state_dict())
        self.assertEqual(restored.simulation_batch_fraction, 0.25)

    def test_explicit_condition_weights_control_non_simulation_allocation(self):
        replay = ConditionAwareReplay(100, 100, 0.25, seed=23)
        replay.simulation.add_arrays(arrays(0, 100))
        replay.add_condition_arrays("elite", arrays(1000, 20))
        replay.add_condition_arrays("failure", arrays(2000, 20))
        replay.add_condition_arrays("nominal", arrays(3000, 20))
        replay.add_condition_arrays("payload", arrays(4000, 20))
        normalized = replay.configure_condition_sampling_weights({
            "nominal": 0.5,
            "elite": 0.25,
            "payload": 0.125,
            "failure": 0.125,
        })
        self.assertEqual(normalized["nominal"], 0.5)
        _, _, rewards, _, _ = replay.sample(256)
        self.assertEqual(int(np.sum(rewards < 1000)), 64)
        self.assertEqual(int(np.sum((rewards >= 1000) & (rewards < 2000))), 48)
        self.assertEqual(int(np.sum((rewards >= 2000) & (rewards < 3000))), 24)
        self.assertEqual(int(np.sum((rewards >= 3000) & (rewards < 4000))), 96)
        self.assertEqual(int(np.sum(rewards >= 4000)), 24)
        restored = ConditionAwareReplay.from_state_dict(replay.state_dict())
        self.assertEqual(restored.condition_sampling_weights, normalized)


if __name__ == "__main__":
    unittest.main()

