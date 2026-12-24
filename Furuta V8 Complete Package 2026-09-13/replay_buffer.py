import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, seed=None):
        if capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive.")

        self.capacity = int(capacity)
        self.position = 0
        self.rng = np.random.default_rng(seed)

        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done,
    ):
        # Copy arrays so later in-place changes outside the buffer do not
        # silently modify stored experience.
        state = np.asarray(state, dtype=np.float32).copy()
        action = np.asarray(action, dtype=np.float32).copy()
        next_state = np.asarray(next_state, dtype=np.float32).copy()
        reward = float(reward)
        done = bool(done)

        if len(self) < self.capacity:
            self.states.append(state)
            self.actions.append(action)
            self.rewards.append(reward)
            self.next_states.append(next_state)
            self.dones.append(done)
        else:
            # Circular overwrite: O(1), unlike pop(0).
            self.states[self.position] = state
            self.actions[self.position] = action
            self.rewards[self.position] = reward
            self.next_states[self.position] = next_state
            self.dones[self.position] = done

        self.position = (self.position + 1) % self.capacity

    def __len__(self):
        return len(self.states)

    def sample(self, batch_size):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if batch_size > len(self):
            raise ValueError(
                "Batch size cannot be larger than the replay buffer."
            )

        indices = self.rng.choice(
            len(self),
            size=batch_size,
            replace=False,
        )

        states = np.asarray(
            [self.states[i] for i in indices],
            dtype=np.float32,
        )

        actions = np.asarray(
            [self.actions[i] for i in indices],
            dtype=np.float32,
        )

        rewards = np.asarray(
            [self.rewards[i] for i in indices],
            dtype=np.float32,
        )

        next_states = np.asarray(
            [self.next_states[i] for i in indices],
            dtype=np.float32,
        )

        dones = np.asarray(
            [self.dones[i] for i in indices],
            dtype=np.float32,
        )

        return states, actions, rewards, next_states, dones

    def state_dict(self):
        """Return all experience and RNG state for an exact training resume."""
        return {
            "capacity": self.capacity,
            "position": self.position,
            "states": self.states,
            "actions": self.actions,
            "rewards": self.rewards,
            "next_states": self.next_states,
            "dones": self.dones,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state):
        self.capacity = int(state["capacity"])
        self.position = int(state["position"])
        self.states = [np.asarray(x, dtype=np.float32) for x in state["states"]]
        self.actions = [np.asarray(x, dtype=np.float32) for x in state["actions"]]
        self.rewards = [float(x) for x in state["rewards"]]
        self.next_states = [
            np.asarray(x, dtype=np.float32) for x in state["next_states"]
        ]
        self.dones = [bool(x) for x in state["dones"]]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = state["rng_state"]

    def latest(self):
        if len(self) == 0:
            raise IndexError("Replay buffer is empty.")

        latest_index = (self.position - 1) % len(self)

        return (
            self.states[latest_index],
            self.actions[latest_index],
            self.rewards[latest_index],
            self.next_states[latest_index],
            self.dones[latest_index],
        )
