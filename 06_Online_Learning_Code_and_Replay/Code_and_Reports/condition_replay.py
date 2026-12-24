"""Condition-aware replay storage for continual Furuta hardware adaptation."""

from __future__ import annotations

import numpy as np


FIELDS = ("states", "actions", "rewards", "next_states", "dones")


class Reservoir:
    """Fixed-capacity unbiased reservoir with serializable RNG state."""

    def __init__(self, capacity: int, seed: int):
        if capacity <= 0:
            raise ValueError("Reservoir capacity must be positive")
        self.capacity = int(capacity)
        self.seen = 0
        self.rng = np.random.default_rng(seed)
        self.data: dict[str, list] = {name: [] for name in FIELDS}

    def __len__(self):
        return len(self.data["rewards"])

    def add(self, state, action, reward, next_state, done):
        item = {
            "states": np.asarray(state, dtype=np.float32).copy(),
            "actions": np.asarray(action, dtype=np.float32).copy(),
            "rewards": float(reward),
            "next_states": np.asarray(next_state, dtype=np.float32).copy(),
            "dones": bool(done),
        }
        self.seen += 1
        if len(self) < self.capacity:
            for name in FIELDS:
                self.data[name].append(item[name])
            return
        replacement = int(self.rng.integers(0, self.seen))
        if replacement < self.capacity:
            for name in FIELDS:
                self.data[name][replacement] = item[name]

    def add_arrays(self, arrays: dict[str, np.ndarray]):
        count = len(arrays["rewards"])
        if any(len(arrays[name]) != count for name in FIELDS):
            raise ValueError("Replay arrays have inconsistent lengths")
        for index in range(count):
            self.add(*(arrays[name][index] for name in FIELDS))

    def _sample_indices(self, indices: np.ndarray):
        return tuple(
            np.asarray([self.data[name][i] for i in indices], dtype=np.float32)
            for name in FIELDS
        )

    def sample(self, count: int, rng: np.random.Generator):
        if count < 0:
            raise ValueError("Sample count cannot be negative")
        if count == 0:
            return None
        if not len(self):
            raise ValueError("Cannot sample an empty reservoir")
        indices = rng.choice(len(self), size=count, replace=count > len(self))
        return self._sample_indices(indices)

    def sample_with_priority_pool(
        self,
        count: int,
        rng: np.random.Generator,
        priority_indices: np.ndarray,
        priority_fraction: float,
    ):
        """Mix a fixed priority quota with an unbiased full-reservoir sample."""
        priority_indices = np.asarray(priority_indices, dtype=np.int64)
        if priority_indices.ndim != 1 or not len(priority_indices):
            raise ValueError("Priority pool must contain at least one index")
        if np.any(priority_indices < 0) or np.any(priority_indices >= len(self)):
            raise ValueError("Priority pool contains an invalid reservoir index")
        if not 0.0 < priority_fraction <= 1.0:
            raise ValueError("priority_fraction must be in (0, 1]")
        priority_count = min(count, int(round(count * priority_fraction)))
        uniform_count = count - priority_count
        priority = rng.choice(
            priority_indices,
            size=priority_count,
            replace=priority_count > len(priority_indices),
        )
        uniform = rng.choice(
            len(self),
            size=uniform_count,
            replace=uniform_count > len(self),
        )
        indices = np.concatenate((priority, uniform))
        return self._sample_indices(indices[rng.permutation(count)])

    def state_dict(self):
        return {
            "capacity": self.capacity,
            "seen": self.seen,
            "rng_state": self.rng.bit_generator.state,
            "data": self.data,
        }

    @classmethod
    def from_state_dict(cls, state):
        result = cls(int(state["capacity"]), seed=0)
        result.seen = int(state["seen"])
        result.data = state["data"]
        result.rng.bit_generator.state = state["rng_state"]
        return result


class ConditionAwareReplay:
    """Mix a protected simulation reservoir with protected hardware conditions."""

    def __init__(
        self,
        simulation_capacity: int,
        condition_capacity: int,
        simulation_batch_fraction: float,
        seed: int,
    ):
        if not 0.0 < simulation_batch_fraction < 1.0:
            raise ValueError("simulation_batch_fraction must be in (0, 1)")
        self.simulation = Reservoir(simulation_capacity, seed + 1)
        self.condition_capacity = int(condition_capacity)
        self.simulation_batch_fraction = float(simulation_batch_fraction)
        self.conditions: dict[str, Reservoir] = {}
        self.rng = np.random.default_rng(seed)
        self.priority_sampling: dict | None = None
        self.condition_sampling_weights: dict[str, float] | None = None

    def set_simulation_batch_fraction(self, fraction: float) -> None:
        """Change the retained-simulation quota for subsequent replay samples."""
        if not 0.0 < fraction < 1.0:
            raise ValueError("simulation_batch_fraction must be in (0, 1)")
        self.simulation_batch_fraction = float(fraction)

    def configure_near_upright_priority(
        self,
        condition: str,
        fraction: float,
        upright_deg: float,
    ) -> dict:
        """Reserve part of one condition's allocation for near-upright outcomes."""
        if condition not in self.conditions or not len(self.conditions[condition]):
            raise ValueError(f"Priority condition is unavailable: {condition}")
        if not 0.0 < fraction <= 1.0:
            raise ValueError("Priority fraction must be in (0, 1]")
        if not 0.0 < upright_deg < 180.0:
            raise ValueError("Priority upright angle must be in (0, 180) degrees")
        bucket = self.conditions[condition]
        next_states = np.asarray(bucket.data["next_states"], dtype=np.float32)
        if next_states.ndim != 2 or next_states.shape[1] < 3:
            raise ValueError("Priority sampling requires sin/cos alpha state features")
        alpha_error = np.abs(np.arctan2(next_states[:, 1], next_states[:, 2]))
        indices = np.flatnonzero(alpha_error <= np.deg2rad(upright_deg))
        if not len(indices):
            raise ValueError(
                f"No {condition} transitions end within +/-{upright_deg:g} degrees upright"
            )
        self.priority_sampling = {
            "condition": condition,
            "fraction": float(fraction),
            "upright_deg": float(upright_deg),
            "indices": indices,
        }
        return {
            "condition": condition,
            "fraction": float(fraction),
            "upright_deg": float(upright_deg),
            "priority_pool_count": int(len(indices)),
            "condition_transition_count": int(len(bucket)),
        }

    def configure_condition_sampling_weights(
        self, weights: dict[str, float]
    ) -> dict[str, float]:
        """Set explicit shares of the non-simulation portion of each batch."""
        active = {name for name, bucket in self.conditions.items() if len(bucket)}
        supplied = set(weights)
        if supplied != active:
            missing = sorted(active - supplied)
            extra = sorted(supplied - active)
            raise ValueError(
                "Condition weights must name every active condition exactly; "
                f"missing={missing}, extra={extra}"
            )
        if any(not np.isfinite(value) or value <= 0.0 for value in weights.values()):
            raise ValueError("Condition weights must be finite and positive")
        total = float(sum(weights.values()))
        self.condition_sampling_weights = {
            name: float(weights[name]) / total for name in sorted(weights)
        }
        return dict(self.condition_sampling_weights)

    def add_condition_arrays(self, condition: str, arrays: dict[str, np.ndarray]):
        if not condition:
            raise ValueError("Condition label cannot be empty")
        reservoir = self.conditions.get(condition)
        if reservoir is None:
            reservoir = Reservoir(
                self.condition_capacity,
                seed=int(self.rng.integers(0, 2**32 - 1)),
            )
            self.conditions[condition] = reservoir
        reservoir.add_arrays(arrays)

    def condition_counts(self):
        return {name: len(bucket) for name, bucket in sorted(self.conditions.items())}

    def sample(self, batch_size: int):
        active = [(name, bucket) for name, bucket in sorted(self.conditions.items()) if len(bucket)]
        if not active:
            sampled = self.simulation.sample(batch_size, self.rng)
            assert sampled is not None
            return sampled
        simulation_count = int(round(batch_size * self.simulation_batch_fraction))
        simulation_count = min(max(simulation_count, 1), batch_size - len(active))
        remaining = batch_size - simulation_count
        if self.condition_sampling_weights is None:
            base, extra = divmod(remaining, len(active))
            counts = {
                name: base + (index < extra)
                for index, (name, _) in enumerate(active)
            }
        else:
            active_names = {name for name, _ in active}
            if set(self.condition_sampling_weights) != active_names:
                raise ValueError(
                    "Stored condition weights do not match active replay conditions"
                )
            raw = {
                name: remaining * self.condition_sampling_weights[name]
                for name, _ in active
            }
            counts = {name: int(np.floor(value)) for name, value in raw.items()}
            unassigned = remaining - sum(counts.values())
            order = sorted(
                raw,
                key=lambda name: (-(raw[name] - counts[name]), name),
            )
            for name in order[:unassigned]:
                counts[name] += 1
        pieces = [self.simulation.sample(simulation_count, self.rng)]
        for name, bucket in active:
            count = counts[name]
            priority = self.priority_sampling
            if priority is not None and name == priority["condition"]:
                pieces.append(bucket.sample_with_priority_pool(
                    count,
                    self.rng,
                    priority["indices"],
                    priority["fraction"],
                ))
            else:
                pieces.append(bucket.sample(count, self.rng))
        combined = []
        for field_index in range(len(FIELDS)):
            values = [piece[field_index] for piece in pieces if piece is not None]
            merged = np.concatenate(values, axis=0)
            combined.append(merged)
        permutation = self.rng.permutation(batch_size)
        return tuple(value[permutation] for value in combined)

    def state_dict(self):
        return {
            "format": "furuta_condition_replay_v1",
            "condition_capacity": self.condition_capacity,
            "simulation_batch_fraction": self.simulation_batch_fraction,
            "condition_sampling_weights": self.condition_sampling_weights,
            "rng_state": self.rng.bit_generator.state,
            "simulation": self.simulation.state_dict(),
            "conditions": {
                name: bucket.state_dict() for name, bucket in self.conditions.items()
            },
        }

    @classmethod
    def from_state_dict(cls, state):
        result = cls(
            simulation_capacity=int(state["simulation"]["capacity"]),
            condition_capacity=int(state["condition_capacity"]),
            simulation_batch_fraction=float(state["simulation_batch_fraction"]),
            seed=0,
        )
        result.simulation = Reservoir.from_state_dict(state["simulation"])
        result.conditions = {
            name: Reservoir.from_state_dict(bucket)
            for name, bucket in state["conditions"].items()
        }
        stored_weights = state.get("condition_sampling_weights")
        result.condition_sampling_weights = (
            {name: float(value) for name, value in stored_weights.items()}
            if stored_weights is not None
            else None
        )
        result.rng.bit_generator.state = state["rng_state"]
        return result

