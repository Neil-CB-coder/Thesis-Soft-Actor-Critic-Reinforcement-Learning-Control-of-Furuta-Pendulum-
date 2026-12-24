"""Furuta left/right symmetry helpers required by the enhanced SAC agent."""

import torch


def mirror_observation_tensor(states: torch.Tensor) -> torch.Tensor:
    """Mirror theta, alpha, velocities, and queued commands in a state batch."""
    if states.ndim != 2 or states.shape[1] < 5:
        raise ValueError("Expected a [batch, state_dim>=5] observation tensor")
    mirrored = states.clone()
    mirrored[:, 0] = -states[:, 0]
    mirrored[:, 1] = -states[:, 1]
    mirrored[:, 2] = states[:, 2]
    mirrored[:, 3] = -states[:, 3]
    mirrored[:, 4] = -states[:, 4]
    if states.shape[1] > 5:
        mirrored[:, 5:] = -states[:, 5:]
    return mirrored
