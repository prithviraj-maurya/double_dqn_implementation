"""Experience replay: a ring buffer of past transitions."""

from typing import NamedTuple

import numpy as np
import torch


class Batch(NamedTuple):
    """What sample() returns. B = batch size."""

    obs: torch.Tensor         # (B, 4, 84, 84) uint8
    actions: torch.Tensor     # (B,) int64
    rewards: torch.Tensor     # (B,) float32
    next_obs: torch.Tensor    # (B, 4, 84, 84) uint8
    terminated: torch.Tensor  # (B,) float32: 1.0 if the episode ended here, else 0.0


class ReplayBuffer:
    """Fixed-size memory of past transitions. When full, the oldest is overwritten."""

    def __init__(self, capacity, obs_shape, device="cpu", seed=0):
        self.capacity = capacity
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.obs = np.empty((self.capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty((self.capacity,), dtype=np.int64)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.next_obs = np.empty((self.capacity, *obs_shape), dtype=np.uint8)
        self.terminated = np.empty((self.capacity,), dtype=np.float32)

        self.position = 0
        self.filled = 0

    def __len__(self):
        """Number of transitions stored so far (never more than capacity)."""
        return min(self.filled, self.capacity)

    def add(self, obs, action, reward, next_obs, terminated):
        """Store one transition."""
        self.obs[self.position] = obs
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_obs[self.position] = next_obs
        self.terminated[self.position] = terminated

        self.position = (self.position + 1) % self.capacity
        self.filled = min(self.filled + 1, self.capacity)

    def sample(self, batch_size):
        """Return a Batch of uniformly random stored transitions, on self.device."""
        indices = self.rng.choice(self.filled, size=batch_size, replace=True)
        obs_batch = torch.tensor(self.obs[indices], dtype=torch.uint8, device=self.device)
        actions_batch = torch.tensor(self.actions[indices], dtype=torch.int64, device=self.device)
        rewards_batch = torch.tensor(self.rewards[indices], dtype=torch.float32, device=self.device)
        next_obs_batch = torch.tensor(self.next_obs[indices], dtype=torch.uint8, device=self.device)
        terminated_batch = torch.tensor(self.terminated[indices], dtype=torch.float32, device=self.device)
        return Batch(obs_batch, actions_batch, rewards_batch, next_obs_batch, terminated_batch)
