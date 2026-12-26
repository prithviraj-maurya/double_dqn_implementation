import numpy as np
import torch

from dqn.replay_buffer import ReplayBuffer

SHAPE = (4, 84, 84)


def filled(capacity, n):
    """Transition i has every field derived from i, so mix-ups are visible."""
    buffer = ReplayBuffer(capacity, SHAPE)
    for i in range(n):
        obs, next_obs = np.full(SHAPE, i, np.uint8), np.full(SHAPE, i + 100, np.uint8)
        buffer.add(obs, i % 6, float(i), next_obs, i % 2 == 0)
    return buffer


def test_length_grows_then_stops_at_capacity():
    assert len(filled(10, 0)) == 0
    assert len(filled(10, 7)) == 7
    assert len(filled(10, 25)) == 10


def test_batch_shapes_and_types():
    b = filled(10, 10).sample(32)
    assert b.obs.shape == b.next_obs.shape == (32, *SHAPE)
    assert b.obs.dtype == b.next_obs.dtype == torch.uint8
    assert b.actions.shape == b.rewards.shape == b.terminated.shape == (32,)
    assert b.actions.dtype == torch.int64
    assert b.rewards.dtype == b.terminated.dtype == torch.float32


def test_fields_of_a_transition_stay_together():
    b = filled(50, 50).sample(64)
    i = b.obs[:, 0, 0, 0].long()
    assert torch.equal(b.next_obs[:, 3, 83, 83].long(), i + 100)
    assert torch.equal(b.actions, i % 6)
    assert torch.equal(b.rewards.long(), i)
    assert torch.equal(b.terminated, (i % 2 == 0).float())


def test_only_filled_slots_are_sampled():
    assert filled(1000, 3).sample(500).rewards.unique().tolist() == [0, 1, 2]


def test_oldest_transitions_are_overwritten():
    assert filled(10, 25).sample(1000).rewards.unique().tolist() == list(range(15, 25))


def test_samples_are_not_changed_by_later_adds():
    buffer = filled(5, 5)
    b = buffer.sample(8)
    before = b.obs.clone()
    for _ in range(5):
        buffer.add(np.full(SHAPE, 255, np.uint8), 0, 0.0, np.zeros(SHAPE, np.uint8), False)
    assert torch.equal(b.obs, before)
