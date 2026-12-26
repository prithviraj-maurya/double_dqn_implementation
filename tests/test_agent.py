import numpy as np
import pytest
import torch
from torch import nn

from dqn.agent import dqn_loss, linear_schedule, select_action, sync_target, td_target
from dqn.replay_buffer import Batch


class FixedQ(nn.Module):
    """A "network" whose Q-values are the same for every state."""

    def __init__(self, values):
        super().__init__()
        self.q = nn.Parameter(torch.tensor(values, dtype=torch.float32))

    def forward(self, obs):
        assert obs.dim() == 4, "the network needs a batch dimension"
        return self.q.expand(obs.shape[0], -1)


OBS = np.zeros((4, 84, 84), np.uint8)


def test_schedule():
    at = lambda step: linear_schedule(1.0, 0.1, 100, step)
    assert [at(0), at(50), at(100), at(5000)] == pytest.approx([1.0, 0.55, 0.1, 0.1])


def test_greedy_action():
    rng = np.random.default_rng(0)
    actions = {select_action(FixedQ([1.0, 5.0, 2.0]), OBS, 0.0, 3, rng, "cpu") for _ in range(20)}
    assert actions == {1}


def test_exploration_rate():
    rng = np.random.default_rng(0)
    net = FixedQ([1.0, 5.0, 2.0])
    counts = np.bincount([select_action(net, OBS, 0.3, 3, rng, "cpu") for _ in range(5000)], minlength=3)
    # random 30% of the time, and a random pick is also the greedy one 1/3 of the time
    assert counts / 5000 == pytest.approx([0.1, 0.8, 0.1], abs=0.03)


def test_td_target_by_hand():
    y = td_target(
        rewards=torch.tensor([1.0, 1.0, 0.0]),
        terminated=torch.tensor([0.0, 1.0, 0.0]),
        next_q_values=torch.tensor([[2.0, 4.0], [2.0, 4.0], [-3.0, -1.0]]),
        gamma=0.5,
    )
    assert y.tolist() == [3.0, 1.0, -0.5]


def make_batch():
    obs = torch.zeros(2, 4, 84, 84, dtype=torch.uint8)
    return Batch(obs, torch.tensor([0, 2]), torch.tensor([1.0, -1.0]), obs, torch.tensor([0.0, 1.0]))


def test_loss_by_hand():
    q_net, target_net = FixedQ([1.0, 2.0, 3.0]), FixedQ([0.0, 10.0, 0.0])
    loss, mean_q = dqn_loss(q_net, target_net, make_batch(), gamma=0.5)
    # targets: 1 + 0.5 * 10 = 6 and -1.   Q(s, a): 1 and 3.
    # loss: ((6 - 1)^2 + (-1 - 3)^2) / 2 = 20.5
    assert loss.item() == pytest.approx(20.5)
    assert mean_q.item() == pytest.approx(2.0)


def test_gradients_reach_only_the_q_network_and_only_taken_actions():
    q_net, target_net = FixedQ([1.0, 2.0, 3.0]), FixedQ([0.0, 10.0, 0.0])
    dqn_loss(q_net, target_net, make_batch(), gamma=0.5)[0].backward()
    assert target_net.q.grad is None
    assert q_net.q.grad.tolist() == [-5.0, 0.0, 4.0]


def test_sync_copies_instead_of_sharing():
    a, b = FixedQ([1.0, 2.0]), FixedQ([0.0, 0.0])
    sync_target(a, b)
    assert b.q.tolist() == [1.0, 2.0]
    with torch.no_grad():
        a.q += 1
    assert b.q.tolist() == [1.0, 2.0]


def test_double_dqn_loss_by_hand():
    q_net, target_net = FixedQ([1.0, 2.0, 3.0]), FixedQ([0.0, 10.0, 0.0])
    loss, _ = dqn_loss(q_net, target_net, make_batch(), gamma=0.5, double=True)
    # q_net chooses action 2, target_net scores it: 0.   targets: 1 and -1.
    # loss: ((1 - 1)^2 + (-1 - 3)^2) / 2 = 8
    # (20.5 means standard DQN; 9.125 means q_net both chooses and scores)
    assert loss.item() == pytest.approx(8.0)
