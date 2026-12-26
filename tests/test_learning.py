"""Trains on Catch from start to finish, so this takes a few minutes."""

import numpy as np
import pytest

from dqn.agent import select_action
from dqn.catch import Catch
from dqn.train import PRESETS, train


@pytest.mark.slow
def test_agent_learns_catch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep runs/ and checkpoints/ out of the project
    q_net = train(PRESETS["catch"])
    device = next(q_net.parameters()).device

    env, rng = Catch(), np.random.default_rng(0)
    returns = []
    obs, _ = env.reset(seed=123)
    while len(returns) < 200:
        obs, reward, terminated, _, _ = env.step(select_action(q_net, obs, 0.0, 3, rng, device))
        if terminated:
            returns.append(reward)
            obs, _ = env.reset()
    print("mean return:", np.mean(returns))
    assert np.mean(returns) > 0.8  # random play scores about -0.5
