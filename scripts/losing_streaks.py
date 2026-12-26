"""Find games in which the agent loses many points in a row.

A mean score hides these. A long streak often means the agent is stuck in a loop.

    python scripts/losing_streaks.py pretrained/pong_double.pt --episodes 20
"""

import argparse

import numpy as np
import torch

from dqn.agent import select_action
from dqn.network import QNetwork
from dqn.train import build_env, pick_device


def longest_losing_streak(points):
    longest = current = 0
    for point in points:
        current = current + 1 if point < 0 else 0
        longest = max(longest, current)
    return longest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=5000)
    args = parser.parse_args()

    device = pick_device()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    env = build_env(checkpoint["config"]["game"], training=False)
    q_net = QNetwork(env.action_space.n).to(device)
    q_net.load_state_dict(checkpoint["model"])
    rng = np.random.default_rng(args.seed)

    streaks = []
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        points, done = [], False
        while not done:
            action = select_action(q_net, obs, args.epsilon, env.action_space.n, rng, device)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if reward:
                points.append(reward)
        streaks.append(longest_losing_streak(points))
        print(f"game {episode:3}: score {sum(points):4.0f}, longest losing streak {streaks[-1]}", flush=True)
    print(f"\n{sum(s >= 8 for s in streaks)} of {args.episodes} games had 8 or more points lost in a row")
