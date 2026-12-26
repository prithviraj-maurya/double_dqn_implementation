"""Measure a trained agent over whole games and record a video.

    python -m dqn.evaluate pretrained/pong_standard.pt --episodes 10 --video videos/pong.mp4

Several checkpoints at once, to see whether the last one is typical:

    python -m dqn.evaluate checkpoints/Pong_.../step_*.pt --episodes 30
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dqn.agent import select_action
from dqn.network import QNetwork
from dqn.train import build_env, pick_device


def save_video(frames, path, fps=15):
    """frames: list of (H, W, 3) RGB arrays from env.render()."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 3, h * 3))
    for frame in frames:
        big = cv2.resize(frame, (w * 3, h * 3), interpolation=cv2.INTER_NEAREST)
        out.write(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    out.release()


def evaluate(checkpoint_path, episodes=10, epsilon=0.05, video_path=None, seed=1000):
    """Play whole games and return the list of true scores."""
    device = pick_device()
    ckpt = torch.load(checkpoint_path, map_location=device)
    env = build_env(ckpt["config"]["game"], training=False, render_mode="rgb_array")
    q_net = QNetwork(env.action_space.n).to(device)
    q_net.load_state_dict(ckpt["model"])
    q_net.eval()
    rng = np.random.default_rng(seed)
    scores = []
    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        done = False
        frames = []
        while not done:
            action = select_action(q_net, obs, epsilon, env.action_space.n, rng, device)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if video_path is not None and episode == 0:
                frames.append(env.render())
        scores.append(info["episode"]["r"])
        if video_path is not None and episode == 0:
            save_video(frames, video_path)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--video", default=None, help="for example videos/pong.mp4 (Atari games only)")
    args = parser.parse_args()
    if args.video and len(args.checkpoints) > 1:
        parser.error("--video works with one checkpoint at a time")
    for path in args.checkpoints:
        scores = evaluate(path, args.episodes, args.epsilon, args.video)
        won = sum(score > 0 for score in scores)
        print(
            f"{path}: mean {np.mean(scores):.1f}  median {np.median(scores):.0f}  "
            f"min {min(scores):.0f}  max {max(scores):.0f}  above 0: {won} of {len(scores)} games",
            flush=True,
        )
