"""Save a picture of what the agent sees: raw screen, then the 4 stacked frames.

    python scripts/view_observations.py --game Breakout
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from dqn.envs import make_env

parser = argparse.ArgumentParser()
parser.add_argument("--game", default="Pong")
parser.add_argument("--steps", type=int, default=40)
args = parser.parse_args()

env = make_env(args.game, render_mode="rgb_array")
print("actions:", env.unwrapped.get_action_meanings())
obs, _ = env.reset(seed=1)
env.action_space.seed(1)
for _ in range(args.steps):
    obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, _ = env.reset()

H = 420
raw = cv2.resize(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR), (320, H), interpolation=cv2.INTER_NEAREST)
gap = np.full((H, 10, 3), 255, np.uint8)
tiles = [raw]
for frame in obs:
    big = cv2.resize(frame, (H, H), interpolation=cv2.INTER_NEAREST)
    tiles += [gap, cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)]

out = Path("outputs") / f"{args.game.lower()}_agent_view.png"
out.parent.mkdir(exist_ok=True)
cv2.imwrite(str(out), np.hstack(tiles))
print("saved", out)
