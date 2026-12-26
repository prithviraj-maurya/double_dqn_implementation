"""Catch: a tiny game for testing the agent in minutes.

A ball falls from the top; move the paddle to catch it. +1 for a catch, -1 for
a miss. Observations have the same shape and type as the Atari pipeline, so the
exact same network, buffer and training loop run on it. If DQN can't learn
this, there is a bug, and it shows up without waiting hours for Pong.
"""

from collections import deque

import gymnasium as gym
import numpy as np

GRID, CELL = 12, 7  # 12 x 7 = 84 pixels


class Catch(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(3)  # stay, left, right

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.ball_row = 0
        self.ball_col = int(self.np_random.integers(GRID))
        self.paddle = int(self.np_random.integers(1, GRID - 1))  # centre of 3 cells
        self.frames = deque([self._draw()] * 4, maxlen=4)
        return np.stack(self.frames), {}

    def step(self, action):
        self.paddle = int(np.clip(self.paddle + (0, -1, 1)[int(action)], 1, GRID - 2))
        self.ball_row += 1
        self.frames.append(self._draw())
        landed = self.ball_row == GRID - 1
        reward = 0.0
        if landed:
            reward = 1.0 if abs(self.ball_col - self.paddle) <= 1 else -1.0
        return np.stack(self.frames), reward, landed, False, {}

    def _draw(self):
        grid = np.zeros((GRID, GRID), np.uint8)
        grid[-1, self.paddle - 1 : self.paddle + 2] = 128
        grid[self.ball_row, self.ball_col] = 255
        return grid.repeat(CELL, 0).repeat(CELL, 1)
