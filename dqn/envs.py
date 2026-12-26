"""Atari environment pipeline: raw emulator -> what the DQN agent sees.

Each wrapper changes one thing, and make_env at the bottom stacks them.

Inside a wrapper, self.env is the environment one layer further in, and
self.unwrapped is the emulator itself.
"""

from collections import deque

import ale_py
import cv2
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)


class NoopReset(gym.Wrapper):
    """Start each game with 1..noop_max "do nothing" frames.

    The emulator is deterministic. Without this, every game would begin in the
    same state and the agent could memorise one action sequence.
    """

    def __init__(self, env, noop_max=30):
        super().__init__(env)
        self.noop_max = noop_max

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        noop_count = self.unwrapped.np_random.integers(1, self.noop_max + 1)
        for _ in range(noop_count):
            obs, _, terminated, truncated, _ = self.env.step(0)
            if terminated or truncated:
                obs = self.env.reset(**kwargs)
        return obs, {}


class SkipAndMax(gym.Wrapper):
    """Repeat each action for `skip` frames; return the max of the last two.

    Skip: consecutive frames are nearly identical, so deciding every 4th frame
    gives about 4x more game experience for the same number of network calls.
    Max: the Atari draws some sprites only on alternate frames (flicker), so a
    single frame can be missing the ball or a bullet.
    """

    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip

    def step(self, action):
        total_reward = 0
        frames = []
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            frames.append(obs)
            if len(frames) > 2:
                frames.pop(0)

            if terminated or truncated:
                break
        max_frame = frames[0] if len(frames) == 1 else np.maximum(frames[0], frames[1])
        return max_frame, total_reward, terminated, truncated, info


class LifeLossIsTerminal(gym.Wrapper):
    """Report `terminated=True` when a life is lost, but keep the game going.

    With terminated=True the Q-target has no future term, so the agent learns
    directly that losing a life is bad. The emulator is only really reset at
    game over, so later parts of the game still get visited.
    """

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.game_over = True

    def step(self, action):
        if self.game_over:
            self.lives = self.unwrapped.ale.lives()
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.game_over = terminated or truncated
        if self.unwrapped.ale.lives() < self.lives:
            terminated = True
        self.lives = self.unwrapped.ale.lives()
        return obs, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        if self.game_over or seed is not None:
            obs, info = self.env.reset(seed=seed, options=options)
            self.game_over = False
            self.lives = self.unwrapped.ale.lives()
            return obs, info
        else:
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(seed=seed, options=options)
            self.game_over = terminated or truncated
            self.lives = self.unwrapped.ale.lives()
            return obs, info


class FireOnReset(gym.Wrapper):
    """Press FIRE after a reset. Breakout, for one, won't launch the ball without it."""

    def __init__(self, env):
        super().__init__(env)
        self.fire = env.unwrapped.get_action_meanings().index("FIRE")

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        obs, _, _, _, _ = self.env.step(self.fire)
        return obs, {}


class Resize(gym.ObservationWrapper):
    """Shrink the 210x160 grayscale screen to size x size."""

    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, (size, size), np.uint8)

    def observation(self, frame):
        return cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)


class ClipReward(gym.RewardWrapper):
    """Keep only the sign of the reward: -1, 0 or +1.

    Score scales differ a lot between games. Clipping bounds the size of the
    errors, so one learning rate works for all of them. The cost: the agent
    can't tell a 10-point target from a 100-point one.
    """

    def reward(self, reward):
        return np.sign(reward)


class FrameStack(gym.Wrapper):
    """Return the last k frames as one (k, H, W) array.

    One still frame doesn't show which way the ball is moving, so it isn't a
    Markov state. A few frames together do show velocity.
    """

    def __init__(self, env, k=4):
        super().__init__(env)
        self.frames = deque(maxlen=k)
        h, w = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (k, h, w), np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        self.frames.append(obs)
        for _ in range(self.frames.maxlen - 1):
            self.frames.append(obs)
        return np.stack(self.frames), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames), reward, terminated, truncated, info


def make_env(game="Pong", training=True, render_mode=None):
    """Build the full pipeline for one game.

    training=False gives the evaluation version: true scores, and an episode
    is a whole game rather than one life.
    """
    env = gym.make(
        f"ALE/{game}-v5",
        obs_type="grayscale",
        frameskip=1,                    # we skip frames ourselves, in SkipAndMax
        repeat_action_probability=0.0,  # no "sticky actions", as in the paper
        render_mode=render_mode,
    )
    # Innermost, so info["episode"]["r"] is the real unclipped score of a whole
    # game, whatever the wrappers above it do to rewards and lives.
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = NoopReset(env)
    env = SkipAndMax(env)
    if training:
        env = LifeLossIsTerminal(env)
    # Must be OUTSIDE LifeLossIsTerminal. After a lost life that wrapper skips
    # the real reset, so any wrapper inside it never has its reset() called.
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireOnReset(env)
    if training:
        env = ClipReward(env)
    env = Resize(env)
    env = FrameStack(env)
    return env
