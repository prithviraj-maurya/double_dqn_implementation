import gymnasium as gym
import numpy as np
import pytest

from dqn.envs import ClipReward, SkipAndMax, make_env


def play_until(env, stop, max_steps=20_000):
    """Play randomly until stop(terminated, truncated, info) is true."""
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if stop(terminated, truncated, info):
            return obs, reward, terminated, truncated, info
        if terminated or truncated:
            env.reset()
    pytest.fail("condition never reached")


class ScriptedEnv(gym.Env):
    """Emits known 1x2 frames and rewards, so results can be checked by hand."""

    observation_space = gym.spaces.Box(0, 255, (1, 2), np.uint8)
    action_space = gym.spaces.Discrete(1)
    frames = [[9, 9], [9, 9], [5, 0], [0, 7]]
    rewards = [1, 0, 2, -10]

    def __init__(self, ends_at=None):
        self.t, self.ends_at = 0, ends_at

    def step(self, action):
        frame = np.array([self.frames[self.t]], dtype=np.uint8)
        reward = self.rewards[self.t]
        self.t += 1
        return frame, reward, self.t == self.ends_at, False, {}


@pytest.mark.parametrize("game,n_actions", [("Pong", 6), ("Breakout", 4)])
def test_observation_format(game, n_actions):
    env = make_env(game)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
    assert env.observation_space.contains(obs)
    assert env.action_space.n == n_actions


def test_skip_sums_rewards_and_maxes_only_last_two_frames():
    obs, reward, *_ = SkipAndMax(ScriptedEnv()).step(0)
    assert obs.tolist() == [[5, 7]]  # the early 9s must not leak in
    assert reward == -7


def test_skip_stops_when_the_episode_ends():
    env = ScriptedEnv(ends_at=2)
    _, reward, terminated, *_ = SkipAndMax(env).step(0)
    assert terminated and env.t == 2 and reward == 1


def test_reward_is_clipped_to_its_sign():
    clip = ClipReward(ScriptedEnv())
    assert [clip.reward(r) for r in (400, 0, -7)] == [1, 0, -1]


def test_frame_stack_shifts_by_one():
    env = make_env("Pong")
    obs, _ = env.reset(seed=0)
    assert all(np.array_equal(obs[0], obs[i]) for i in range(4))
    for _ in range(20):
        next_obs, *_ = env.step(env.action_space.sample())
        assert np.array_equal(next_obs[:3], obs[1:])
        obs = next_obs


def test_losing_a_life_ends_the_episode_but_not_the_game():
    env = make_env("Breakout")
    env.reset(seed=0)
    env.action_space.seed(0)
    assert env.unwrapped.ale.lives() == 5
    *_, info = play_until(env, lambda term, trunc, info: term)
    assert "episode" not in info
    env.reset()
    assert env.unwrapped.ale.lives() == 4


def test_game_over_reports_the_true_score():
    env = make_env("Pong")
    env.reset(seed=0)
    env.action_space.seed(0)
    *_, info = play_until(env, lambda term, trunc, info: "episode" in info)
    assert -21 <= info["episode"]["r"] <= -15  # random play loses badly


def test_same_seed_same_start_different_seed_different_start():
    env = make_env("Breakout")
    ram = lambda seed: (env.reset(seed=seed), env.unwrapped.ale.getRAM())[1]
    assert np.array_equal(ram(1), ram(1))
    assert any(not np.array_equal(ram(1), ram(s)) for s in range(2, 6))


def test_evaluation_env_plays_whole_games():
    env = make_env("Breakout", training=False)
    env.reset(seed=0)
    env.action_space.seed(0)
    *_, info = play_until(env, lambda term, trunc, info: term or trunc)
    assert "episode" in info and env.unwrapped.ale.lives() == 0


@pytest.mark.parametrize("training", [True, False])
def test_breakout_ball_is_launched_after_reset(training):
    env = make_env("Breakout", training=training)
    env.reset(seed=0)
    lives = env.unwrapped.ale.lives()
    for _ in range(300):  # do nothing: a ball in play is soon missed
        env.step(0)
        if env.unwrapped.ale.lives() < lives:
            return
    pytest.fail("no life lost in 300 steps, so the ball was never launched")


def test_breakout_ball_is_launched_again_after_a_lost_life():
    env = make_env("Breakout")
    env.reset(seed=0)
    for expected_lives in (4, 3):
        for _ in range(300):  # do nothing until the ball is missed
            _, _, terminated, _, _ = env.step(0)
            if terminated:
                break
        assert env.unwrapped.ale.lives() == expected_lives, "the ball was never launched"
        env.reset()
