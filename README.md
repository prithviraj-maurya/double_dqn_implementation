# DQN and Double DQN from scratch

[![tests](https://github.com/prithviraj-maurya/double_dqn_implementation/actions/workflows/tests.yml/badge.svg)](https://github.com/prithviraj-maurya/double_dqn_implementation/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A PyTorch implementation of Deep Q-Learning that learns Atari Pong from raw
pixels, without an RL library. Trained on a Mac mini in under two hours, it beats
the built-in opponent by 20 points out of a possible 21.

| Winning | Stuck |
|:---:|:---:|
| <img src="docs/images/agent_winning.gif" width="240" alt="The trained agent, on the right, winning points in Pong"> | <img src="docs/images/agent_stuck.gif" width="240" alt="The Double DQN agent stuck at the top wall, losing points"> |
| Standard DQN, the green paddle | Double DQN repeating one mistake. [Why?](#the-interesting-part-a-good-score-that-hid-a-bug-in-behaviour) |

## Results

2M steps (8M frames) per agent, one seed each. Mean score over 50 full games;
Pong scores run from -21 to +21.

| Agent | Epsilon 0.01 | Epsilon 0.05 | Games won at 0.05 |
|---|---|---|---|
| Untrained | | -21.0 (30 games) | 0 of 30 |
| Standard DQN | **20.2** | **17.1** | 50 of 50 |
| Double DQN | 19.0 | 12.1 | 47 of 50 |

![Training score and mean Q-value for standard and Double DQN](docs/images/standard_vs_double.png)

Double DQN's Q-values stay lower, as expected from a method that reduces
overestimation. One seed each is too few to say which algorithm plays better, so
runs with more seeds are in progress.

## The interesting part: a good score that hid a bug in behaviour

Double DQN finished training at about the same score as standard DQN, then did
much worse in evaluation. Plotting every game instead of the mean showed that it
wasn't slightly worse everywhere. It played well in most games and collapsed in
some:

![Scores of all evaluation games](docs/images/eval_scores.png)

In the bad games it loses up to 20 points in a row. The paddle gets stuck at the
top wall, and because the emulator is deterministic, the same serve leads to the
same wrong move until a random action breaks the loop:

![Five identical lost points in a row](docs/images/losing_streak.png)

Training hid this because it ended at epsilon 0.01, where the agent rarely gets
into that position. The full analysis is in [docs/results.md](docs/results.md).

**What I took from it**
- Look at the distribution of scores, not only the mean.
- Evaluate under slightly different conditions from training.
- One seed is one sample, and the last checkpoint is one moment.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). The trained agents are included.

```bash
git clone https://github.com/prithviraj-maurya/double_dqn_implementation.git
cd double_dqn_implementation
uv sync

# Watch a trained agent: scores 3 games and saves a video of the first
uv run python -m dqn.evaluate pretrained/pong_standard.pt --episodes 3 --video videos/pong.mp4

# Train on Catch, a tiny test game (a few minutes on a CPU)
uv run python -m dqn.train catch

# Train on Pong (1.5 to 2 hours on a Mac mini)
uv run python -m dqn.train pong
uv run python -m dqn.train pong_double --seed 2

# Follow training
uv run tensorboard --logdir runs
```

It uses CUDA or Apple's GPU (`mps`) if there is one, and otherwise the CPU.

## How it works

```mermaid
flowchart LR
    E[Atari emulator] --> W[Wrappers<br/>skip, max, resize, stack]
    W -->|4 x 84 x 84 frames| Q[Q-network]
    Q -->|epsilon-greedy action| E
    W -->|transition| B[(Replay buffer<br/>100k)]
    B -->|random batch of 32| L[TD loss]
    T[Target network] -->|frozen Q-values| L
    L -->|Adam step| Q
    Q -.->|copy every 1,000 steps| T
```

The emulator's screen (left) and the four stacked frames the network gets. One
frame doesn't show which way the ball is moving; four do.

![The raw Pong screen next to four grayscale 84x84 frames](docs/images/pong_agent_view.png)

The two algorithms differ only in the target:

| | Chooses the next action | Scores it |
|---|---|---|
| Standard DQN | target network | target network |
| Double DQN | **online network** | target network |

Using one network for both favours whichever action is most overestimated.
Splitting the two jobs reduces that bias. The maths is in
[docs/concepts.md](docs/concepts.md).

| File | What it does |
|---|---|
| [`dqn/envs.py`](dqn/envs.py) | Seven Atari wrappers: frame skip, max-pooling, life loss, resizing, stacking, ... |
| [`dqn/replay_buffer.py`](dqn/replay_buffer.py) | Ring buffer with uint8 storage |
| [`dqn/network.py`](dqn/network.py) | Convolutional Q-network, 1.69M parameters |
| [`dqn/agent.py`](dqn/agent.py) | Epsilon-greedy, TD targets, DQN and Double DQN loss |
| [`dqn/train.py`](dqn/train.py) | Training loop, presets, logging, checkpoints |
| [`dqn/evaluate.py`](dqn/evaluate.py) | Scores over full games, video recording |
| [`dqn/catch.py`](dqn/catch.py) | A tiny game with the same input format, to find bugs in minutes |
| [`scripts/`](scripts) | Compare runs, find losing streaks, time your machine, view observations |

## Tests

```bash
uv run pytest -m "not slow"   # seconds
uv run pytest                 # also trains an agent on Catch, a few minutes
```

The tests check values worked out by hand. For example, one small batch gives a
loss of 20.5 with standard DQN, 8.0 with Double DQN, and 9.125 if the online
network wrongly does both jobs. The slow test trains from scratch and requires
the agent to master Catch.

## Next

- [ ] More seeds for both algorithms on Pong
- [ ] A replay buffer that stores each frame once (56 GB to about 7 GB at 1M transitions)
- [ ] Breakout
- [ ] Dueling networks and prioritized replay

## Background and credits

I built this while working through the
[Hugging Face Deep RL course](https://huggingface.co/learn/deep-rl-course/en/unit3)
to understand DQN by implementing it. I wrote the core of the algorithm: the
environment wrappers, replay buffer, network, loss, training loop and evaluation.

I used Claude as a tutor and reviewer. It provided the initial skeletons and
hints, the tests, the Catch game, the analysis scripts and much of the
documentation, and it helped diagnose the failure described above.

**References**
- Mnih et al. (2013), [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602)
- Mnih et al. (2015), Human-level control through deep reinforcement learning, *Nature* 518
- van Hasselt et al. (2015), [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)
- [CleanRL](https://github.com/vwxyzjn/cleanrl), whose DQN was the reference for the hyperparameters
