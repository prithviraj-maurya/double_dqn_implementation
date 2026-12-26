"""The training loop.

    python -m dqn.train catch                 # minutes: does the agent learn at all?
    python -m dqn.train pong                  # standard DQN, about 1.5 hours on a Mac mini
    python -m dqn.train pong_double --seed 2  # Double DQN, another seed
"""

import argparse
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dqn.agent import dqn_loss, linear_schedule, select_action, sync_target
from dqn.catch import Catch
from dqn.envs import make_env
from dqn.network import QNetwork
from dqn.replay_buffer import ReplayBuffer


@dataclass
class Config:
    game: str
    total_steps: int
    buffer_size: int
    learning_starts: int         # act randomly until the buffer has this much
    epsilon_decay_steps: int
    target_sync_every: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    learning_rate: float = 1e-4
    batch_size: int = 32
    gamma: float = 0.99
    train_every: int = 4         # one gradient step per 4 environment steps
    log_every: int = 1_000
    save_every: int = 100_000
    seed: int = 1
    double: bool = False  # online net selects next action; target net evaluates it


PRESETS = {
    "catch": Config("Catch", 40_000, 10_000, 1_000, 15_000, target_sync_every=500),
    "pong": Config("Pong", 2_000_000, 100_000, 20_000, 200_000, double=False),
    "pong_double": Config("Pong", 2_000_000, 100_000, 20_000, 200_000, double=True),
    # Needs about 56 GB of RAM until the replay buffer stores each frame only once.
    "breakout": Config("Breakout", 10_000_000, 1_000_000, 80_000, 1_000_000),
}


def build_env(game, training=True, render_mode=None):
    if game == "Catch":
        return gym.wrappers.RecordEpisodeStatistics(Catch())
    return make_env(game, training, render_mode)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(q_net, cfg, step, folder):
    """Load again with torch.load(path): {"model", "config", "step"}.

    Writes step_XXXXXXXX.pt, which is kept, and latest.pt, which is overwritten.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model": q_net.state_dict(), "config": asdict(cfg), "step": step}
    torch.save(checkpoint, folder / f"step_{step:08d}.pt")
    torch.save(checkpoint, folder / "latest.pt")


def train(cfg, device=None):
    """Train DQN and return the trained q_net."""
    device = torch.device(device) if device else pick_device()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    algorithm = "double" if cfg.double else "standard"
    run_name = f"{cfg.game}_{algorithm}_seed{cfg.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(f"runs/{run_name}")
    env = build_env(cfg.game)
    print(f"{run_name} on {device}")

    n_actions = env.action_space.n
    q_net = QNetwork(n_actions).to(device)
    target_net = QNetwork(n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg.learning_rate)
    buffer = ReplayBuffer(
        cfg.buffer_size,
        env.observation_space.shape,
        device=device,
        seed=cfg.seed,
    )
    obs, _ = env.reset(seed=cfg.seed)
    latest_score = None

    for step in range(cfg.total_steps):
        epsilon = linear_schedule(cfg.epsilon_start, cfg.epsilon_end, cfg.epsilon_decay_steps, step)
        action = select_action(q_net, obs, epsilon, n_actions, rng, device)
        next_obs, reward, terminated, truncated, info = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)
        if terminated or truncated:
            obs, _ = env.reset()
        else:
            obs = next_obs

        if "episode" in info:
            latest_score = info["episode"]["r"]
            writer.add_scalar("charts/episodic_return", latest_score, step)

        if step >= cfg.learning_starts and step % cfg.train_every == 0:
            batch = buffer.sample(cfg.batch_size)
            loss, mean_q_value = dqn_loss(q_net, target_net, batch, cfg.gamma, cfg.double)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if step % cfg.target_sync_every == 0:
            sync_target(q_net, target_net)

        if step >= cfg.learning_starts and step % cfg.log_every == 0:
            writer.add_scalar("losses/dqn_loss", loss.item(), step)
            writer.add_scalar("losses/mean_q_value", mean_q_value.item(), step)
            writer.add_scalar("charts/epsilon", epsilon, step)
            score_text = f"{latest_score:.1f}" if latest_score is not None else "N/A"
            print(f"Step {step}: loss={loss.item():.4f}, mean_q={mean_q_value.item():.4f}, epsilon={epsilon:.4f}, latest score: {score_text}")

        if step % cfg.save_every == 0:
            save_checkpoint(q_net, cfg, step, f"checkpoints/{run_name}")

    save_checkpoint(q_net, cfg, step, f"checkpoints/{run_name}")
    env.close()
    writer.close()
    return q_net


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    train(replace(PRESETS[args.preset], seed=args.seed), args.device)
